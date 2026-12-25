"""`drydock ship` against a local bare repository and a fake GitHub."""

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from drydock.cli import app
from drydock.integrations.github_api import GitHub, PullRequest
from drydock.integrations.local_git import Checkout, GitError
from drydock.pipelines.ship import ShipError, plan_ship, publish
from drydock.pipelines.steward_pr import unpack_archive

KEY = "nvapi-" + "a1B2" * 6


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def commit(root: Path, name: str, text: str, message: str = "change") -> str:
    (root / name).write_text(text, encoding="utf-8")
    git(root, "add", name)
    git(root, "commit", "-m", message)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    bare, root = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    git(tmp_path, "init", "-b", "main", str(root))
    git(root, "config", "user.name", "t")
    git(root, "config", "user.email", "t@example.invalid")
    commit(root, "a.py", "x = 1\n", "start")
    git(root, "remote", "add", "origin", str(bare))
    git(root, "push", "origin", "main")
    git(root, "switch", "-c", "feature/x")
    return root


def remote_head(work: Path, branch: str) -> str:
    return git(work, "ls-remote", "origin", f"refs/heads/{branch}").partition("\t")[0]


def git_tip(work: Path, branch: str) -> str:
    return Checkout(work).commit(f"refs/remotes/origin/{branch}")


class FakeGitHub:
    repo = "o/r"

    def __init__(
        self, *, default: str = "main", protected: bool = False, existing: str | None = None
    ) -> None:
        self.default, self.locked, self.existing = default, protected, existing
        self.opened: list[dict[str, Any]] = []
        self.tip: str | None = None
        self.work = Path()

    async def default_branch(self) -> str:
        return self.default

    async def protected(self, branch: str) -> bool | None:
        return self.locked and branch != "main"

    async def branch_tip(self, branch: str) -> str | None:
        return self.tip or git_tip(self.work, branch)

    async def open_pr_for(self, branch: str) -> PullRequest | None:
        return PullRequest(number=3, url="u", base=self.existing) if self.existing else None

    async def create_draft_pr(self, **kwargs: Any) -> PullRequest:
        self.opened.append(kwargs)
        return PullRequest(number=7, url="u", base=kwargs["base"])


async def test_pushes_the_scanned_commit_and_opens_a_draft(work: Path) -> None:
    head = commit(work, "a.py", "x = 2\n", "feat: two")
    plan = plan_ship(Checkout(work))
    assert remote_head(work, "feature/x") == ""  # planning sends nothing
    assert plan.base == "main" and "+x = 2" in plan.diff

    github = FakeGitHub()
    github.work = work
    shipped = await publish(github, Checkout(work), plan)  # type: ignore[arg-type]

    assert shipped.created and remote_head(work, "feature/x") == head
    assert github.opened[0]["title"] == "feat: two"


async def test_an_open_pr_is_reused(work: Path) -> None:
    commit(work, "a.py", "x = 2\n")
    github = FakeGitHub(existing="main")
    github.work = work

    shipped = await publish(github, Checkout(work), plan_ship(Checkout(work)))  # type: ignore[arg-type]

    assert not shipped.created and not github.opened


@pytest.mark.parametrize(
    "github",
    [FakeGitHub(default="feature/x"), FakeGitHub(protected=True), FakeGitHub(existing="dev")],
)
async def test_a_refusal_from_github_pushes_nothing(work: Path, github: FakeGitHub) -> None:
    commit(work, "a.py", "x = 2\n")
    github.work = work

    with pytest.raises(ShipError):
        await publish(github, Checkout(work), plan_ship(Checkout(work)))  # type: ignore[arg-type]

    assert remote_head(work, "feature/x") == ""


async def test_never_forces(work: Path) -> None:
    commit(work, "a.py", "x = 2\n")
    git(work, "push", "origin", "feature/x")
    theirs = remote_head(work, "feature/x")
    git(work, "reset", "--hard", "HEAD~1")
    commit(work, "a.py", "x = 3\n")

    github = FakeGitHub()
    github.work = work

    with pytest.raises(GitError):
        await publish(github, Checkout(work), plan_ship(Checkout(work)))  # type: ignore[arg-type]

    assert remote_head(work, "feature/x") == theirs


def test_refuses_main_detached_and_empty(work: Path) -> None:
    with pytest.raises(ShipError, match="no commits"):
        plan_ship(Checkout(work))
    git(work, "switch", "main")
    commit(work, "a.py", "x = 2\n")
    with pytest.raises(ShipError, match="never pushes"):
        plan_ship(Checkout(work), base="other")
    git(work, "switch", "--detach")
    with pytest.raises(ShipError, match="detached"):
        plan_ship(Checkout(work))


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("k.py", f'KEY = "{KEY}"\n', "add"),
        ("k.py", "ok\n", f"add\n\n- {KEY}"),
        (".env", "PASSWORD=hunter2\n", "add"),
        ("k.py", "password = 'configured-secret'\n", "add"),  # secret-scan: allow
    ],
)
def test_refuses_secrets(work: Path, name: str, text: str, message: str) -> None:
    commit(work, name, text, message)

    with pytest.raises(ShipError) as refused:
        plan_ship(Checkout(work), secrets=("configured-secret",))

    assert KEY not in str(refused.value)


def test_a_key_removed_by_a_later_commit_is_still_refused(work: Path) -> None:
    commit(work, "k.py", f'KEY = "{KEY}"\n')
    commit(work, "k.py", "KEY = None\n")

    with pytest.raises(ShipError, match="key"):
        plan_ship(Checkout(work))


def test_a_key_added_while_merging_is_refused(work: Path) -> None:
    commit(work, "b.py", "b\n")
    git(work, "switch", "main")
    commit(work, "c.py", "c\n")
    git(work, "push", "origin", "main")
    git(work, "switch", "feature/x")
    git(work, "merge", "--no-commit", "main")
    commit(work, "c.py", f"c\n{KEY}\n", "merge")

    with pytest.raises(ShipError, match="key"):
        plan_ship(Checkout(work))


@pytest.mark.parametrize(
    "url",
    ["https://github.com/o/r.git", "git@github.com:o/r.git", "ssh://git@github.com/o/r"],
)
def test_reads_the_repository_from_the_remote(work: Path, url: str) -> None:
    git(work, "remote", "set-url", "origin", url)

    assert Checkout(work).github_slug("origin") == "o/r"


def test_an_unknown_host_is_refused_without_showing_the_url(work: Path) -> None:
    git(
        work,
        "remote",
        "set-url",
        "origin",
        "https://u:hunter2@example.invalid/o/r.git",  # secret-scan: allow
    )

    with pytest.raises(GitError) as refused:
        Checkout(work).github_slug("origin")

    assert "hunter2" not in str(refused.value)


def test_the_command_is_a_dry_run_by_default(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commit(work, "a.py", "x = 2\n")
    monkeypatch.chdir(work.parent)  # no .env here
    monkeypatch.setattr(Checkout, "github_slug", lambda self, remote: "o/r")

    result = CliRunner().invoke(app, ["ship", "--repo", str(work)])

    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
    assert remote_head(work, "feature/x") == ""


def test_uncommitted_changes_stop_a_push_and_say_what_to_try(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit(work, "a.py", "x = 2\n")
    (work / "a.py").write_text("x = 3\n", encoding="utf-8")
    monkeypatch.chdir(work.parent)  # no .env here
    monkeypatch.setattr(Checkout, "github_slug", lambda self, remote: "o/r")

    result = CliRunner().invoke(app, ["ship", "--repo", str(work), "--push"])

    assert result.exit_code == 2
    assert "git status" in result.output


async def test_the_api_calls_always_ask_for_a_draft() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(201, json={"number": 1, "html_url": "u"})
        if "/branches/" in request.url.path:
            return httpx.Response(404, json={})
        return httpx.Response(200, json={"default_branch": "main"})

    async with GitHub("o/r", SecretStr("t"), transport=httpx.MockTransport(handle)) as github:
        assert await github.default_branch() == "main"
        assert await github.protected("feature/x") is None
        await github.create_draft_pr(branch="feature/x", base="main", title="t", body="b")

    assert seen[0].url.path == "/repos/o/r"
    assert seen[1].url.raw_path.endswith(b"/branches/feature%2Fx")
    assert json.loads(seen[2].content)["draft"] is True


def test_the_archive_to_review_holds_only_committed_files(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-q")
    (repo / ".gitignore").write_text("debug.log\n")
    (repo / "a.py").write_text("x = 1\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "one")
    (repo / "debug.log").write_text("private\n")

    checkout = Checkout(repo)
    unpack_archive(checkout.archive(checkout.commit("HEAD")), tmp_path / "out")

    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [".gitignore", "a.py"]


async def test_a_base_that_moved_on_github_pushes_nothing(work: Path) -> None:
    commit(work, "a.py", "x = 2\n")
    github = FakeGitHub()
    github.tip = "f" * 40  # not what the scans started from

    with pytest.raises(ShipError, match="moved"):
        await publish(github, Checkout(work), plan_ship(Checkout(work)))  # type: ignore[arg-type]

    assert remote_head(work, "feature/x") == ""


def test_a_git_lfs_file_is_refused(work: Path) -> None:
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 9\n"
    commit(work, "big.bin", pointer)

    with pytest.raises(ShipError, match="LFS"):
        plan_ship(Checkout(work))
