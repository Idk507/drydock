"""`drydock ship --push` and `--post`: a real push to a local bare repository, a fake GitHub
at the HTTP level and a canned review. No network, no model, no real `.env`."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner, Result

from drydock import cli_ship
from drydock.cli import app
from drydock.integrations.github_api import GitHub
from drydock.integrations.local_git import Checkout
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.review_pr import ReviewFinding, ReviewReport
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.policy import SandboxPolicy

from .pipelines.test_ship import commit, git, remote_head, work  # noqa: F401

TOKEN = "not-a-real-token"  # secret-scan: allow


def finding(severity: str = "important", claim: str = "x is now wrong") -> ReviewFinding:
    return ReviewFinding(
        path="a.py",
        line=1,
        severity=severity,  # type: ignore[arg-type]
        claim=claim,
        evidence="run it",
        angle="correctness",
        why="seen",
        fingerprint="f",
        inline=True,
    )


@dataclass
class Setup:
    """What the faked outside world does, and what reached it."""

    work: Path
    tmp: Path
    report: ReviewReport | Exception = field(default_factory=ReviewReport)
    refuse_review: bool = False
    requests: list[httpx.Request] = field(default_factory=list)
    reviewed_files: dict[str, str] = field(default_factory=dict)

    def github(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/repos/o/r/pulls":
            url = "https://example.invalid/7"
            return httpx.Response(201, json={"number": 7, "html_url": url})
        if request.method == "POST" and path == "/repos/o/r/pulls/7/reviews":
            if self.refuse_review:
                return httpx.Response(403, json={"message": "no"})
            return httpx.Response(200, json={})
        if path == "/repos/o/r":
            return httpx.Response(200, json={"default_branch": "main"})
        if path == "/repos/o/r/branches/main":
            sha = git(self.work, "rev-parse", "refs/remotes/origin/main")
            return httpx.Response(200, json={"commit": {"sha": sha}, "protected": True})
        if path == "/repos/o/r/pulls":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={})

    def posts(self) -> list[tuple[str, dict[str, Any]]]:
        return [(r.url.path, json.loads(r.content)) for r in self.requests if r.method == "POST"]

    def ship(self, *flags: str) -> Result:
        return CliRunner().invoke(app, ["ship", "--repo", str(self.work), *flags])

    def saved(self, name: str) -> str:
        (path,) = (self.tmp / "runs").glob(f"*/{name}")
        return path.read_text(encoding="utf-8")


def contents(folder: Path) -> dict[str, str]:
    files = (p for p in folder.rglob("*") if p.is_file())
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in files}


@pytest.fixture
def setup(
    work: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Setup:
    state = Setup(work, tmp_path)
    env = tmp_path / "empty.env"  # so the developer's own .env is never read
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(Checkout, "github_slug", lambda self, remote: "o/r")
    monkeypatch.setattr(cli_ship, "create_client", lambda settings: FakeLLMClient([]))

    def github(repo: str, token: SecretStr | None = None) -> GitHub:
        return GitHub(repo, token, transport=httpx.MockTransport(state.github))

    class Box:
        async def close(self) -> None:
            pass

    async def create(folder: Path, policy: SandboxPolicy, **kwargs: object) -> Box:
        state.reviewed_files = contents(folder)
        return Box()

    async def review(*args: object, **kwargs: object) -> ReviewReport:
        if isinstance(state.report, Exception):
            raise state.report
        return state.report

    monkeypatch.setattr(cli_ship, "GitHub", github)
    monkeypatch.setattr(DockerSandbox, "create", create)
    monkeypatch.setattr(cli_ship, "review_pr", review)
    commit(work, "a.py", "x = 2\n", "feat: two")
    return state


def test_push_opens_a_draft_reviews_the_commit_and_posts_nothing(setup: Setup) -> None:
    setup.report = ReviewReport(findings=(finding("nit"),))
    head = git(setup.work, "rev-parse", "HEAD")

    result = setup.ship("--push")

    assert result.exit_code == 0, result.output
    assert remote_head(setup.work, "feature/x") == head
    ((path, pull),) = setup.posts()  # the PR, and no review without --post
    assert path == "/repos/o/r/pulls"
    assert (pull["head"], pull["base"], pull["draft"]) == ("feature/x", "main", True)
    assert setup.reviewed_files == {"a.py": "x = 2\n"}
    assert "x is now wrong" in result.output
    assert "x is now wrong" in setup.saved("review.md")
    assert json.loads(setup.saved("review.json"))["findings"][0]["claim"] == "x is now wrong"
    assert "drydock steward --github o/r --pr 7" in result.output


@pytest.mark.parametrize(
    "report",
    [ReviewReport(findings=(finding(),)), ReviewReport(problems=("a reviewer stopped",))],
    ids=["important", "incomplete"],
)
def test_an_important_or_incomplete_review_exits_1(setup: Setup, report: ReviewReport) -> None:
    setup.report = report

    result = setup.ship("--push")

    assert result.exit_code == 1, result.output
    assert remote_head(setup.work, "feature/x") != ""


def test_post_comments_on_the_shipped_commit_without_approving(setup: Setup) -> None:
    setup.report = ReviewReport(findings=(finding(),))
    head = git(setup.work, "rev-parse", "HEAD")

    result = setup.ship("--push", "--post")

    assert result.exit_code == 1, result.output
    _, (path, review) = setup.posts()
    assert path == "/repos/o/r/pulls/7/reviews"
    assert (review["commit_id"], review["event"]) == (head, "COMMENT")
    (comment,) = review["comments"]
    assert (comment["path"], comment["line"]) == ("a.py", 1)
    assert "x is now wrong" in comment["body"]


def test_a_secret_in_the_review_is_not_shown_saved_or_posted(setup: Setup) -> None:
    setup.report = ReviewReport(findings=(finding(claim=f"leaks {TOKEN} here"),))

    result = setup.ship("--push", "--post")

    assert result.exit_code == 1, result.output
    assert "leaks" in result.output
    assert TOKEN not in result.output
    assert TOKEN not in setup.saved("review.md") + setup.saved("review.json")
    assert TOKEN not in json.dumps(setup.posts())


def test_a_configured_secret_in_a_commit_pushes_nothing(setup: Setup) -> None:
    # Not shaped like any known key: only the configured value gives it away.
    commit(setup.work, "k.py", f"token = '{TOKEN}'\n")

    result = setup.ship("--push")

    assert result.exit_code == 2, result.output
    assert TOKEN not in result.output
    assert remote_head(setup.work, "feature/x") == ""
    assert setup.requests == []


def test_post_without_push_is_refused_and_sends_nothing(setup: Setup) -> None:
    result = setup.ship("--post")

    assert result.exit_code == 2, result.output
    assert "--post needs --push" in result.output
    assert remote_head(setup.work, "feature/x") == ""
    assert setup.requests == []


def test_push_without_a_token_pushes_nothing(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN")

    result = setup.ship("--push")

    assert result.exit_code == 2, result.output
    assert "GITHUB_TOKEN" in result.output
    assert remote_head(setup.work, "feature/x") == ""


def test_a_bad_model_setting_stops_before_the_push(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()  # back to the real create_client, then redo what keeps this offline
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(setup.tmp / "empty.env"))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(setup.tmp / "runs"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(setup.tmp / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.delenv("DRYDOCK_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(Checkout, "github_slug", lambda self, remote: "o/r")

    def github(repo: str, token: SecretStr | None = None) -> GitHub:
        return GitHub(repo, token, transport=httpx.MockTransport(setup.github))

    monkeypatch.setattr(cli_ship, "GitHub", github)

    result = setup.ship("--push")

    assert result.exit_code == 2, result.output
    assert "DRYDOCK_LLM_BASE_URL" in result.output
    assert remote_head(setup.work, "feature/x") == ""
    assert setup.requests == []


def test_a_failed_review_says_the_pr_is_up_and_posts_nothing(setup: Setup) -> None:
    setup.report = LLMError(f"down {TOKEN}", provider="fake")

    result = setup.ship("--push", "--post")

    assert result.exit_code == 2, result.output
    assert "the PR is up, but the review failed" in result.output
    assert "drydock steward --github o/r --pr 7" in result.output
    assert TOKEN not in result.output
    assert [path for path, _ in setup.posts()] == ["/repos/o/r/pulls"]


def test_a_refused_post_exits_2_and_keeps_the_saved_review(setup: Setup) -> None:
    setup.report = ReviewReport(findings=(finding("nit"),))
    setup.refuse_review = True

    result = setup.ship("--push", "--post")

    assert result.exit_code == 2, result.output
    assert "403" in result.output
    assert "Posted the review" not in result.output
    assert "x is now wrong" in setup.saved("review.md")
