"""The steward run against a fake GitHub, real pytest (toy code only) and a scripted model."""

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from drydock.agents.steward import MARKER
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.messages import Message
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.integrations.github_api import FileUpdate, GitHub, GitHubError
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines import steward_pr as steward_module
from drydock.pipelines.fix_ci import CiReport
from drydock.pipelines.steward_pr import (
    Overlay,
    PushFailed,
    StewardResult,
    StewardState,
    Task,
    apply_overlay,
    steward_pr,
    unpack_archive,
)
from drydock.sandbox.base import ExecSandbox, SandboxError

from ..eval.test_end_to_end import HostSandbox
from ..fix_pr_fakes import verified

HEAD = "a" * 40
BROKEN = "def double(n):\n    return n + 1\n"
FIXED = "def double(n):\n    return n * 2\n"
TESTS = "from app import double\n\ndef test_double():\n    assert double(3) == 6\n"
FILES = {"app.py": BROKEN, "tests/test_app.py": TESTS}


def tarball(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            entry = tarfile.TarInfo(f"o-r-abc/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


class Fake:
    def __init__(self, files: dict[str, str] = FILES) -> None:
        self.files = files
        self.pull: dict[str, Any] = {
            "number": 4,
            "state": "open",
            "mergeable": True,
            "head": {"ref": "feature/x", "sha": HEAD, "repo": {"full_name": "o/r"}},
            "base": {"ref": "dev", "repo": {"default_branch": "trunk"}},
        }
        self.ref = HEAD
        self.protected = False
        self.comments: list[dict[str, Any]] = []
        self.permissions = {"amy": "write", "mallory": "read"}
        self.writes: list[tuple[str, str, Any]] = []
        self.tokens_to_download: list[str | None] = []
        self.location = "https://codeload.github.com/o/r/tar.gz/abc"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "codeload.github.com":
            self.tokens_to_download.append(request.headers.get("authorization"))
            return httpx.Response(200, content=tarball(self.files))
        path = request.url.path.removeprefix("/repos/o/r")
        page = int(request.url.params.get("page", "1"))
        if request.method in ("POST", "PATCH"):
            body = json.loads(request.content)
            self.writes.append((request.method, path, body))
            return httpx.Response(201, json={"sha": "c" * 40})
        answers: dict[str, Any] = {
            "/pulls/4": self.pull,
            "/issues/4/comments": self.comments[(page - 1) * 100 : page * 100],
            "/pulls/4/comments": [],
            "/pulls/4/reviews": [],
            "/branches/feature/x": {"protected": self.protected},
            "/git/ref/heads/feature/x": {"object": {"sha": self.ref}},
            f"/git/commits/{HEAD}": {"tree": {"sha": "tree"}},
            "/git/trees/tree": {"tree": [{"path": "app.py", "mode": "100644"}]},
        }
        if path in answers:
            return httpx.Response(200, json=answers[path])
        if path == f"/tarball/{HEAD}":
            return httpx.Response(302, headers={"location": self.location})
        if path.startswith("/collaborators/"):
            user = path.split("/")[2]
            return httpx.Response(200, json={"permission": self.permissions.get(user, "none")})
        if path.startswith("/contents/") and path.removeprefix("/contents/") in self.files:
            data = base64.b64encode(self.files[path.removeprefix("/contents/")].encode()).decode()
            return httpx.Response(200, json={"encoding": "base64", "content": data})
        return httpx.Response(404, json={"message": "Not Found"})

    def client(self) -> GitHub:
        return GitHub("o/r", SecretStr("not-a-real-token"), transport=httpx.MockTransport(self))


class Writer(FakeLLMClient):
    """Each fixer writes `content`, then submits. Fixers run side by side, so one shared script
    would hand a reply to whichever asked next; this answers by how far the conversation is."""

    def __init__(self, content: str) -> None:
        super().__init__([])
        self.content = content

    async def complete(self, messages: Sequence[Message], **options: Any) -> LLMResponse:
        self._script = [
            self.tool_call("fs.write", path="app.py", content=self.content)
            if len(messages) == 2  # the system prompt and the task: nothing done yet
            else self.tool_call(SUBMIT_TOOL, rationale="it added one")
        ]
        return await super().complete(messages, **options)


def fixer(content: str = FIXED) -> Writer:
    return Writer(content)


async def run(
    fake: Fake,
    tmp_path: Path,
    client: FakeLLMClient | None = None,
    *,
    push: bool = True,
    head_sha: str = "",
    during_checkout: Any = None,
    task: Task = "ci",
    spawner: Spawner | None = None,
    max_attempts: int = 3,
) -> StewardResult:
    async with fake.client() as github:

        @asynccontextmanager
        async def checkout(sha: str, overlay: Overlay | None = None) -> AsyncIterator[ExecSandbox]:
            folder = Path(mkdtemp(dir=tmp_path))
            unpack_archive(await github.archive(sha), folder)
            apply_overlay(folder, overlay or {})
            scratch = Path(mkdtemp(dir=tmp_path))
            sandbox = HostSandbox(folder, scratch)
            if during_checkout:
                during_checkout()
            try:
                yield sandbox
            finally:
                await sandbox.close()

        return await steward_pr(
            github,
            4,
            checkout=checkout,
            spawner=spawner or Spawner(client or fixer()),
            state=StewardState(tmp_path / "state.json", max_attempts=max_attempts),
            push=push,
            head_sha=head_sha,
            task=task,
        )


STOP = {"body": "@drydock stop", "user": {"login": "amy", "type": "User"}}


async def test_a_red_pr_is_fixed_pushed_and_explained(tmp_path: Path) -> None:
    fake = Fake()

    result = await run(fake, tmp_path)

    assert result.outcome == "PUSHED", result
    posted = {path: body for _, path, body in fake.writes}
    assert posted["/git/blobs"]["content"] == FIXED
    assert posted["/git/commits"]["parents"] == [HEAD]
    assert posted["/git/refs/heads/feature/x"] == {"sha": "c" * 40, "force": False}
    assert posted["/issues/4/comments"]["body"].startswith(MARKER)
    assert f"git revert {'c' * 40}" in posted["/issues/4/comments"]["body"]
    assert not any("merge" in path for _, path, _ in fake.writes)
    assert fake.tokens_to_download == [None]  # the token stays with the API


async def test_a_dry_run_writes_nothing(tmp_path: Path) -> None:
    fake = Fake()

    result = await run(fake, tmp_path, push=False)

    assert result.outcome == "DRY_RUN" and result.report and result.report.fix
    assert fake.writes == []


@pytest.mark.parametrize(
    ("part", "value", "reason"),
    [
        ("head", {"ref": "feature/x", "sha": HEAD, "repo": {"full_name": "evil/r"}}, "fork"),
        ("head", {"ref": "feature/x", "sha": HEAD, "repo": None}, "fork"),
        ("head", {"ref": "trunk", "sha": HEAD, "repo": {"full_name": "o/r"}}, "trunk"),
        ("head", {"ref": "main", "sha": HEAD, "repo": {"full_name": "o/r"}}, "main"),
        ("state", "closed", "not open"),
    ],
)
async def test_forks_and_protected_names_are_never_touched(
    tmp_path: Path, part: str, value: Any, reason: str
) -> None:
    fake = Fake()
    fake.pull[part] = value

    result = await run(fake, tmp_path, FakeLLMClient([]))

    assert result.outcome == "SKIPPED" and reason in result.reason
    assert fake.writes == [] and fake.tokens_to_download == []


async def test_a_stop_from_a_writer_prevents_the_run(tmp_path: Path) -> None:
    fake = Fake()
    fake.comments = [STOP]

    result = await run(fake, tmp_path, FakeLLMClient([]))

    assert result.outcome == "SKIPPED" and "stop" in result.reason
    fake.comments = []  # deleting the comment does not restart it
    assert "stop" in (await run(fake, tmp_path, FakeLLMClient([]))).reason


async def test_a_stop_from_someone_without_write_access_is_ignored(tmp_path: Path) -> None:
    fake = Fake()
    fake.comments = [STOP | {"user": {"login": "mallory", "type": "User"}}]

    assert (await run(fake, tmp_path, push=False)).outcome == "DRY_RUN"


async def test_a_stop_past_the_readable_comments_is_not_missed(tmp_path: Path) -> None:
    fake = Fake()
    chatter = {"body": "hello", "user": {"login": "mallory", "type": "User"}}
    fake.comments = [chatter] * 1_000 + [STOP]

    result = await run(fake, tmp_path, FakeLLMClient([]))

    assert result.outcome == "SKIPPED" and "too many comments" in result.reason
    assert fake.writes == [] and fake.tokens_to_download == []


async def test_a_stop_from_an_enterprise_login_counts(tmp_path: Path) -> None:
    fake = Fake()
    fake.permissions["amy_corp"] = "write"
    fake.comments = [STOP | {"user": {"login": "amy_corp", "type": "User"}}]

    result = await run(fake, tmp_path, FakeLLMClient([]))

    assert result.outcome == "SKIPPED" and "stop" in result.reason


async def test_a_stop_during_the_fix_prevents_the_push(tmp_path: Path) -> None:
    fake = Fake()

    result = await run(fake, tmp_path, during_checkout=lambda: fake.comments.append(STOP))

    assert result.outcome == "SKIPPED" and fake.writes == []


@pytest.mark.parametrize("change", ["moved", "protected"])
async def test_a_moved_or_protected_branch_is_not_written(tmp_path: Path, change: str) -> None:
    fake = Fake()
    if change == "moved":
        fake.ref = "b" * 40
    else:
        fake.protected = True

    with pytest.raises(GitHubError, match=change):
        await run(fake, tmp_path)

    assert fake.writes == []


@pytest.mark.parametrize("branch", ["trunk", "main", "dev"])
async def test_push_to_pr_itself_refuses_the_default_and_base_branches(branch: str) -> None:
    fake = Fake()
    fake.pull["head"]["ref"] = branch
    async with fake.client() as github:
        with pytest.raises(GitHubError, match="never pushes"):
            await github.push_to_pr(
                4,
                expected_head=HEAD,
                message="m",
                files=[FileUpdate(path="app.py", before=BROKEN, after=FIXED)],
            )
    assert fake.writes == []


async def test_the_same_commit_is_tried_once_and_a_stale_one_not_at_all(tmp_path: Path) -> None:
    fake = Fake()
    assert (await run(fake, tmp_path, head_sha="b" * 40)).reason.startswith("the branch has moved")
    assert (await run(fake, tmp_path, push=False)).outcome == "DRY_RUN"

    again = await run(fake, tmp_path, FakeLLMClient([]), push=False)

    assert again.outcome == "SKIPPED" and "already tried" in again.reason


async def test_a_wrong_fix_pushes_nothing(tmp_path: Path) -> None:
    fake = Fake()

    result = await run(fake, tmp_path, fixer("def double(n):\n    return 0\n"))

    assert result.outcome == "NOT_FIXED" and fake.writes == []


def test_attempts_are_bounded_saved_and_refunded(tmp_path: Path) -> None:
    state = StewardState(tmp_path / "s.json", max_attempts=2)
    assert state.claim("o/r#1", "a", "push") == ""
    state.refund("o/r#1", "push")
    assert state.claim("o/r#1", "b", "push") == ""
    assert state.claim("o/r#1", "c", "push") == ""
    assert "used up" in StewardState(state.path, max_attempts=2).claim("o/r#1", "d", "push")


def test_a_damaged_state_file_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        StewardState(path).stopped("o/r#1")


async def test_the_archive_is_only_downloaded_from_github() -> None:
    fake = Fake()
    fake.location = "https://evil.example/x.tar.gz"
    async with fake.client() as github:
        with pytest.raises(GitHubError, match="not on GitHub"):
            await github.archive(HEAD)


@pytest.mark.parametrize("name", ["../x", "a/.. /x", "/etc/x", "c:/x", "a\\..\\x"])
def test_an_archive_cannot_write_outside_its_folder(tmp_path: Path, name: str) -> None:
    with pytest.raises(SandboxError):
        unpack_archive(tarball({name: "x"}), tmp_path / "out")
    assert not (tmp_path / "x").exists()


def test_links_in_an_archive_are_left_out(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        link = tarfile.TarInfo("top/link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        archive.addfile(link)

    unpack_archive(buffer.getvalue(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_an_executable_file_stays_executable(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        member = tarfile.TarInfo("top/run.sh")
        member.mode, member.size = 0o755, 0
        archive.addfile(member, io.BytesIO(b""))

    unpack_archive(buffer.getvalue(), tmp_path)

    assert (tmp_path / "run.sh").is_file()
    if os.name != "nt":  # Windows has no executable bit
        assert (tmp_path / "run.sh").stat().st_mode & 0o100


@pytest.mark.skipif(sys.platform != "win32", reason="needs a case-insensitive file system")
def test_names_that_differ_only_in_case_are_refused(tmp_path: Path) -> None:
    # One would silently overwrite the other, and the fix would be made against the wrong code.
    with pytest.raises(SandboxError, match="same file"):
        unpack_archive(tarball({"app.py": BROKEN, "App.py": FIXED}), tmp_path)


class ReadOnlyToken(Fake):
    """GitHub answers every write with 403, as for a token that may not push."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method in ("POST", "PATCH"):
            return httpx.Response(403, json={"message": "Resource not accessible"})
        return super().__call__(request)


async def test_a_refused_push_is_not_counted_but_only_so_often(tmp_path: Path) -> None:
    fake = ReadOnlyToken()

    # Two free retries of the same commit, then it counts like any other attempt.
    for note in ("not counted", "not counted", "counted"):
        with pytest.raises(GitHubError, match=f"403.*{note}") as caught:
            await run(fake, tmp_path)
        assert caught.value.status == 403
    assert (await run(fake, tmp_path)).reason == "this commit was already tried"

    state = StewardState(tmp_path / "state.json")
    assert [state.claim("o/r#4", str(n), "push") for n in range(2)] == ["", ""]
    assert "used up" in state.claim("o/r#4", "more", "push")


class LostReply(Fake):
    """The push may land, but the answer to it is a 502."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH":
            return httpx.Response(502, json={"message": "Bad gateway"})
        return super().__call__(request)


async def test_an_unconfirmed_push_keeps_its_attempt(tmp_path: Path) -> None:
    fake = LostReply()

    with pytest.raises(PushFailed, match="may or may not have been pushed"):
        await run(fake, tmp_path)

    assert (await run(fake, tmp_path)).reason == "this commit was already tried"


@pytest.mark.parametrize(
    "files",
    [
        {**FILES, "tests/test_app.py": "import nothing_like_this\n" + TESTS},  # missing module
        {**FILES, "tests/test_app.py": "raise SystemExit(3)\n"},  # no results to judge
    ],
)
async def test_a_commit_no_model_looked_at_can_be_rerun(
    tmp_path: Path, files: dict[str, str]
) -> None:
    fake = Fake(files)

    first = await run(fake, tmp_path, FakeLLMClient([]))
    again = await run(fake, tmp_path, FakeLLMClient([]))

    assert first.report is not None
    assert first.report.outcome in ("MISSING_DEPENDENCIES", "CANNOT_JUDGE"), first
    assert again.reason == first.reason


# Each process waits between reading the state and writing it, so without a lock they all
# read the same old file.
CLAIMER = """
import sys, time
from pathlib import Path
from drydock.pipelines.steward_pr import StewardState

class Slow(StewardState):
    def _load(self):
        record = super()._load()
        time.sleep(0.3)
        return record

refused = Slow(Path(sys.argv[1]), max_attempts=2).claim("o/r#1", sys.argv[2], "push")
print("" if refused else "ok")
"""


def test_attempts_are_bounded_across_processes(tmp_path: Path) -> None:
    command = [sys.executable, "-c", CLAIMER, str(tmp_path / "s.json")]
    running = [
        subprocess.Popen([*command, str(n)], stdout=subprocess.PIPE, text=True) for n in range(4)
    ]

    answers = [p.communicate(timeout=60)[0].strip() for p in running]

    assert [p.returncode for p in running] == [0] * 4
    assert sorted(answers) == ["", "", "ok", "ok"]


def timed(seconds: float) -> MeteredSpawner:
    return MeteredSpawner(fixer(), max_seconds=seconds)


async def test_a_run_the_time_limit_stopped_is_not_counted_but_only_so_often(
    tmp_path: Path,
) -> None:
    results = [await run(Fake(), tmp_path, spawner=timed(0), max_attempts=1) for _ in range(4)]

    assert [r.outcome for r in results] == ["NOT_FIXED"] * 3 + ["SKIPPED"]
    assert "not counted" in results[0].reason and "not counted" in results[1].reason
    assert "already tried" in results[3].reason


async def test_the_hard_time_limit_gives_the_attempt_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hang(*args: object, **kwargs: object) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(steward_module, "fix_ci", hang)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            await run(Fake(), tmp_path, spawner=timed(0.1), max_attempts=1)

    state = StewardState(tmp_path / "state.json", max_attempts=1)
    assert state.claim("o/r#4", HEAD, "push") == ""


async def test_the_hard_limit_during_the_last_checks_gives_the_attempt_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[int] = []

    async def reason(github: GitHub, number: int) -> str:
        asked.append(number)
        if len(asked) > 1:  # just before the push
            await asyncio.sleep(60)
        return ""

    async def quick(*args: object, **kwargs: object) -> CiReport:
        return CiReport(outcome="VERIFIED", fix=verified().fix)

    monkeypatch.setattr(steward_module, "stop_reason", reason)
    monkeypatch.setattr(steward_module, "fix_ci", quick)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(2):
            await run(Fake(), tmp_path, spawner=timed(0.1), max_attempts=1)

    assert len(asked) == 2
    assert StewardState(tmp_path / "state.json", max_attempts=1).claim("o/r#4", HEAD, "push") == ""


async def test_a_job_that_reached_the_push_is_not_run_again(tmp_path: Path) -> None:
    state = StewardState(tmp_path / "state.json")
    job_id = (state.accept("d", "o/r", [{}]) or [""])[0]

    with state.job(job_id):
        result = await run(Fake(), tmp_path)

    assert result.outcome == "PUSHED" and not state.start_job(job_id)
