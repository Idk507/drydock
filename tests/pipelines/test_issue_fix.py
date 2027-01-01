"""From a triggered issue to a draft PR: fake GitHub, scripted model, no Docker."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from drydock.agents.steward import MARKER, IssueRequested
from drydock.agents.triage import TRIAGE, TriageReport
from drydock.core.blackboard import Blackboard, Stage
from drydock.core.subagent import MeteredSpawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer
from drydock.integrations.github_api import (
    MAX_LISTED_ITEMS,
    Comment,
    GitHubError,
    Issue,
    PullRequest,
)
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines import issue_fix
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.issue_fix import IssueResult, fix_from_issue
from drydock.pipelines.steward_pr import StewardState
from drydock.sandbox.base import SandboxError

from ..fix_pr_fakes import BLOCKING, CLEAN, Repo, verified

URL = "https://github.com/o/r/pull/9"


class World:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp_path = tmp_path
        self.state = StewardState(tmp_path / "state.json")
        self.issues: list[str] = []  # the text each run was given
        self.stage: Stage = "VERIFIED"
        self.during: str = ""  # a comment that arrives while the fix runs
        self.checkouts: list[str] = []
        self.memories: list[object] = []
        self.solo: list[str] = []  # the text of each solo run
        self.hub = AsyncMock()
        self.hub.repo = "o/r"
        self.hub.issue.return_value = Issue(number=7, title="edited", body="edited later")
        self.hub.comments.return_value = []
        self.hub.permission.side_effect = lambda user: "write" if user == "amy" else "read"
        self.hub.default_branch.return_value = "trunk"
        self.hub.branch_tip.return_value = "a" * 40
        self.hub.open_draft_pr.return_value = PullRequest(number=9, url=URL)
        monkeypatch.setattr(issue_fix, "fix_issue", self.pipeline)
        monkeypatch.setattr(issue_fix, "solve_issue", self.solve)

    async def solve(
        self,
        issue: str,
        sandbox: object,
        spawner: object,
        board: Blackboard,
        *,
        memory: object = None,
    ) -> FixReport:
        self.solo.append(issue)
        return await self.pipeline(issue, sandbox, spawner, board, memory=memory)

    async def pipeline(
        self,
        issue: str,
        sandbox: object,
        spawner: object,
        board: Blackboard,
        *,
        memory: object = None,
    ) -> FixReport:
        self.issues.append(issue)
        self.memories.append(memory)
        if self.during:
            self.hub.comments.return_value = [Comment(body=self.during, user="amy")]
        stages: tuple[Stage, ...] = ("TRIAGED", "EXPLORED", "LOCALIZED", "REPRODUCED", "FIXING")
        for passed in (*stages, self.stage):
            board.advance(passed)
        if self.stage != "VERIFIED":
            return FixReport(stage=self.stage, reason="no patch passed\nhostile @amy output")
        return verified()

    @asynccontextmanager
    async def checkout(self, sha: str) -> AsyncIterator[Repo]:
        self.checkouts.append(sha)
        yield Repo()

    async def run(
        self,
        *,
        push: bool = True,
        replies: object = None,
        trigger: str = "comment",
        seconds: float = 60,
        **options: Any,
    ) -> IssueResult:
        spawner = MeteredSpawner(
            FakeLLMClient(CLEAN if replies is None else replies),  # type: ignore[arg-type]
            Tracer.for_run(self.tmp_path / "runs", "t"),
            max_usd=1,
            max_seconds=seconds,
            max_tokens=1_000_000,
        )
        return await fix_from_issue(
            self.hub,
            IssueRequested(number=7, user="amy", title="Crash", body="on start", trigger=trigger),
            checkout=self.checkout,
            spawner=spawner,
            state=self.state,
            runs_dir=self.tmp_path / "runs",
            push=push,
            **options,
        )

    def posted(self) -> list[str]:
        return [call.args[1] for call in self.hub.comment.await_args_list]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


async def test_a_verified_reviewed_fix_becomes_a_draft_pr(world: World) -> None:
    result = await world.run()

    assert (result.outcome, result.url) == ("PR_OPENED", URL)
    started, done = world.posted()
    assert started.startswith(MARKER) and done.startswith(MARKER) and URL in done
    assert world.checkouts == ["a" * 40]
    assert world.hub.open_draft_pr.await_args.kwargs["base"] == "trunk"


async def test_the_issue_as_triggered_and_only_trusted_comments_are_read(world: World) -> None:
    world.hub.comments.return_value = [
        Comment(body="from a stranger", author_association="NONE"),
        Comment(body="from a maintainer", author_association="MEMBER"),
        Comment(body=f"{MARKER}\nown words", author_association="OWNER"),
    ]

    await world.run()

    (text,) = world.issues
    assert "on start" in text and "from a maintainer" in text
    assert not any(x in text for x in ("edited later", "stranger", "own words"))


async def test_without_push_nothing_is_written(world: World) -> None:
    result = await world.run(push=False, replies=[])

    assert result.outcome == "DRY_RUN" and result.patch is not None
    patch = result.patch.read_text(encoding="utf-8")
    assert "+++ b/tests/test_a.py" in patch and "+def test_a(): ..." in patch
    assert patch.endswith("+return 1\n")
    assert not world.posted() and world.hub.open_draft_pr.await_count == 0


async def test_the_same_issue_text_is_tried_once(world: World) -> None:
    await world.run(trigger="label")
    posted = len(world.posted())

    again = await world.run(trigger="assignment", replies=[])

    assert again.outcome == "SKIPPED" and again.reason == "this issue text was already tried"
    assert len(world.issues) == 1 and len(world.posted()) == posted


async def test_attempts_are_limited(world: World) -> None:
    for n in range(4):
        world.hub.comments.return_value = [Comment(body=f"{n}", author_association="OWNER")]
        result = await world.run(replies=CLEAN)

    assert result.outcome == "SKIPPED" and "used up" in result.reason
    assert len(world.issues) == 3 and "used up" in world.posted()[-1]
    assert "pull request" not in world.posted()[-1].split("_To stop")[0]


async def test_a_failure_is_reported_without_raw_output(world: World) -> None:
    world.stage = "NO_VALID_FIX"

    result = await world.run(replies=[])

    assert result.outcome == "NOT_FIXED"
    assert "no patch passed" in world.posted()[-1] and "hostile" not in world.posted()[-1]


async def test_a_key_cut_by_the_length_limit_is_not_posted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "ghp_" + "a" * 36  # secret-scan: allow
    reason = "x" * (issue_fix.MAX_REASON - 10) + " " + key

    async def leaky(*args: object, **kwargs: object) -> FixReport:
        board = args[3]
        assert isinstance(board, Blackboard)
        board.advance("TRIAGED")
        return FixReport(stage="TRIAGED", reason=reason)

    monkeypatch.setattr(issue_fix, "fix_issue", leaky)

    await world.run(replies=[])

    assert "ghp_" not in world.posted()[-1]


async def test_a_comment_list_too_long_to_read_stops_the_run(world: World) -> None:
    world.hub.comments.return_value = [Comment(body="+1")] * MAX_LISTED_ITEMS

    result = await world.run(replies=[])

    assert result.outcome == "SKIPPED" and "too many comments" in result.reason
    assert not world.checkouts and not world.state.stopped("o/r#7")


async def test_a_blocking_review_opens_nothing(world: World) -> None:
    result = await world.run(replies=BLOCKING)

    assert result.outcome == "NOT_FIXED" and world.hub.open_draft_pr.await_count == 0
    assert "returns the wrong value" in result.reason
    assert "returns the wrong value" in world.posted()[-1]
    assert result.patch is not None
    assert "+++ b/tests/test_a.py" in result.patch.read_text(encoding="utf-8")


async def test_an_incomplete_review_says_why_safely(world: World) -> None:
    down = LLMError("ask @amy", provider="fake", status_code=401)

    result = await world.run(replies=[down] * 4)

    assert result.outcome == "NOT_FIXED" and "incomplete: " in result.reason, result
    assert "@amy" not in result.reason and "@amy" not in world.posted()[-1]
    assert "amy" in world.posted()[-1]


@pytest.mark.parametrize("when", ["before", "during"])
async def test_stop_is_obeyed(world: World, when: str) -> None:
    if when == "before":
        world.hub.comments.return_value = [Comment(body="@drydock stop", user="amy")]
    else:
        world.during = "@drydock stop"

    result = await world.run()

    assert result.outcome == "SKIPPED" and world.hub.open_draft_pr.await_count == 0
    assert world.state.stopped("o/r#7")


async def test_a_closed_issue_is_left_alone(world: World) -> None:
    world.hub.issue.return_value = Issue(number=7, title="t", state="closed")

    assert (await world.run()).outcome == "SKIPPED"
    assert not world.checkouts and not world.posted()


async def test_a_crash_is_reported_on_the_issue(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*args: object, **kwargs: object) -> FixReport:
        raise SandboxError("secret detail")

    monkeypatch.setattr(issue_fix, "fix_issue", boom)

    with pytest.raises(SandboxError):
        await world.run()

    assert "stopped on an error" in world.posted()[-1]
    assert "secret detail" not in world.posted()[-1]

    monkeypatch.setattr(issue_fix, "fix_issue", world.pipeline)
    assert (await world.run(trigger="label")).outcome == "PR_OPENED"


async def test_crashes_are_given_back_only_so_often(world: World) -> None:
    world.hub.default_branch.side_effect = GitHubError("502", 502)

    for _ in range(3):
        with pytest.raises(GitHubError):
            await world.run(trigger="label")

    again = await world.run(trigger="label", replies=[])
    assert again.outcome == "SKIPPED" and "already tried" in again.reason


async def test_a_failed_first_comment_does_not_use_up_the_issue(world: World) -> None:
    world.hub.comment.side_effect = GitHubError("502", 502)
    with pytest.raises(GitHubError):
        await world.run()

    world.hub.comment.side_effect = None
    assert (await world.run()).outcome == "PR_OPENED"


@pytest.mark.parametrize("how", ["agents", "hard stop"])
async def test_a_run_the_time_limit_stopped_is_not_counted_but_only_so_often(
    world: World, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    async def slow(
        issue: str, sandbox: object, spawner: object, board: Blackboard, **kwargs: object
    ) -> FixReport:
        assert isinstance(spawner, MeteredSpawner)
        if how == "hard stop":
            await asyncio.sleep(60)
        refused = await spawner.spawn(
            TRIAGE, "task", tools=ToolRegistry(), output_type=TriageReport
        )
        assert refused.output is None and spawner.timed_out == ["triage"]
        board.advance("NEEDS_INFO")
        return FixReport(stage="NEEDS_INFO", reason="out of time")

    monkeypatch.setattr(issue_fix, "fix_issue", slow)
    world.state = StewardState(world.state.path, max_attempts=1)

    async def once() -> str:
        if how == "agents":
            return (await world.run(trigger="label", seconds=0)).outcome
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(1):
                await world.run(trigger="label", seconds=0.1)
        return "NOT_FIXED"

    for _ in range(3):  # the first, then the two that are given back
        assert await once() == "NOT_FIXED"

    again = await world.run(trigger="label", replies=[])
    assert again.outcome == "SKIPPED" and "already tried" in again.reason


class Died(BaseException):
    """The process going away: nothing catches it."""


async def test_a_job_that_reached_publishing_is_not_run_again(world: World) -> None:
    world.hub.open_draft_pr.side_effect = Died
    job_id = (world.state.accept("d", "o/r", [{}]) or [""])[0]

    with world.state.job(job_id), pytest.raises(Died):
        await world.run(trigger="label")

    assert not world.state.start_job(job_id)


@pytest.mark.parametrize("how", ["hard stop", "lost reply"])
async def test_an_attempt_that_may_have_opened_a_pr_is_not_given_back(
    world: World, how: str
) -> None:
    async def hang(**kwargs: object) -> None:
        await asyncio.sleep(60)

    if how == "hard stop":
        world.hub.open_draft_pr.side_effect = hang
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(2):
                await world.run(trigger="label", seconds=1)
    else:
        world.hub.open_draft_pr.side_effect = GitHubError("502", 502)
        with pytest.raises(GitHubError):
            await world.run(trigger="label")
    assert world.hub.open_draft_pr.await_count == 1

    again = await world.run(trigger="label", replies=[])
    assert again.outcome == "SKIPPED" and "already tried" in again.reason


async def test_a_refused_pull_request_is_given_back(world: World) -> None:
    world.hub.open_draft_pr.side_effect = GitHubError("422", 422)
    with pytest.raises(GitHubError):
        await world.run(trigger="label")

    world.hub.open_draft_pr.side_effect = None
    assert (await world.run(trigger="label")).outcome == "PR_OPENED"


@pytest.mark.parametrize("mode", ["pipeline", "solo"])
async def test_the_memory_and_mode_asked_for_reach_the_fix(world: World, mode: str) -> None:
    memory = object()

    await world.run(push=False, replies=[], memory=memory, mode=mode)

    assert world.memories == [memory]
    assert len(world.solo) == (mode == "solo")


async def test_the_pr_is_remembered_even_if_the_last_reply_fails(world: World) -> None:
    memory = Mock()
    world.hub.comment.side_effect = [None, GitHubError("down")]

    with pytest.raises(GitHubError):
        await world.run(memory=memory)

    memory.attach_pr.assert_called_once_with(ANY, URL)
