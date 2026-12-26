"""`drydock fix --open-pr`: the patch is reviewed before the draft PR. No network, no Docker."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from tests.fix_pr_fakes import BLOCKING, CLEAN, CONFIRMED, FOUND, NOTHING, Repo, submit, verified
from typer.testing import CliRunner, Result

from drydock import cli
from drydock.agents.pr_author import PRDescription
from drydock.core.blackboard import Blackboard, Stage
from drydock.core.trace import read_trace
from drydock.integrations.github_api import GitHubError, Issue, PullRequest
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.llm.pricing import cost_text
from drydock.pipelines import review_fix
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.review_pr import ReviewReport
from drydock.sandbox.base import SandboxError


class Checkout:
    """The live `--repo` folder, and every sandbox made from it."""

    def __init__(self) -> None:
        self.files = {"a.py": "return 0\n", "other.py": "as verified\n"}
        self.made: list[Repo] = []

    async def create(self, *args: object, **kwargs: object) -> Repo:
        sandbox = Repo(self.files, self.made)
        return sandbox


def fix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: FakeLLMClient,
    *,
    open_pr: bool = True,
    checkout: Checkout | None = None,
    stage: Stage = "VERIFIED",
    refuse: str = "",
    token: str = "test-token-not-real",  # secret-scan: allow
) -> tuple[Result, AsyncMock]:
    checkout = checkout or Checkout()
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("GITHUB_TOKEN", token)
    monkeypatch.setattr(cli, "create_client", lambda settings: client)
    hub = AsyncMock()
    hub.__aenter__.return_value = hub
    hub.issue.return_value = Issue(number=5, title="Crash", body="on start")
    hub.comments.return_value = []
    hub.open_draft_pr.return_value = PullRequest(number=1, url="https://example.test/pr/1")
    if refuse:
        hub.open_draft_pr.side_effect = GitHubError(refuse)
    monkeypatch.setattr(cli, "GitHub", lambda name, token: hub)
    monkeypatch.setattr(cli.DockerSandbox, "create", checkout.create)

    async def pipeline(
        issue: str, sandbox: object, spawner: object, board: Blackboard, **kwargs: object
    ) -> FixReport:
        stages: tuple[Stage, ...] = (
            "TRIAGED",
            "EXPLORED",
            "LOCALIZED",
            "REPRODUCED",
            "FIXING",
            "VERIFIED",
        )
        for passed in stages:
            board.advance(passed)
        checkout.files["other.py"] = "edited while the fixers ran\n"
        return verified(cost_usd=0.5).model_copy(update={"stage": stage})

    monkeypatch.setattr(cli, "fix_issue", pipeline)
    args = ["fix", "--repo", str(tmp_path), "--github", "o/r", "--issue", "5"]
    return CliRunner().invoke(cli.app, [*args, *(["--open-pr"] if open_pr else [])]), hub


def stage_of(tmp_path: Path) -> str:
    (state,) = (tmp_path / "runs").glob("*/state.json")
    return Blackboard.open(tmp_path / "runs", state.parent.name).stage


def test_a_clean_review_opens_the_draft_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeLLMClient(CLEAN)

    result, hub = fix(tmp_path, monkeypatch, client)

    assert result.exit_code == 0, result.output
    assert "Draft PR: https://example.test/pr/1" in result.output
    assert client.remaining == 0 and hub.open_draft_pr.await_count == 1
    assert stage_of(tmp_path) == "PR_OPENED"
    (trace,) = (tmp_path / "runs").glob("*/trace.jsonl")
    stages = [e["stage"] for e in read_trace(trace) if e["kind"] == "stage"]
    assert stages == ["REVIEWED", "PR_OPENED"]


def test_a_blocking_review_reports_patch_and_findings_but_opens_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, hub = fix(tmp_path, monkeypatch, FakeLLMClient(BLOCKING))

    assert result.exit_code == 1, result.output
    assert "+return 1" in result.output and "returns the wrong value" in result.output
    assert "No PR opened" in result.output
    assert hub.open_draft_pr.await_count == 0
    assert stage_of(tmp_path) == "NO_VALID_FIX"
    for name in ("fix.patch", "review.md", "review.json"):
        assert list((tmp_path / "runs").glob(f"*/{name}")), name


def test_an_incomplete_review_opens_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = FakeLLMClient([LLMError("down", provider="fake")] * 4)

    result, hub = fix(tmp_path, monkeypatch, down)

    assert result.exit_code == 1 and "No PR opened" in result.output
    assert hub.open_draft_pr.await_count == 0 and stage_of(tmp_path) == "VERIFIED"


def test_the_review_cost_is_part_of_the_run_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def review(*args: object, **kwargs: object) -> ReviewReport:
        return ReviewReport(cost_usd=0.25)

    monkeypatch.setattr(review_fix, "review_pr", review)

    async def author(*args: object, **kwargs: object) -> tuple[None, float]:
        return None, 0.0

    monkeypatch.setattr(cli, "describe_fix", author)

    result, _ = fix(tmp_path, monkeypatch, FakeLLMClient([]))

    assert f"cost {cost_text(0.75, False)}" in result.output, result.output


def test_a_review_that_cannot_start_keeps_the_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def review(*args: object, **kwargs: object) -> ReviewReport:
        raise SandboxError("docker is gone")

    monkeypatch.setattr(review_fix, "review_pr", review)

    result, hub = fix(tmp_path, monkeypatch, FakeLLMClient([]))

    assert result.exit_code == 2 and "docker is gone" in result.output
    assert "+return 1" in result.output and f"cost {cost_text(0.5, False)}" in result.output
    assert hub.open_draft_pr.await_count == 0


def test_without_open_pr_nothing_is_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeLLMClient([])

    result, hub = fix(tmp_path, monkeypatch, client, open_pr=False)

    assert result.exit_code == 0 and not client.requests
    assert hub.open_draft_pr.await_count == 0 and stage_of(tmp_path) == "VERIFIED"


def test_the_review_reads_the_code_the_fix_was_verified_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def review(diff: str, sandbox: Repo, *args: object, **kwargs: object) -> ReviewReport:
        seen.append(sandbox.files["other.py"])
        return ReviewReport()

    monkeypatch.setattr(review_fix, "review_pr", review)
    checkout = Checkout()

    result, _ = fix(tmp_path, monkeypatch, FakeLLMClient([]), checkout=checkout)

    assert result.exit_code == 0, result.output
    assert seen == ["as verified\n"]
    assert [s.closed for s in checkout.made] == [True] * len(checkout.made)


@pytest.mark.parametrize("open_pr", [True, False])
def test_every_sandbox_is_closed_when_there_is_nothing_to_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_pr: bool
) -> None:
    checkout = Checkout()

    fix(
        tmp_path,
        monkeypatch,
        FakeLLMClient([]),
        checkout=checkout,
        open_pr=open_pr,
        stage="NO_VALID_FIX",
    )

    assert len(checkout.made) == (2 if open_pr else 1)
    assert all(s.closed for s in checkout.made)


def test_the_url_is_shown_even_if_the_state_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "pr_opened", broken)

    result, _ = fix(tmp_path, monkeypatch, FakeLLMClient(CLEAN))

    assert result.exit_code == 0, result.output
    assert "Draft PR: https://example.test/pr/1" in result.output
    assert "Warning" in result.output and "disk full" in result.output


def test_a_review_error_without_a_message_is_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def review(*args: object, **kwargs: object) -> ReviewReport:
        raise SandboxError("")

    monkeypatch.setattr(review_fix, "review_pr", review)

    result, hub = fix(tmp_path, monkeypatch, FakeLLMClient([]))

    assert result.exit_code == 2 and "SandboxError" in result.output, result.output
    assert hub.open_draft_pr.await_count == 0


def test_findings_and_cost_survive_an_unwritable_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = Path.write_text

    def refuse_reports(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.name.startswith("review."):
            raise OSError("read-only")
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", refuse_reports)

    result, hub = fix(tmp_path, monkeypatch, FakeLLMClient(BLOCKING))

    assert result.exit_code == 1, result.output
    assert "returns the wrong value" in result.output and "cost " in result.output
    assert "Warning" in result.output and hub.open_draft_pr.await_count == 0


def test_github_refusing_the_pr_leaves_the_run_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = fix(tmp_path, monkeypatch, FakeLLMClient(CLEAN), refuse="branch exists")

    assert result.exit_code == 2 and "branch exists" in result.output, result.output
    assert stage_of(tmp_path) == "REVIEWED"


def test_an_incomplete_review_with_an_important_finding_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = LLMError("down", provider="fake")
    client = FakeLLMClient([FOUND, down, NOTHING, NOTHING, CONFIRMED])

    result, hub = fix(tmp_path, monkeypatch, client)

    assert result.exit_code == 1 and "found something important" in result.output, result.output
    assert "Incomplete review" in result.output
    assert hub.open_draft_pr.await_count == 0 and stage_of(tmp_path) == "NO_VALID_FIX"


def test_a_configured_secret_in_a_finding_is_never_printed_or_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = "-".join(["not", "a", "real", "token", "for", "tests"])
    found = submit(
        findings=[
            {
                "path": "a.py",
                "line": 1,
                "severity": "important",
                "claim": f"leaks {fake}",
                "evidence": f"prints {fake}",
            }
        ]
    )
    confirmed = submit(
        verdict="confirmed", severity="important", basis="defect", reason=f"saw {fake}"
    )
    client = FakeLLMClient([found, NOTHING, NOTHING, NOTHING, confirmed])

    result, _ = fix(tmp_path, monkeypatch, client, token=fake)

    assert result.exit_code == 1 and "leaks [redacted]" in result.output, result.output
    assert fake not in result.output
    saved = [p for p in (tmp_path / "runs").rglob("*") if p.is_file()]
    assert {"review.md", "review.json", "state.json", "trace.jsonl"} <= {p.name for p in saved}
    for path in saved:
        assert fake not in path.read_text(encoding="utf-8"), path.name


def test_fix_and_review_share_one_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LLM client keeps connections bound to the loop that opened them: a review on a
    second loop failed live with `RuntimeError: Event loop is closed`."""
    loops: list[asyncio.AbstractEventLoop] = []
    within = cli._within

    async def watched(work: Any, minutes: float) -> Any:
        loops.append(asyncio.get_running_loop())
        return await within(work, minutes)

    monkeypatch.setattr(cli, "_within", watched)

    result, _ = fix(tmp_path, monkeypatch, FakeLLMClient(CLEAN))

    assert result.exit_code == 0, result.output
    assert len(loops) == 2 and loops[0] is loops[1]


def test_the_pr_author_writes_the_text_and_its_cost_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def author(*args: object, **kwargs: object) -> tuple[PRDescription, float]:
        return PRDescription(title="fix: the crash", body="Returns 1 now."), 0.125

    monkeypatch.setattr(cli, "describe_fix", author)

    result, hub = fix(tmp_path, monkeypatch, FakeLLMClient(CLEAN))

    assert result.exit_code == 0, result.output
    assert hub.open_draft_pr.await_args.kwargs["title"] == "fix: the crash"
    assert f"cost {cost_text(0.625, True)}" in result.output, result.output
