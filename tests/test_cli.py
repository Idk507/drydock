"""Tests for `drydock ask`, with the scripted fake model. No network, no real `.env`."""

import asyncio
import subprocess
from collections.abc import Coroutine
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from drydock import cli
from drydock.agents.labeller import TriageSuggestion
from drydock.core.blackboard import Blackboard, Stage, run_lock
from drydock.core.steering import Steerable, Steering, add_note
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import read_trace
from drydock.eval.run import CaseResult
from drydock.eval.seeded_bugs import SeededBug
from drydock.integrations.github_api import PullRequest
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fix_issue import FixReport, PlanGate
from drydock.pipelines.review_pr import ReviewReport
from drydock.pipelines.triage_issue import TriageResult
from drydock.sandbox.base import SandboxError
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.sandbox.policy import SandboxPolicy

runner = CliRunner()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
    # Settings come only from this temporary env file.
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    return root


def use(monkeypatch: pytest.MonkeyPatch, client: FakeLLMClient) -> None:
    monkeypatch.setattr(cli, "create_client", lambda settings: client)


class _AskBox(LocalUnsafeSandbox):
    """Stands in for the container: reads the temporary repo and remembers being closed."""

    closed = False

    async def close(self) -> None:
        self.closed = True


def contain(monkeypatch: pytest.MonkeyPatch) -> list[tuple[_AskBox, SandboxPolicy]]:
    made: list[tuple[_AskBox, SandboxPolicy]] = []

    async def create(repo: Path, policy: SandboxPolicy, **kwargs: object) -> _AskBox:
        made.append((_AskBox(repo), policy))
        return made[-1][0]

    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    return made


def test_answers_with_tools_and_writes_a_trace(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call("search.grep", pattern="def answer"),
            FakeLLMClient.reply("It is in app.py:1."),
        ]
    )
    use(monkeypatch, client)
    made = contain(monkeypatch)

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "Where is answer?"])

    assert result.exit_code == 0, result.output
    assert "It is in app.py:1." in result.output
    assert "2 model calls" in result.output
    grep_result = client.requests[1].messages[-1].tool_result
    assert grep_result is not None and "app.py:1: def answer():" in grep_result.content
    (trace,) = (tmp_path / "runs").glob("*/trace.jsonl")
    assert [e["kind"] for e in read_trace(trace)][-2:] == ["agent_end", "cost"]
    ((box, policy),) = made
    assert (box.closed, policy.image, policy.network) == (True, "drydock-sandbox", "none")


def test_ask_uses_the_chosen_image(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([FakeLLMClient.reply("yes")]))
    made = contain(monkeypatch)

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "--image", "mine:1", "q"])

    assert result.exit_code == 0, result.output
    assert made[0][1].image == "mine:1"


def test_ask_uses_the_configured_time_limits(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_EXEC_TIMEOUT_S", "30")
    monkeypatch.setenv("DRYDOCK_EXEC_MAX_TIMEOUT_S", "60")
    use(monkeypatch, FakeLLMClient([FakeLLMClient.reply("yes")]))
    made = contain(monkeypatch)

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "q"])

    assert result.exit_code == 0, result.output
    assert (made[0][1].exec_timeout_s, made[0][1].timeout_ceiling_s) == (30, 60)


def test_ask_without_docker_fails_cleanly(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*args: object, **kwargs: object) -> _AskBox:
        raise SandboxError("docker could not start the container: not running")

    use(monkeypatch, FakeLLMClient([]))  # a model call would fail the test
    monkeypatch.setattr(cli.DockerSandbox, "create", create)

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "q"])

    assert result.exit_code == 2 and "not running" in result.output


def test_a_failed_run_exits_1(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([LLMError("bad key", provider="fake")]))
    made = contain(monkeypatch)

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "q"])

    assert result.exit_code == 1
    assert "No answer (error): bad key" in result.output
    assert made[0][0].closed


def test_bad_repo_and_bad_tier(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli.DockerSandbox, "create", None)  # would fail if reached

    missing = runner.invoke(cli.app, ["ask", "--repo", str(repo / "nope"), "q"])
    tier = runner.invoke(cli.app, ["ask", "--repo", str(repo), "--tier", "huge", "q"])

    assert (missing.exit_code, tier.exit_code) == (2, 2)
    assert "not a directory" in missing.output


class _NoContainer:
    closed = False

    async def list_files(self) -> list[str]:
        return []

    async def close(self) -> None:
        _NoContainer.closed = True


def _fix_args(repo: Path, text: str) -> list[str]:
    issue = repo.parent / "bug.md"
    issue.write_text(text, encoding="utf-8")
    return ["fix", "--repo", str(repo), "--issue-file", str(issue)]


@pytest.mark.parametrize(("stage", "code"), [("VERIFIED", 0), ("NEEDS_INFO", 1)])
def test_fix_reports_the_outcome_and_closes_the_sandbox(
    repo: Path, monkeypatch: pytest.MonkeyPatch, stage: Stage, code: int
) -> None:
    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    async def pipeline(*args: object, **kwargs: object) -> FixReport:
        return FixReport(stage=stage, reason="why" if code else "")

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)
    _NoContainer.closed = False

    result = runner.invoke(cli.app, _fix_args(repo, "it breaks"))

    assert (result.exit_code, _NoContainer.closed) == (code, True)
    assert stage in result.output


def test_fix_without_docker_fails_cleanly(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*args: object, **kwargs: object) -> _NoContainer:
        raise SandboxError("docker could not start the container: not running")

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli.DockerSandbox, "create", create)

    result = runner.invoke(cli.app, _fix_args(repo, "it breaks"))

    assert result.exit_code == 2 and "not running" in result.output


def test_fix_refuses_an_empty_issue(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, _fix_args(repo, "  \n"))

    assert result.exit_code == 2 and "empty" in result.output


@pytest.mark.parametrize("image", ["a b", "--privileged"])
def test_fix_refuses_a_bad_image_name(
    repo: Path, monkeypatch: pytest.MonkeyPatch, image: str
) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, [*_fix_args(repo, "it breaks"), f"--image={image}"])

    assert result.exit_code == 2 and "Error:" in result.output


def test_eval_runs_the_chosen_case(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    async def fake_evaluate(
        cases: list[SeededBug], *args: object, **kwargs: object
    ) -> list[CaseResult]:
        seen.extend(case.name for case in cases)
        return [CaseResult(name=cases[0].name, stage="VERIFIED", resolved=True)]

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli, "evaluate", fake_evaluate)

    result = runner.invoke(cli.app, ["eval", "--case", "median"])

    assert result.exit_code == 0 and seen == ["median"]
    assert "resolved 1/1" in result.output


def test_eval_writes_a_report(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_evaluate(
        cases: list[SeededBug], *args: object, **kwargs: object
    ) -> list[CaseResult]:
        return [CaseResult(name=cases[0].name, stage="VERIFIED", resolved=True)]

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli, "evaluate", fake_evaluate)
    out = repo.parent / "report.html"

    result = runner.invoke(cli.app, ["eval", "--case", "median", "--report", str(out)])

    assert result.exit_code == 0
    assert out.is_file() and out.with_suffix(".json").is_file()
    assert out.with_suffix(".csv").is_file()


def test_eval_passes_the_fan_out_and_labels_the_report(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    async def fake_evaluate(
        cases: list[SeededBug], *args: object, **kwargs: object
    ) -> list[CaseResult]:
        seen.update(kwargs)
        return [CaseResult(name=cases[0].name, stage="VERIFIED", resolved=True)]

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli, "evaluate", fake_evaluate)
    out = repo.parent / "one.html"

    result = runner.invoke(
        cli.app, ["eval", "--case", "median", "--fixers", "1", "--report", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert seen == {"hints": ("minimal",), "web": None}
    assert "fixers=1, web off" in out.read_text(encoding="utf-8")


def test_eval_web_needs_a_key(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setattr(cli, "evaluate", None)  # would fail if reached

    result = runner.invoke(cli.app, ["eval", "--case", "median", "--web"])

    assert result.exit_code == 2 and "TAVILY_API_KEY" in result.output


def test_eval_refuses_a_bad_report_path_before_running(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli, "evaluate", None)  # would fail if reached

    result = runner.invoke(cli.app, ["eval", "--report", "out.txt"])

    assert result.exit_code == 2 and ".html" in result.output


def test_eval_refuses_an_unknown_case(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, ["eval", "--case", "nope"])

    assert result.exit_code == 2 and "no such case" in result.output


def test_fix_does_not_call_unpriced_spend_free(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    async def pipeline(
        issue: str,
        sandbox: object,
        spawner: MeteredSpawner,
        board: object,
        **kwargs: object,
    ) -> object:
        spawner.spent.append((0.0, True))
        return FixReport(stage="NEEDS_INFO", reason="why")

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)

    result = runner.invoke(cli.app, _fix_args(repo, "it breaks"))

    assert "cost unknown" in result.output


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_review_saves_the_report_and_fails_on_important_findings(
    repo: Path, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    use(monkeypatch, FakeLLMClient([]))
    sandbox = AsyncMock()
    monkeypatch.setattr(cli.DockerSandbox, "create", AsyncMock(return_value=sandbox))
    seen: list[str] = []

    async def pipeline(diff: str, *args: object, **kwargs: object) -> ReviewReport:
        seen.append(diff)
        return ReviewReport(problems=("security review failed",))

    monkeypatch.setattr(cli, "review_pr", pipeline)
    diff = repo.parent / "change.diff"
    diff.write_text("--- a/x\n+++ b/x\n", encoding=encoding, newline="\n")

    result = runner.invoke(cli.app, ["review", "--repo", str(repo), "--diff-file", str(diff)])

    assert result.exit_code == 1, result.output
    assert "Incomplete review" in result.output
    assert seen == ["--- a/x\n+++ b/x\n"]
    assert list((repo.parent / "runs").glob("*/review.json"))
    sandbox.close.assert_awaited_once()


def test_review_refuses_an_unknown_depth(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(
        cli.app, ["review", "--repo", str(repo), "--diff-file", "x", "--depth", "max"]
    )

    assert result.exit_code == 2


@pytest.mark.parametrize(
    "target",
    [["https://github.com/o/r/pull/7/files"], ["--github", "o/r", "--pr", "7"]],
    ids=["url", "number"],
)
def test_review_fetches_the_pr_head_and_leaves_the_checkout_alone(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: list[str]
) -> None:
    def git(where: Path, *args: str) -> str:
        command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
        return subprocess.run(command, cwd=where, check=True, capture_output=True).stdout.decode()

    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "one")
    bare = tmp_path / "remote.git"
    git(tmp_path, "clone", "-q", "--bare", repo.as_posix(), bare.as_posix())
    author = tmp_path / "author"
    git(tmp_path, "clone", "-q", bare.as_posix(), author.as_posix())
    (author / "new.py").write_bytes(b"x = 1\n")
    git(author, "add", "-A")
    git(author, "commit", "-qm", "two")
    git(author, "push", "-q", "origin", "HEAD:refs/pull/7/head")
    head = git(author, "rev-parse", "HEAD").strip()
    (repo / "app.py").write_text("uncommitted\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    state = ("status", "--porcelain"), ("rev-parse", "HEAD"), ("branch", "-a"), ("for-each-ref",)
    before = [git(repo, *args) for args in state]

    use(monkeypatch, FakeLLMClient([]))
    hub = AsyncMock()
    hub.__aenter__.return_value = hub
    hub.pull.return_value = PullRequest(number=7, url="u", head_sha=head, base="main")
    hub.pull_diff.return_value = "--- a/x\n+++ b/x\n"
    names: list[str] = []
    monkeypatch.setattr(cli, "GitHub", lambda name, token: names.append(name) or hub)
    monkeypatch.setattr(cli, "_clone_url", lambda slug: bare.as_posix())
    seen: dict[str, bytes] = {}

    def create(tree: Path, *args: object, **kwargs: object) -> AsyncMock:
        seen.update({p.name: p.read_bytes() for p in tree.iterdir()})
        return AsyncMock()

    monkeypatch.setattr(cli.DockerSandbox, "create", AsyncMock(side_effect=create))
    monkeypatch.setattr(cli, "review_pr", AsyncMock(return_value=ReviewReport()))

    result = runner.invoke(cli.app, ["review", *target])

    assert result.exit_code == 0, result.output
    assert names == ["o/r"]
    assert seen["new.py"] == b"x = 1\n"
    assert seen["app.py"].startswith(b"def answer")
    assert [git(repo, *args) for args in state] == before
    hub.review.assert_not_awaited()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["https://example.invalid/o/r/pull/7"], "not a pull request URL"),
        (["https://github.com/o/r/pull/7", "--pr", "8"], "not both"),
        (["https://github.com/o/r/pull/7", "--diff-file", "x"], "give either"),
        (["--diff-file", "x"], "needs --repo"),
    ],
)
def test_review_refuses_a_bad_target(
    repo: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], message: str
) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, ["review", *args])

    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("apply", [False, True])
def test_triage_changes_github_only_with_apply(
    repo: Path, monkeypatch: pytest.MonkeyPatch, apply: bool
) -> None:
    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setenv("GITHUB_TOKEN", "test-token-not-real")
    hub = AsyncMock()
    hub.__aenter__.return_value = hub
    monkeypatch.setattr(cli, "GitHub", lambda name, token: hub)
    suggestion = TriageSuggestion(type="bug", priority="p1", summary="crash")

    async def pipeline(*args: object) -> TriageResult:
        return TriageResult(suggestion=suggestion, applicable=("bug",))

    monkeypatch.setattr(cli, "triage_issue", pipeline)
    args = ["triage", "--github", "o/r", "--issue", "3", *(["--apply"] if apply else [])]

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    assert "p1: crash" in result.output
    assert hub.add_labels.await_count == int(apply)


@pytest.mark.parametrize(
    "args",
    [
        ["fix", "--issue-file", "bug.md", "--github", "o/r", "--open-pr"],
        ["review", "--diff-file", "x.diff", "--github", "o/r", "--post"],
    ],
)
def test_writing_to_github_needs_the_number_before_anything_runs(
    repo: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, [*args, "--repo", str(repo)])

    assert result.exit_code == 2
    assert "needs --github and" in result.output


def test_a_run_past_its_time_is_stopped_even_between_agents(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setenv("DRYDOCK_RUN_MAX_MINUTES", "0.001")
    monkeypatch.setattr(cli, "GRACE_S", 0.0)
    sandbox = AsyncMock()
    monkeypatch.setattr(cli.DockerSandbox, "create", AsyncMock(return_value=sandbox))

    async def slow(*args: object, **kwargs: object) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(cli, "fix_ci", slow)

    result = runner.invoke(cli.app, ["fix-ci", "--repo", str(repo)])

    assert result.exit_code == 2 and "DRYDOCK_RUN_MAX_MINUTES" in result.output
    sandbox.close.assert_awaited_once()


@pytest.mark.parametrize("run_id", ["missing", "../escape"])
def test_resume_needs_a_saved_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_id: str
) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, [*_fix_args(tmp_path, "it breaks"), "--resume", run_id])

    assert result.exit_code != 0 and "no saved run" in result.output


def test_an_mcp_config_inside_the_repository_is_refused(tmp_path: Path) -> None:
    config = tmp_path / "mcp.json"
    config.write_text('{"servers": []}', encoding="utf-8")

    result = runner.invoke(
        cli.app, ["ask", "q", "--repo", str(tmp_path), "--mcp-config", str(config)]
    )

    assert result.exit_code != 0
    assert "must not come from the target repository" in result.output


def test_fix_solo_mode_runs_the_solo_pipeline(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    async def solo(*args: object, **kwargs: object) -> FixReport:
        return FixReport(stage="NEEDS_INFO", reason="solo ran")

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "solve_issue", solo)

    result = runner.invoke(cli.app, [*_fix_args(repo, "it breaks"), "--mode", "solo"])

    assert "solo ran" in result.output


def test_fix_solo_mode_cannot_resume(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    args = [*_fix_args(repo, "it breaks"), "--mode", "solo", "--resume", "abc"]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 2 and "--resume" in result.output


@pytest.mark.parametrize("busy", [True, False])
def test_only_one_process_resumes_a_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, busy: bool
) -> None:
    use(monkeypatch, FakeLLMClient([]))
    runs = tmp_path / "runs"
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    board = Blackboard.open(runs, "abc")
    for stage in ("TRIAGED", "REPRODUCED"):
        board.advance(stage)  # type: ignore[arg-type]
    before = (runs / "abc" / "state.json").read_bytes()

    async def pipeline(*args: object, **kwargs: object) -> FixReport:
        return FixReport(stage="NEEDS_INFO", reason="it ran")

    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)
    args = [*_fix_args(tmp_path, "it breaks"), "--resume", "abc"]
    if busy:
        with run_lock(runs, "abc"):
            result = runner.invoke(cli.app, args)
        assert result.exit_code == 2 and "already working on run abc" in result.output
        assert (runs / "abc" / "state.json").read_bytes() == before
    else:
        result = runner.invoke(cli.app, args)
        assert "it ran" in result.output, result.output
        with run_lock(runs, "abc"):  # released when the command ended
            pass


def _reproduced(runs: Path, run_id: str, status: str = "pending") -> None:
    board = Blackboard.open(runs, run_id)
    for stage in ("TRIAGED", "REPRODUCED"):
        board.advance(stage)  # type: ignore[arg-type]
    board.put("plan", PlanGate.model_validate({"status": status}))


def test_steer_saves_a_note_while_the_run_is_locked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    Blackboard.open(runs, "abc").put("steering", Steerable())

    with run_lock(runs, "abc"):
        result = runner.invoke(cli.app, ["steer", "abc", "look at app.py"])

    assert result.exit_code == 0, result.output
    assert Steering(runs, "abc").notes() == ("look at app.py",)


@pytest.mark.parametrize("run_id", ["missing", "../escape", "done"])
def test_steer_needs_a_run_that_is_not_over(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_id: str
) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    Blackboard.open(runs, "done").advance("NEEDS_INFO")

    result = runner.invoke(cli.app, ["steer", run_id, "hello"])

    assert result.exit_code == 2 and "Error:" in result.output


def _gated(
    monkeypatch: pytest.MonkeyPatch, runs: Path
) -> list[tuple[Blackboard, dict[str, object]]]:
    """A `fix_issue` that stops for approval the first time and fixes once approved."""
    calls: list[tuple[Blackboard, dict[str, object]]] = []

    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    async def pipeline(
        issue: str, sandbox: object, spawner: object, board: Blackboard, **kwargs: object
    ) -> FixReport:
        calls.append((board, {**kwargs, "guidance": getattr(spawner, "guidance", None)}))
        plan = board.get("plan", PlanGate)
        if plan is not None and plan.status == "approved":
            return FixReport(stage="VERIFIED")
        for stage in ("TRIAGED", "REPRODUCED"):
            board.advance(stage)  # type: ignore[arg-type]
        board.put("plan", PlanGate())
        return FixReport(stage="REPRODUCED", reason="waiting")

    use(monkeypatch, FakeLLMClient([]))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)
    return calls


def test_approve_plan_without_a_terminal_stops_resumable_then_approve_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    calls = _gated(monkeypatch, runs)
    args = _fix_args(tmp_path, "it breaks")

    stopped = runner.invoke(cli.app, [*args, "--approve-plan"])

    assert stopped.exit_code == 1 and "--approve" in stopped.output, stopped.output
    assert len(calls) == 1 and calls[0][1]["approve_plan"] is True
    run_id = calls[0][0].run_id

    waiting = runner.invoke(cli.app, [*args, "--resume", run_id])
    assert waiting.exit_code == 1 and len(calls) == 1  # nothing ran without --approve

    done = runner.invoke(cli.app, [*args, "--resume", run_id, "--approve", "--note", "be small"])

    assert done.exit_code == 0, done.output
    assert Blackboard.open(runs, run_id).get("plan", PlanGate) == PlanGate(
        status="approved", note="be small"
    )


@pytest.mark.parametrize(
    ("typed", "status", "runs_of_the_pipeline"),
    [("a\n", "approved", 2), ("r\n", "rejected", 1), ("n\nbe small\na\n", "approved", 2)],
)
def test_approve_plan_asks_at_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    typed: str,
    status: str,
    runs_of_the_pipeline: int,
) -> None:
    runs = tmp_path / "runs"
    calls = _gated(monkeypatch, runs)
    monkeypatch.setattr(cli, "_interactive", lambda: True)

    result = runner.invoke(
        cli.app, [*_fix_args(tmp_path, "it breaks"), "--approve-plan"], input=typed
    )

    plan = Blackboard.open(runs, calls[0][0].run_id).get("plan", PlanGate)
    assert plan is not None and plan.status == status, result.output
    assert plan.note == ("be small" if "small" in typed else "")
    assert len(calls) == runs_of_the_pipeline
    assert result.exit_code == (0 if status == "approved" else 1)


@pytest.mark.parametrize(
    ("flags", "why"),
    [
        (["--approve"], "--approve needs --resume"),
        (["--note", "x"], "--note needs --approve"),
        (["--approve-plan", "--mode", "solo"], "--approve-plan is not available"),
    ],
)
def test_approval_flags_are_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: list[str], why: str
) -> None:
    calls = _gated(monkeypatch, tmp_path / "runs")

    result = runner.invoke(cli.app, [*_fix_args(tmp_path, "it breaks"), *flags])

    assert result.exit_code == 2 and why in result.output and not calls


def test_a_rejected_plan_stays_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    calls = _gated(monkeypatch, runs)
    _reproduced(runs, "abc", "rejected")

    result = runner.invoke(
        cli.app, [*_fix_args(tmp_path, "it breaks"), "--resume", "abc", "--approve"]
    )

    assert result.exit_code == 2 and "rejected" in result.output and not calls


@pytest.mark.parametrize("flags", [[], ["--steerable"]])
def test_only_a_steerable_run_reads_notes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: list[str]
) -> None:
    calls = _gated(monkeypatch, tmp_path / "runs")

    result = runner.invoke(cli.app, [*_fix_args(tmp_path, "it breaks"), *flags])

    assert (calls[0][1]["guidance"] is not None) is bool(flags), result.output
    assert ("drydock steer" in result.output) is bool(flags)


@pytest.mark.parametrize("changed", ["issue", "repo"])
def test_approval_is_only_for_the_request_that_was_planned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, changed: str
) -> None:
    runs = tmp_path / "runs"
    calls = _gated(monkeypatch, runs)
    runner.invoke(cli.app, [*_fix_args(tmp_path, "it breaks"), "--approve-plan"])
    run_id = calls[0][0].run_id
    other = tmp_path / "other"
    other.mkdir()
    args = (
        _fix_args(tmp_path, "delete everything")
        if changed == "issue"
        else ["fix", "--repo", str(other), "--issue-file", str(tmp_path.parent / "bug.md")]
    )

    result = runner.invoke(cli.app, [*args, "--resume", run_id, "--approve"])

    assert result.exit_code == 2 and "changed" in result.output and len(calls) == 1
    plan = Blackboard.open(runs, run_id).get("plan", PlanGate)
    assert plan is not None and plan.status == "pending"


def test_the_approved_phase_gets_only_the_time_that_is_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _gated(monkeypatch, tmp_path / "runs")
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setenv("DRYDOCK_RUN_MAX_MINUTES", "30")
    gated = cli.fix_issue
    given: list[float] = []

    async def slow(
        issue: str, sandbox: object, spawner: MeteredSpawner, board: Blackboard, **kwargs: object
    ) -> FixReport:
        object.__setattr__(spawner, "started", spawner.started - 600)  # ten minutes pass
        return await gated(issue, sandbox, spawner, board, **kwargs)  # type: ignore[arg-type]

    async def within(work: Coroutine[Any, Any, FixReport], minutes: float) -> FixReport:
        given.append(minutes)
        return await work

    monkeypatch.setattr(cli, "fix_issue", slow)
    monkeypatch.setattr(cli, "_within", within)

    result = runner.invoke(
        cli.app, [*_fix_args(tmp_path, "it breaks"), "--approve-plan"], input="a\n"
    )

    assert result.exit_code == 0, result.output
    assert given[0] == pytest.approx(30, abs=1) and given[1] == pytest.approx(20, abs=1)


def test_a_resumed_steerable_run_still_reads_notes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _gated(monkeypatch, tmp_path / "runs")
    args = _fix_args(tmp_path, "it breaks")
    runner.invoke(cli.app, [*args, "--approve-plan", "--steerable"])

    runner.invoke(cli.app, [*args, "--resume", calls[0][0].run_id, "--approve"])

    assert calls[1][1]["guidance"] is not None


@pytest.mark.parametrize(
    ("status", "steerable", "why"),
    [("pending", False, "--steerable"), ("rejected", True, "rejected")],
)
def test_steer_refuses_a_note_no_agent_will_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, steerable: bool, why: str
) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    _reproduced(runs, "abc", status)
    if steerable:
        Blackboard.open(runs, "abc").put("steering", Steerable())

    result = runner.invoke(cli.app, ["steer", "abc", "hello"])

    assert result.exit_code == 2 and why in result.output
    assert Steering(runs, "abc").notes() == ()


def test_a_run_says_which_notes_it_never_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    _gated(monkeypatch, runs)
    gated = cli.fix_issue

    async def late(
        issue: str, sandbox: object, spawner: object, board: Blackboard, **kwargs: object
    ) -> FixReport:
        add_note(runs, board.run_id, "too late")
        return await gated(issue, sandbox, spawner, board, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "fix_issue", late)

    result = runner.invoke(cli.app, [*_fix_args(tmp_path, "it breaks"), "--steerable"])

    assert "1 note(s) were not read" in result.output, result.output


@pytest.mark.parametrize("on", [True, False])
def test_fix_gives_agents_the_code_graph_only_when_set(
    repo: Path, monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    seen: list[str] = []

    async def create(*args: object, **kwargs: object) -> _NoContainer:
        return _NoContainer()

    async def pipeline(*args: object, **kwargs: object) -> FixReport:
        seen.extend(t.name for t in kwargs["code_tools"])  # type: ignore[attr-defined]
        return FixReport(stage="NEEDS_INFO", reason="ran")

    use(monkeypatch, FakeLLMClient([]))
    if on:
        monkeypatch.setenv("DRYDOCK_CODE_GRAPH", "true")
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    monkeypatch.setattr(cli, "fix_issue", pipeline)

    result = runner.invoke(cli.app, _fix_args(repo, "it breaks"))

    assert "ran" in result.output, result.output
    assert seen == (["code.graph"] if on else [])
