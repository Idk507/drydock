"""An issue-event run's own folder says how it ended, for `drydock runs`. Nothing is executed."""

from pathlib import Path
from typing import Any

import pytest

from drydock.cli_runs import load_run
from drydock.core.trace import read_trace
from drydock.llm.client import LLMError
from drydock.pipelines import issue_fix
from drydock.pipelines.fix_issue import FixReport, trace_end

from .test_issue_fix import World


def record_ends(monkeypatch: pytest.MonkeyPatch, world: World) -> None:
    """The real pipeline records its own end; the fake one does it here."""

    async def pipeline(*args: Any, **kwargs: Any) -> FixReport:
        report = await world.pipeline(*args, **kwargs)
        trace_end(args[2].tracer, report)
        return report

    monkeypatch.setattr(issue_fix, "fix_issue", pipeline)


async def test_the_run_folder_records_issue_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, monkeypatch)
    world.stage = "NO_VALID_FIX"
    record_ends(monkeypatch, world)

    result = await world.run(replies=[])

    view = load_run(tmp_path / "runs", result.run_id, ())
    assert view is not None and view.stage == "NO_VALID_FIX"
    assert (view.repo, view.issue) == ("o/r", "o/r#7: Crash")
    assert view.reason.startswith("no patch passed") and not view.reason_inferred
    assert view.totals is None  # no agent ran: nothing to total, not a free run


async def test_an_error_is_recorded_by_its_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, monkeypatch)
    world.hub.default_branch.side_effect = RuntimeError("quotes code")

    with pytest.raises(RuntimeError):
        await world.run()

    [run] = [p for p in (tmp_path / "runs").iterdir() if (p / "state.json").is_file()]
    view = load_run(tmp_path / "runs", run.name, ())
    assert view is not None and view.reason == "the run failed: RuntimeError"


async def test_the_run_folder_gets_the_agents_the_job_traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, monkeypatch)

    result = await world.run()

    own = load_run(tmp_path / "runs", result.run_id, ())
    job = load_run(tmp_path / "runs", "t", ())
    assert own is not None and own.agents and own.totals is not None
    assert job is not None and [a.agent for a in job.agents] == [a.agent for a in own.agents]


@pytest.mark.parametrize(
    ("during", "replies", "reason"),
    [
        ("@drydock stop", None, "stop"),
        ("", [LLMError("down", provider="fake")] * 4, "review is incomplete"),
    ],
)
async def test_why_no_pull_request_followed_a_verified_fix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: str,
    replies: list[LLMError] | None,
    reason: str,
) -> None:
    world = World(tmp_path, monkeypatch)
    world.during = during

    result = await world.run(replies=replies)

    view = load_run(tmp_path / "runs", result.run_id, ())
    assert view is not None and reason in view.reason


async def test_the_end_of_a_run_is_recorded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, monkeypatch)
    world.stage = "NO_VALID_FIX"
    record_ends(monkeypatch, world)

    result = await world.run(replies=[])

    events = read_trace(tmp_path / "runs" / result.run_id / "trace.jsonl")
    assert [e["kind"] for e in events].count("run_end") == 1
