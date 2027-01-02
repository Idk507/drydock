"""An issue-event run's own folder says how it ended, for `drydock runs`. Nothing is executed."""

from pathlib import Path

import pytest

from drydock.cli_runs import load_run

from .test_issue_fix import World


async def test_the_run_folder_records_issue_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, monkeypatch)
    world.stage = "NO_VALID_FIX"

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
