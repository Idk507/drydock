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
    assert view.totals.cost == "unpriced"  # its agents are traced elsewhere: not free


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
