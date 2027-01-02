"""`drydock runs` finds a run's agents when the command traces many runs into one folder."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from drydock import cli
from drydock.cli_runs import load_run
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.subagent import Spawner
from drydock.core.trace import Tracer
from drydock.eval.run import evaluate
from drydock.eval.seeded_bugs import CASES
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox

runner = CliRunner()


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


class _Box(LocalUnsafeSandbox):
    async def close(self) -> None:
        pass


def _case_folders(runs: Path) -> list[str]:
    return [p.name for p in runs.iterdir() if p.name != "shared"]


async def test_each_eval_case_keeps_its_own_agents(runs: Path, tmp_path: Path) -> None:
    triage = {"type": "question", "severity": "low", "summary": "a question", "is_actionable": True}
    reply = FakeLLMClient.tool_call(SUBMIT_TOOL, **triage)  # type: ignore[arg-type]
    shared = Tracer.for_run(runs, "shared")

    async def create(source: Path) -> _Box:
        return _Box(source)

    await evaluate(
        CASES[:2], create, Spawner(FakeLLMClient([reply, reply]), shared), runs, tmp_path
    )

    ids = _case_folders(runs)
    assert len(ids) == 2
    names = []
    for run_id in ids:
        view = load_run(runs, run_id, ())
        assert view is not None and view.totals is not None
        assert [a.agent for a in view.agents] == ["triage"]
        assert view.stage == "NEEDS_INFO" and "question" in view.reason
        names.append(view.issue)
    assert sorted(names) == sorted(case.name for case in CASES[:2])
    whole = load_run(runs, "shared", ())
    assert whole is not None and whole.stage == "shared"
    assert len(whole.agents) == 2 and all(run_id in whole.reason for run_id in ids)


def test_a_run_without_its_agents_does_not_show_zeros(runs: Path) -> None:
    folder = runs / "old"
    folder.mkdir(parents=True)
    state = {"run_id": "old", "stage": "VERIFIED", "entries": {}}
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")

    shown = runner.invoke(cli.app, ["runs", "show", "old"])
    as_json = runner.invoke(cli.app, ["runs", "show", "old", "--json"])

    assert "agents not recorded in this folder" in shown.output
    assert "total:" not in shown.output and "0 in" not in shown.output
    assert json.loads(as_json.output)["totals"] is None
    assert "not recorded" in runner.invoke(cli.app, ["runs", "list"]).output


def test_the_steward_folder_is_not_a_run(runs: Path) -> None:
    (runs / "steward").mkdir(parents=True)
    (runs / "steward" / "state.json").write_text('{"pulls": {}}', encoding="utf-8")

    assert "No runs" in runner.invoke(cli.app, ["runs", "list"]).output
    assert runner.invoke(cli.app, ["runs", "show", "steward"]).exit_code == 2
