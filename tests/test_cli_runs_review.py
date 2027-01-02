"""Fixes from the review of `drydock runs`. No network, no model, no Docker, no real `.env`."""

import json
from pathlib import Path
from typing import Any

import pytest
from tests.fix_pr_fakes import BLOCKING, CLEAN
from tests.test_cli_fix_pr import fix
from typer.testing import CliRunner

from drydock import cli
from drydock.cli_runs import RunView, load_run
from drydock.core.hooks import AgentStop, CostRecorder
from drydock.core.messages import Usage
from drydock.core.trace import Tracer, traced_run
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines import review_fix
from drydock.pipelines.review_pr import ReviewReport
from drydock.sandbox.base import SandboxError


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


def make(runs: Path, run_id: str, *events: dict[str, Any]) -> None:
    (runs / run_id).mkdir(parents=True)
    lines = "".join(json.dumps(e) + "\n" for e in events)
    (runs / run_id / "trace.jsonl").write_text(lines, encoding="utf-8")


def at(second: int, kind: str, **data: Any) -> dict[str, Any]:
    return {"ts": f"2027-01-02T10:00:{second:02d}+00:00", "kind": kind, **data}


def view_of(runs: Path, run_id: str) -> RunView:
    view = load_run(runs, run_id, ())
    assert view is not None
    return view


def only_run(tmp_path: Path) -> RunView:
    (state,) = (tmp_path / "runs").glob("*/state.json")
    return view_of(tmp_path / "runs", state.parent.name)


@pytest.mark.parametrize("args", [["list"], ["show", "r"]])
def test_a_console_that_cannot_encode_the_text_does_not_crash(runs: Path, args: list[str]) -> None:
    make(runs, "r", at(0, "run_start", issue="a → 漢"))

    result = CliRunner(charset="cp1252").invoke(cli.app, ["runs", *args])

    assert result.exit_code == 0, repr(result.exception)


@pytest.mark.parametrize("unpriced", [[], ["some-model"]])
def test_an_old_trace_is_totalled_from_its_agents(runs: Path, unpriced: list[str]) -> None:
    usage = {"input_tokens": 100, "output_tokens": 10}
    end = at(5, "agent_end", agent="a", stop_reason="final", usage=usage, cost_usd=0.25)
    make(runs, "r", at(0, "agent_start", agent="a"), {**end, "unpriced_models": unpriced})

    totals = view_of(runs, "r").totals

    assert totals is not None and (totals.input_tokens, totals.output_tokens) == (100, 10)
    assert (totals.cost_usd, totals.unpriced) == (0.25, bool(unpriced))


def test_agents_with_no_usage_recorded_have_no_totals(runs: Path) -> None:
    make(runs, "r", at(0, "agent_start", agent="a"))

    result = CliRunner().invoke(cli.app, ["runs", "show", "r"])

    assert view_of(runs, "r").totals is None
    assert "totals not recorded" in result.output and "agents not recorded" not in result.output


@pytest.mark.parametrize("resume", [[at(20, "run_start")], []])
def test_a_resumed_run_pairs_an_end_with_its_own_start(
    runs: Path, resume: list[dict[str, Any]]
) -> None:
    make(
        runs,
        "r",
        at(0, "agent_start", agent="fixer-a"),  # killed
        *resume,
        at(50, "agent_start", agent="fixer-a"),
        at(55, "agent_end", agent="fixer-a", stop_reason="final"),
    )

    rows = [(a.stop_reason, a.seconds) for a in view_of(runs, "r").agents]

    assert rows == [("unfinished", None), ("final", 5.0)]


async def test_one_unpriced_agent_does_not_mark_the_next_run(runs: Path) -> None:
    for run_id in ("first", "second"):
        (runs / run_id).mkdir(parents=True)
    recorder = CostRecorder(shared := Tracer.for_run(runs, "shared"))
    for run_id, unpriced in (("first", True), ("second", False)):
        with traced_run(shared, runs / run_id):
            await recorder.agent_stop(
                AgentStop(agent="a", usage=Usage(), cost_usd=0.1, unpriced=unpriced)
            )

    first, second = view_of(runs, "first").totals, view_of(runs, "second").totals

    assert first is not None and first.unpriced
    assert second is not None and not second.unpriced


def test_a_failed_note_of_the_failure_does_not_hide_it(
    runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (runs / "r").mkdir(parents=True)

    def full(self: Tracer, kind: str, **data: Any) -> None:
        if kind == "run_failed":
            raise OSError("disk full")

    monkeypatch.setattr(Tracer, "event", full)

    with pytest.raises(ValueError, match="the real one"), traced_run(Tracer(), runs / "r"):
        raise ValueError("the real one")


def test_a_bad_env_file_setting_is_an_error_not_a_traceback(
    runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRYDOCK_ENV_FILE", "relative.env")

    for args in (["list"], ["show", "r"]):
        result = CliRunner().invoke(cli.app, ["runs", *args])
        assert result.exit_code == 2 and "Error: DRYDOCK_ENV_FILE" in result.output


def test_an_incomplete_review_is_the_recorded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fix(tmp_path, monkeypatch, FakeLLMClient([LLMError("down", provider="fake")] * 4))

    view = only_run(tmp_path)

    assert view.stage == "VERIFIED" and "review is incomplete" in view.reason


def test_a_review_that_failed_is_the_recorded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def review(*args: object, **kwargs: object) -> ReviewReport:
        raise SandboxError("docker is gone")

    monkeypatch.setattr(review_fix, "review_pr", review)

    fix(tmp_path, monkeypatch, FakeLLMClient([]))

    assert "docker is gone" in only_run(tmp_path).reason


def test_a_blocking_review_is_the_recorded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fix(tmp_path, monkeypatch, FakeLLMClient(BLOCKING))

    assert "found something important" in only_run(tmp_path).reason


def test_a_refused_pull_request_is_the_recorded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fix(tmp_path, monkeypatch, FakeLLMClient(CLEAN), refuse="branch exists")

    assert "branch exists" in only_run(tmp_path).reason
