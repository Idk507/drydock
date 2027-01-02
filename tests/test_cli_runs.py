"""`drydock runs list` and `show`. No network, no model, no Docker, no real `.env`."""

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from typer.testing import CliRunner

from drydock import cli, cli_runs
from drydock.core.agent import SUBMIT_TOOL
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.sandbox.policy import SandboxPolicy

runner = CliRunner()
SECRET = "nvapi-" + "abcdefghijklmnopqrstuvwxyz"  # secret-scan: allow (fake)


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    env = tmp_path / "test.env"
    env.write_text("", encoding="utf-8")
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


def event(kind: str, second: int = 0, **data: Any) -> str:
    return json.dumps({"ts": f"2027-01-02T10:00:{second:02d}+00:00", "kind": kind, **data})


def make(runs: Path, run_id: str, lines: list[str], state: dict[str, Any] | None = None) -> Path:
    folder = runs / run_id
    folder.mkdir(parents=True)
    (folder / "trace.jsonl").write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
    if state is not None:
        (folder / "state.json").write_text(
            json.dumps({"run_id": run_id, **state}), encoding="utf-8"
        )
    return folder


def usage(tokens: int) -> dict[str, int]:
    return {"input_tokens": tokens, "output_tokens": 10}


def agent(name: str, stop: str = "final", *, start: int = 0, end: int = 5) -> list[str]:
    return [
        event("agent_start", start, agent=name, task="t"),
        event(
            "agent_end", end, agent=name, stop_reason=stop, summary="s", turns=3, usage=usage(100)
        ),
        event("cost", end, agent=name, usage=usage(100), cost_usd=0.5, unpriced=False),
    ]


def show_json(run_id: str) -> dict[str, Any]:
    result = runner.invoke(cli.app, ["runs", "show", run_id, "--json"])
    assert result.exit_code == 0, result.output
    found: dict[str, Any] = json.loads(result.output)
    return found


def test_show_says_why_a_run_ended(runs: Path) -> None:
    make(
        runs,
        "r1",
        [
            event("run_start", repo="C:/p", issue="o/r#7", title="add subtracts"),
            *agent("triage"),
            *agent("fixer-minimal", "max_turns", start=10, end=40),
            event("baseline_run_lost", why="the suite timed out"),
            event("fixer_retry", agent="fixer-minimal", reason="the test still fails"),
            event("steering_delivered", agent="fixer-minimal", note="look at the parser"),
            event(
                "run_end",
                50,
                stage="NO_VALID_FIX",
                reason="no patch passed verification",
                attempts=[{"hint": "minimal", "ok": False, "reason": "breaks test_b"}],
            ),
        ],
        {"stage": "NO_VALID_FIX", "entries": {"plan": {"status": "approved", "note": ""}}},
    )

    found = show_json("r1")

    assert found["stage"] == "NO_VALID_FIX"
    assert found["reason"] == "no patch passed verification"
    assert (found["issue"], found["repo"]) == ("o/r#7: add subtracts", "C:/p")
    assert [a["agent"] for a in found["agents"]] == ["triage", "fixer-minimal"]
    fixer = found["agents"][1]
    assert (fixer["stop_reason"], fixer["turns"], fixer["seconds"]) == ("max_turns", 3, 30.0)
    assert fixer["input_tokens"] == 100
    assert (found["totals"]["input_tokens"], found["totals"]["cost"]) == (200, "$1.0000")
    assert found["rejected"] == [{"who": "fixer-minimal", "reason": "the test still fails"}]
    assert found["attempts"] == [{"who": "minimal", "reason": "breaks test_b"}]
    assert found["lost_baselines"] == ["the suite timed out"]
    assert (found["plan"], found["notes_delivered"]) == ("approved", 1)

    text = runner.invoke(cli.app, ["runs", "show", "r1"]).output
    parts = (
        "NO_VALID_FIX",
        "no patch passed",
        "o/r#7",
        "fixer-minimal",
        "max_turns",
        "the test still fails",
        "breaks test_b",
        "the suite timed out",
        "approved",
    )
    for part in parts:
        assert part in text


def test_an_older_run_gets_a_reason_from_its_agents(runs: Path) -> None:
    make(
        runs,
        "old",
        [*agent("triage"), *agent("reproducer", "budget", start=5, end=9)],
        {
            "stage": "NEEDS_INFO",
            "entries": {"triage": {"summary": "add subtracts"}},
        },
    )

    found = show_json("old")

    assert "reproducer" in found["reason"] and "budget" in found["reason"]
    assert found["reason_inferred"] is True
    assert (found["issue"], found["repo"]) == ("add subtracts", "")


def test_torn_missing_and_unknown_lines_are_survived(runs: Path) -> None:
    folder = make(
        runs,
        "torn",
        [
            '{"ts": "2027-01-02T10:00:00+00:00", "kind": "ag',
            "",
            "[1, 2]",
            '"text"',
            event("something_new", payload={"a": 1}),
            '{"kind": 5}',
            event("agent_end", agent="lonely", stop_reason="final", turns="three", usage="x"),
            event("cost", usage={"input_tokens": -4, "output_tokens": "9"}, cost_usd="NaN"),
            '{"kind": "cost", "cost_usd": NaN, "usage": null}',
            "[" * 100_000,
            '{"kind": "stage", "stage": "REVIEWED", "ts": "yesterday"}',
        ],
    )
    with (folder / "trace.jsonl").open("ab") as handle:
        handle.write(b'\xff\xfe\n{"kind": "agent_start", "agent": "cut')
    (folder / "state.json").write_text("{not json", encoding="utf-8")

    found = show_json("torn")

    assert found["stage"] == "REVIEWED"
    assert found["skipped_lines"] >= 5
    assert found["totals"]["input_tokens"] == 0


def test_a_cancelled_and_an_unfinished_agent_are_listed(runs: Path) -> None:
    make(
        runs,
        "c",
        [
            event("agent_start", 0, agent="fixer-a", task="t"),
            event("cost", 7, agent="fixer-a", usage=usage(40), cost_usd=0.0, unpriced=True),
            event("agent_cancelled", 7, agent="fixer-a", reason="the run's 7s are used up"),
            event("agent_refused", 7, agent="fixer-a", reason="the run's 7s are used up"),
            event("agent_start", 8, agent="fixer-b", task="t"),
        ],
    )

    found = show_json("c")

    rows = [(a["agent"], a["stop_reason"], a["input_tokens"]) for a in found["agents"]]
    assert rows == [("fixer-a", "cancelled", 40), ("fixer-b", "unfinished", 0)]
    assert found["totals"]["cost"] == "unpriced"


def test_a_very_large_trace_is_bounded(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def whole_file(*args: object, **kwargs: object) -> str:
        raise AssertionError("the trace must be streamed")

    lines = [x for n in range(500) for x in agent(f"a{n}")]
    lines += [event("fixer_retry", agent="f", reason=f"why {n}") for n in range(500)]
    lines.insert(0, event("tool_result", content="x" * (cli_runs.MAX_LINE_BYTES + 10)))
    make(runs, "big", lines)
    monkeypatch.setattr(Path, "read_text", whole_file)
    monkeypatch.setattr(Path, "read_bytes", whole_file)

    view = cli_runs.load_run(runs, "big", ())

    assert view is not None
    assert len(view.agents) == cli_runs.MAX_AGENTS and view.agents_omitted == 300
    assert len(view.rejected) == cli_runs.MAX_ITEMS and view.rejected[-1].reason == "why 499"
    assert view.totals.input_tokens == 50_000
    assert view.skipped_lines == 1


def test_trace_text_cannot_drive_the_terminal_or_leak_secrets(
    runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "plain-configured-token")
    hostile = f"\x1b]0;owned\x07\x1b[2J\x9b31m\u202e key {SECRET[:8]}\x1b[0m{SECRET[8:]}"
    make(
        runs,
        "h",
        [
            event("run_start", repo=hostile, issue="plain-configured-token"),
            event("agent_start", agent=hostile, task="t"),
            event("run_end", stage="NEEDS_INFO", reason=hostile + "\nsecond line"),
        ],
    )

    for args in (["show", "h"], ["show", "h", "--json"], ["list"]):
        output = runner.invoke(cli.app, ["runs", *args]).output
        assert not any(c in output for c in "\x1b\x9b\x07\u202e"), args
        assert "\\u001b" not in output
        assert SECRET not in output and "plain-configured-token" not in output
        assert "[redacted]" in output


@pytest.mark.parametrize("run_id", ["..", ".", "../x", "..\\x", "a/b", "C:\\x", "", "a b"])
def test_a_run_id_cannot_leave_the_runs_folder(runs: Path, run_id: str) -> None:
    runs.mkdir()
    (runs.parent / "trace.jsonl").write_text(event("run_end", reason="outside"), encoding="utf-8")

    result = runner.invoke(cli.app, ["runs", "show", run_id])

    assert result.exit_code == 2
    assert "outside" not in result.output


def test_list_is_newest_first_and_limited(runs: Path) -> None:
    for day in (1, 2, 3):
        make(runs, f"2027010{day}-000000-abc", [], {"stage": "NEEDS_INFO"})
    (runs / "memory.db").write_text("", encoding="utf-8")
    (runs / "not-a-run").mkdir()

    result = runner.invoke(cli.app, ["runs", "list", "--limit", "2"])

    assert result.exit_code == 0, result.output
    rows = [x for x in result.output.splitlines() if x.startswith("2027")]
    assert [x[:8] for x in rows] == ["20270103", "20270102"]
    assert "1 more" in result.output


def test_no_runs_and_unknown_run(runs: Path) -> None:
    assert "No runs" in runner.invoke(cli.app, ["runs", "list"]).output
    assert runner.invoke(cli.app, ["runs", "show", "nothing"]).exit_code == 2
    assert not runs.exists()


def test_reading_changes_nothing_and_takes_no_lock(runs: Path) -> None:
    folder = make(runs, "r", agent("triage"), {"stage": "FIXING"})
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}

    for args in (["list"], ["show", "r"]):
        assert runner.invoke(cli.app, ["runs", *args]).exit_code == 0

    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()} == before


class _Box(LocalUnsafeSandbox):
    async def close(self) -> None:
        pass


def fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: FakeLLMClient, *extra: str
) -> Result:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    issue = tmp_path / "bug.md"
    issue.write_text("# How do I use this?\n", encoding="utf-8")

    async def create(repo: Path, policy: SandboxPolicy, **kwargs: object) -> _Box:
        return _Box(repo)

    monkeypatch.setattr(cli, "create_client", lambda settings: client)
    monkeypatch.setattr(cli.DockerSandbox, "create", create)
    return runner.invoke(cli.app, ["fix", "--repo", str(repo), "--issue-file", str(issue), *extra])


@pytest.mark.parametrize("mode", ["pipeline", "solo"])
def test_a_fix_run_records_how_it_started_and_ended(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    triage = {"type": "question", "severity": "low", "summary": "a question", "is_actionable": True}
    reply = FakeLLMClient.tool_call(SUBMIT_TOOL, **triage)  # type: ignore[arg-type]

    fix(tmp_path, monkeypatch, FakeLLMClient([reply]), "--mode", mode)

    [folder] = runs.iterdir()
    found = show_json(folder.name)
    assert found["stage"] == "NEEDS_INFO" and "question" in found["reason"]
    assert found["reason_inferred"] is False
    assert found["issue"].endswith("How do I use this?")
    assert found["repo"].endswith("repo")


def test_a_fix_run_that_fails_records_the_error(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args: object, **kwargs: object) -> None:
        raise LLMError("the provider is down", provider="fake")

    monkeypatch.setattr(cli, "fix_issue", broken)

    fix(tmp_path, monkeypatch, FakeLLMClient([]))

    [folder] = runs.iterdir()
    assert "the provider is down" in show_json(folder.name)["reason"]
