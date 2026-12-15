"""Tests for `drydock ask`, with the scripted fake model. No network, no real `.env`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from drydock import cli
from drydock.core.trace import read_trace
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient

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

    result = runner.invoke(
        cli.app, ["ask", "--repo", str(repo), "--i-know-this-is-unsafe", "Where is answer?"]
    )

    assert result.exit_code == 0, result.output
    assert "It is in app.py:1." in result.output
    assert "2 model calls" in result.output
    grep_result = client.requests[1].messages[-1].tool_result
    assert grep_result is not None and "app.py:1: def answer():" in grep_result.content
    (trace,) = (tmp_path / "runs").glob("*/trace.jsonl")
    assert [e["kind"] for e in read_trace(trace)][-1] == "agent_end"


def test_refuses_without_the_unsafe_flag(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "q"])

    assert result.exit_code == 2
    assert "--i-know-this-is-unsafe" in result.output


def test_a_failed_run_exits_1(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([LLMError("bad key", provider="fake")]))

    result = runner.invoke(cli.app, ["ask", "--repo", str(repo), "--i-know-this-is-unsafe", "q"])

    assert result.exit_code == 1
    assert "No answer (error): bad key" in result.output


def test_bad_repo_and_bad_tier(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, FakeLLMClient([]))

    missing = runner.invoke(
        cli.app, ["ask", "--repo", str(repo / "nope"), "--i-know-this-is-unsafe", "q"]
    )
    tier = runner.invoke(
        cli.app,
        ["ask", "--repo", str(repo), "--i-know-this-is-unsafe", "--tier", "huge", "q"],
    )

    assert (missing.exit_code, tier.exit_code) == (2, 2)
    assert "not a directory" in missing.output
