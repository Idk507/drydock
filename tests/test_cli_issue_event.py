"""`drydock issue-event`: one event file, as a GitHub Actions job gives it. No network."""

import json
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner, Result

from drydock import cli_steward
from drydock.agents.steward import IssueRequested
from drydock.cli import app
from drydock.pipelines.issue_fix import IssueResult

from .test_cli_steward import settings_env


def invoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user: str,
    reason: str = "",
    flags: Sequence[str] = (),
    real: bool = False,  # run `_Run.fix_issue` itself
) -> tuple[Result, AsyncMock]:
    settings_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-real-token")  # secret-scan: allow
    hub = AsyncMock()
    hub.__aenter__.return_value = hub
    hub.permission.side_effect = lambda name: "write" if name == "amy" else "read"
    monkeypatch.setattr(cli_steward, "GitHub", lambda *args: hub)
    fix = AsyncMock(return_value=(IssueResult(outcome="DRY_RUN", reason=reason), "$0"))
    if not real:
        monkeypatch.setattr(cli_steward._Run, "fix_issue", fix)
    person = {"login": user, "type": "User"}
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "repository": {"full_name": "o/r"},
                "action": "created",
                "issue": {"number": 7, "title": "t", "state": "open"},
                "comment": {"body": "@drydock fix", "user": person},
            }
        ),
        encoding="utf-8",
    )
    args = [
        "issue-event",
        "--github",
        "o/r",
        "--event",
        "issue_comment",
        "--payload",
        str(event),
        *flags,
    ]
    return CliRunner().invoke(app, args), fix


def test_a_writer_starts_a_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, fix = invoke(tmp_path, monkeypatch, "amy")

    assert result.exit_code == 0 and "DRY_RUN" in result.output, result.output
    assert fix.await_args is not None and isinstance(fix.await_args.args[0], IssueRequested)


def test_others_do_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, fix = invoke(tmp_path, monkeypatch, "mallory")

    assert result.exit_code == 0 and "no write access" in result.output, result.output
    assert fix.await_count == 0


def test_test_output_cannot_give_actions_workflow_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = invoke(tmp_path, monkeypatch, "amy", "failed\n::add-mask::x\r::error::y")

    assert "failed" in result.output and "::" not in result.output, result.output


@pytest.mark.parametrize("flags", [[], ["--mode", "solo", "--no-memory"]])
def test_a_triggered_fix_gets_the_repos_memory_and_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    pipeline = AsyncMock(return_value=IssueResult(outcome="PR_OPENED", url="u", run_id="r1"))
    attached: list[tuple[str, str, str]] = []
    monkeypatch.setattr(cli_steward, "fix_from_issue", pipeline)
    monkeypatch.setattr(
        cli_steward,
        "attach_pr",
        lambda memory, run_id, url: attached.append((memory.repo, run_id, url)),
    )

    result, _ = invoke(tmp_path, monkeypatch, "amy", flags=flags, real=True)

    assert result.exit_code == 0 and pipeline.await_args is not None, result.output
    given = pipeline.await_args.kwargs
    if flags:
        assert given["mode"] == "solo" and given["memory"] is None and not attached
    else:
        # Keyed as a checkout of the repository is by `repo_key`, so `fix` shares it.
        assert given["mode"] == "pipeline" and given["memory"].repo == "o/r"
        assert attached == [("o/r", "r1", "u")]


def test_a_triggered_fix_honours_the_configured_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_env(tmp_path, monkeypatch)
    monkeypatch.setenv("DRYDOCK_STEWARD_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("DRYDOCK_PATCH_MAX_LINES", "17")

    run = cli_steward._Run("o/r", "", push=False)

    assert run.state.max_attempts == 1
    assert run.spawner.fresh().caps.patch_max_lines == 17
