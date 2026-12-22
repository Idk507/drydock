"""The Steward's pure decisions: what counts as a command and which events start a run."""

from typing import Any

import pytest

from drydock.agents.steward import (
    MARKER,
    CiFailed,
    Ignored,
    StopRequested,
    actions,
    is_stop_command,
    may_command,
    pushed_comment,
)
from drydock.pipelines.verify import Attempt, FileChange


@pytest.mark.parametrize(
    "body",
    [
        "@drydock stop",
        "please\n@Drydock  STOP!\nthanks",
        "```pytest -q``` fails\n@drydock stop",  # inline code, not an opening fence
        "~~~\n```\n~~~\n@drydock stop",
    ],
)
def test_a_stop_on_its_own_line(body: str) -> None:
    assert is_stop_command(body)


@pytest.mark.parametrize(
    "body",
    [
        "> @drydock stop",
        "    @drydock stop",
        "```\n@drydock stop\n```",
        "<!--\n@drydock stop\n-->",
        "comment `@drydock stop` to stop",
        "@drydock stopwatch",
        "~~~\n```\n@drydock stop\n~~~",
        "````\n```\n@drydock stop\n````",
        "```\n``` not a closing fence\n@drydock stop\n```",
        "@drydock stop using tabs",
        "",
    ],
)
def test_quoted_hidden_or_passing_mentions_are_not_commands(body: str) -> None:
    assert not is_stop_command(body)


def test_only_write_and_admin_may_command() -> None:
    assert [may_command(p) for p in ("admin", "write", "read", "none")] == [
        True,
        True,
        False,
        False,
    ]


def comment(body: str, kind: str = "User") -> dict[str, Any]:
    return {
        "repository": {"full_name": "o/r"},
        "action": "created",
        "issue": {"number": 4, "pull_request": {}},
        "comment": {"body": body, "user": {"login": "amy", "type": kind}},
    }


def check(**changes: Any) -> dict[str, Any]:
    run = {
        "id": 9,
        "conclusion": "failure",
        "head_sha": "a" * 40,
        "app": {"slug": "github-actions"},
        "output": {"title": "tests", "summary": "1 failed"},
        "pull_requests": [{"number": 4}],
    }
    return {
        "repository": {"full_name": "o/r"},
        "action": "completed",
        "check_run": run | changes,
    }


def test_a_failed_check_starts_a_run() -> None:
    (action,) = actions("check_run", check(), "O/R")
    assert action == CiFailed(number=4, head_sha="a" * 40, check_run_id=9, log="tests\n1 failed")


def test_a_stop_comment_is_recognised() -> None:
    assert actions("issue_comment", comment("@drydock stop"), "o/r") == (
        StopRequested(number=4, user="amy"),
    )


@pytest.mark.parametrize(
    ("event", "payload"),
    [
        ("check_run", check(conclusion="success")),
        ("check_run", check(pull_requests=[])),  # a fork's commit
        ("check_run", check(app={"slug": "drydock"})),
        ("check_run", {"repository": {"full_name": "o/r"}}),
        ("check_run", check() | {"repository": {"full_name": "evil/r"}}),
        ("issue_comment", comment("@drydock stop", "Bot")),
        ("issue_comment", comment(f"{MARKER}\n@drydock stop")),
        ("pull_request", {"repository": {"full_name": "o/r"}, "action": "synchronize"}),
        ("push", {}),
    ],
)
def test_everything_else_is_ignored(event: str, payload: dict[str, Any]) -> None:
    (action,) = actions(event, payload, "o/r")
    assert isinstance(action, Ignored)


def test_the_comment_says_how_to_undo_and_cannot_ping_anyone() -> None:
    fix = Attempt(
        hint="minimal",
        ok=True,
        rationale="ask @admin about #1 <img src=x>",
        changed_lines=2,
        changed_files=1,
        changes=(FileChange(path="app.py", before="a", after="b"),),
    )

    text = pushed_comment("c" * 40, fix, ["tests/test_app.py::test_x"])

    assert text.startswith(MARKER) and f"git revert {'c' * 40}" in text
    assert "@admin" not in text and "<img" not in text
    assert not is_stop_command(text)  # its own instructions must not stop it


def test_a_failed_check_names_the_branch_head_not_the_merge_commit() -> None:
    pull = {"number": 4, "head": {"sha": "b" * 40}}

    (action,) = actions("check_run", check(pull_requests=[pull]), "o/r")

    assert isinstance(action, CiFailed) and action.head_sha == "b" * 40
