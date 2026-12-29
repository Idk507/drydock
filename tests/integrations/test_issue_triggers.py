"""`issues` and `issue_comment` deliveries that start a fix. No network."""

from pathlib import Path
from typing import Any

import pytest

from drydock.agents.steward import (
    MARKER,
    Ignored,
    IssueRequested,
    Job,
    StopRequested,
    Triggers,
    actions,
    is_fix_command,
)
from drydock.integrations.webhook_server import create_app
from drydock.pipelines.steward_pr import StewardState

from .test_webhook_server import SECRET, Server

ON = Triggers(label="drydock", assignee="drydock-bot")
ISSUE = {"number": 7, "title": "Crash", "body": "on start", "state": "open"}


def person(login: str, kind: str = "User") -> dict[str, str]:
    return {"login": login, "type": kind}


def issues(action: str, sender: str = "amy", **extra: Any) -> dict[str, Any]:
    return {
        "repository": {"full_name": "o/r"},
        "action": action,
        "issue": ISSUE,
        "sender": person(sender),
        **extra,
    }


def comment(body: str, user: str = "amy", kind: str = "User", **issue: Any) -> dict[str, Any]:
    return {
        "repository": {"full_name": "o/r"},
        "action": "created",
        "issue": {**ISSUE, **issue},
        "comment": {"body": body, "user": person(user, kind)},
        "sender": person(user, kind),
    }


def one(event: str, payload: dict[str, Any], triggers: Triggers | None = ON) -> object:
    (action,) = actions(event, payload, "o/r", triggers)
    return action


@pytest.mark.parametrize(
    ("event", "payload", "trigger"),
    [
        ("issues", issues("labeled", label={"name": "Drydock"}), "label"),
        ("issues", issues("assigned", assignee=person("drydock-bot")), "assignment"),
        ("issue_comment", comment("please\n@drydock fix"), "comment"),
    ],
)
def test_the_three_triggers(event: str, payload: dict[str, Any], trigger: str) -> None:
    assert one(event, payload) == IssueRequested(
        number=7, user="amy", title="Crash", body="on start", trigger=trigger
    )


@pytest.mark.parametrize(
    ("event", "payload"),
    [
        ("issues", issues("labeled", label={"name": "bug"})),
        ("issues", issues("assigned", assignee=person("amy"))),
        ("issues", issues("opened")),
        ("issues", {**issues("labeled", label={"name": "drydock"}), "sender": person("x", "Bot")}),
        (
            "issues",
            {**issues("labeled", label={"name": "drydock"}), "issue": {**ISSUE, "state": "closed"}},
        ),
        ("issue_comment", comment("@drydock fix", kind="Bot")),
        ("issue_comment", comment(f"{MARKER}\n@drydock fix")),
        ("issue_comment", comment("> @drydock fix")),
        ("issue_comment", comment("```\n@drydock fix\n```")),
        ("issue_comment", comment("<!--\n@drydock fix\n-->")),
        ("issue_comment", comment("@drydock fix", pull_request={})),
        ("issue_comment", comment("@drydock fix", state="closed")),
    ],
)
def test_what_starts_nothing(event: str, payload: dict[str, Any]) -> None:
    assert isinstance(one(event, payload), Ignored)


def test_triggers_are_opt_in() -> None:
    for event, payload in (
        ("issues", issues("labeled", label={"name": "drydock"})),
        ("issue_comment", comment("@drydock fix")),
        ("issue_comment", comment("@drydock stop")),
    ):
        assert isinstance(one(event, payload, None), Ignored)


def test_without_a_bot_login_assignment_does_nothing() -> None:
    payload = issues("assigned", assignee=person(""))
    assert isinstance(one("issues", payload, Triggers()), Ignored)


def test_stop_on_an_issue() -> None:
    assert one("issue_comment", comment("@drydock stop")) == StopRequested(number=7, user="amy")


def test_fix_command_is_a_whole_line() -> None:
    assert is_fix_command("@Drydock fix.")
    assert not is_fix_command("do not @drydock fix this")


class IssueServer(Server):
    def __init__(self, tmp_path: Path) -> None:
        self.jobs: list[Job] = []
        self.state = StewardState(tmp_path / "state.json")
        self.app = create_app(
            secret=SECRET,
            repo="o/r",
            state=self.state,
            permission=self.permission,
            run_job=self.job,
            triggers=ON,
        )


async def test_only_writers_start_a_fix(tmp_path: Path) -> None:
    server = IssueServer(tmp_path)

    refused = await server.send("issue_comment", comment("@drydock fix", "mallory"))
    queued = await server.send("issue_comment", comment("@drydock fix"), delivery="d2")
    again = await server.send("issue_comment", comment("@drydock fix"), delivery="d2")

    assert refused.json() == {"result": ["ignored: no write access"]}
    assert queued.status_code == 202 and again.json() == {"result": ["duplicate"]}
    assert [job.number for job in server.jobs] == [7]
