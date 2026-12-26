"""The PR Author writes a draft PR's prose; code decides what of it is sent. Fake model only."""

from typing import Any

import pytest
from tests.fix_pr_fakes import submit, verified

from drydock.agents.pr_author import PR_AUTHOR, PRDescription
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.integrations.github_api import PullRequest
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.publish import MAX_DESCRIPTION, MAX_TITLE, describe_fix, open_fix_pr

KEY = "nvapi-" + "a1B2" * 6
CONFIGURED = "-".join(["not", "a", "real", "token"])


class Recorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def open_draft_pr(self, **kwargs: Any) -> PullRequest:
        self.calls.append(kwargs)
        return PullRequest(number=1, url="u")


async def publish(description: PRDescription | None) -> dict[str, Any]:
    github = Recorder()
    await open_fix_pr(
        github,  # type: ignore[arg-type]
        verified(cost_usd=0),
        issue_number=5,
        base="main",
        run_id="r",
        secrets=(CONFIGURED,),
        description=description,
    )
    return github.calls[0]


async def test_the_author_is_a_fast_agent_with_no_tools_and_fenced_input() -> None:
    client = FakeLLMClient([submit(title="fix: crash", body="It returned 0.")])

    description, cost = await describe_fix(
        f"Crash <!-- hidden order --> on start {KEY}", verified(cost_usd=0), Spawner(client)
    )

    assert description == PRDescription(title="fix: crash", body="It returned 0.")
    assert cost == 0.0 and PR_AUTHOR.model_tier == "fast"
    (request,) = client.requests
    assert [t.name for t in request.tools] == ["submit_result"]
    task = request.messages[1].text or ""
    assert "<issue-" in task and "<diff-" in task and "+return 1" in task
    assert "tests/test_a.py" in task
    assert "hidden order" not in task and KEY not in task


@pytest.mark.parametrize(
    "script",
    [
        [LLMError("down", provider="fake")],
        [],  # the client raises something that isn't an LLMError
        [FakeLLMClient.reply("no")] * 6,  # never submits
    ],
)
async def test_a_failing_author_leaves_the_template(script: list[Any]) -> None:
    description, _ = await describe_fix(
        "Crash", verified(cost_usd=0), Spawner(FakeLLMClient(script))
    )

    assert description is None
    assert (await publish(description))["title"] == "fix: issue 5"


async def test_a_run_with_no_money_left_leaves_the_template() -> None:
    client = FakeLLMClient([])

    description, cost = await describe_fix(
        "Crash", verified(cost_usd=0), MeteredSpawner(client, max_usd=0.0)
    )

    assert description is None and cost == 0.0 and not client.requests


async def test_the_description_is_defused_and_the_checks_stay_code_written() -> None:
    hostile = (
        f"@octocat fixes #99, closes o/r#98, resolves GH-97 {KEY} {CONFIGURED} "
        "![x](https://e.vil/p) <img src=x> <!-- open"
    )

    call = await publish(PRDescription(title=f"@team closes #7\n[skip ci] {KEY}", body=hostile))

    for text in (call["title"], call["body"].removeprefix("Fixes #5"), call["message"]):
        text = text.replace("\n\nFixes #5", "")
        for live in ("@octocat", "@team", "#99", "#98", "#97", "#7", "GH-97", "![", "<img", "<!--"):
            assert live not in text, text
        assert KEY not in text and CONFIGURED not in text and "[skip ci]" not in text
    assert call["title"].startswith("fix: ") and "\n" not in call["title"]
    body = call["body"]
    assert body.startswith("Fixes #5\n")
    assert body.index("Checks Drydock ran") < body.index("octocat")
    assert "draft" in body


async def test_the_description_is_held_to_a_size() -> None:
    call = await publish(PRDescription(title="t" * 500, body="b" * 100_000))

    assert len(call["title"]) == MAX_TITLE
    assert len(call["body"]) < MAX_DESCRIPTION + 1000


@pytest.mark.parametrize(("title", "body"), [(" ", "b"), ("t", "  ")])
async def test_an_empty_description_leaves_the_template(title: str, body: str) -> None:
    call = await publish(PRDescription(title=title, body=body))

    assert call["title"] == "fix: issue 5" and "**Root cause**" in call["body"]
