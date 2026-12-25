"""The review between a verified fix and its draft PR. Fake model, in-memory repository."""

from pathlib import Path

import pytest
from tests.fix_pr_fakes import BLOCKING, CLEAN, Repo, verified

from drydock.core.blackboard import Blackboard, Stage
from drydock.core.subagent import Spawner
from drydock.core.trace import Tracer, read_trace
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.review_fix import review_fix


def verified_board(tmp_path: Path) -> Blackboard:
    board = Blackboard.open(tmp_path, "r1")
    stages: tuple[Stage, ...] = (
        "TRIAGED",
        "EXPLORED",
        "LOCALIZED",
        "REPRODUCED",
        "FIXING",
        "VERIFIED",
    )
    for stage in stages:
        board.advance(stage)
    return board


@pytest.mark.parametrize(
    ("script", "stage", "passed"),
    [
        (CLEAN, "REVIEWED", True),
        (BLOCKING, "NO_VALID_FIX", False),
        ([LLMError("down", provider="fake")] * 4, "VERIFIED", False),  # no verdict
    ],
)
async def test_the_review_moves_the_run(
    tmp_path: Path, script: list, stage: str, passed: bool
) -> None:
    board = verified_board(tmp_path)
    tracer = Tracer.for_run(tmp_path, "r1")
    client = FakeLLMClient(script)

    outcome = await review_fix(verified(), Repo(), Spawner(client, tracer), board)

    assert (board.stage, outcome.passed) == (stage, passed)
    assert client.remaining == 0
    events = read_trace(tmp_path / "r1" / "trace.jsonl")
    assert [e["stage"] for e in events if e["kind"] == "stage"][-1:] == (
        [] if stage == "VERIFIED" else [stage]
    )


async def test_the_reviewers_see_everything_that_would_be_published(tmp_path: Path) -> None:
    client = FakeLLMClient(CLEAN)
    sandbox = Repo()

    await review_fix(verified(), sandbox, Spawner(client), verified_board(tmp_path))

    task = "\n".join(m.text or "" for m in client.requests[0].messages)
    assert "+return 1" in task and "+def test_a(): ..." in task
    assert sandbox.files["a.py"] == "return 1\n"
