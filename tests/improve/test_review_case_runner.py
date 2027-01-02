"""The gate's case runner. A fake model and a sandbox that runs nothing."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.config import Settings
from drydock.core.agent import SUBMIT_TOOL
from drydock.core.learned import Learned, digest
from drydock.core.skills import Skill
from drydock.core.trace import Tracer
from drydock.eval.review_cases import REVIEW_CASES
from drydock.improve.cases import case_runner, cases_for
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.base import ExecResult
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox


class Idle(LocalUnsafeSandbox):
    """Nothing is run: the linter's hints come back empty."""

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        return ExecResult(exit_code=0, stdout="[]", stderr="")

    async def close(self) -> None:
        pass


def test_the_cases_follow_the_kinds_of_agent() -> None:
    assert all(name.startswith("review:") for name in cases_for(("reviewer",)))
    assert all(name.startswith("fix:") for name in cases_for(("reproducer",)))
    both = cases_for(("fixer", "reviewer"))
    assert {name.split(":")[0] for name in both} == {"fix", "review"}
    with pytest.raises(ValueError, match="one kind of agent"):
        cases_for(("fixer", "reviewer"), (both[0],))


async def test_a_reviewer_skill_reaches_the_reviewers_of_a_review_case(tmp_path: Path) -> None:
    sound = next(case for case in REVIEW_CASES if case.defect_line is None)
    skill = Skill(name="our-review", description="d", body="Check the units.")
    client = FakeLLMClient([FakeLLMClient.tool_call(SUBMIT_TOOL, findings=[]) for _ in range(8)])

    async def create(source: Path) -> Idle:
        return Idle(source)

    run = case_runner(
        client,
        Tracer(tmp_path / "trace.jsonl"),
        Settings(_env_file=None, runs_dir=tmp_path / "runs"),
        create,
        tmp_path / "work",
    )

    outcome = await run(f"review:{sound.name}", Learned(reviewer=(skill,)), 500_000)

    assert outcome.passed, outcome.reason
    assert outcome.tokens and not outcome.cut
    assert {(name, mark) for _, name, mark in outcome.injected} == {("our-review", digest(skill))}
    assert all(agent.startswith("reviewer-") for agent, _, _ in outcome.injected)
