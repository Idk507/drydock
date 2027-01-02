"""The eval gate: the current learned skills (A) against the proposed ones (B) on the same cases.

It blocks a proposal or lets a person go on to read it. It never applies one. Passing shows no
harm on these cases, not that the skill helps.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from drydock.core.learned import Learned, digest, roles_of
from drydock.core.messages import FrozenModel
from drydock.improve.proposal import (
    Proposal,
    affected_roles,
    static_problems,
    with_proposal,
)

RERUNS = 3  # of a broken run with A, or a worse one with B, before it counts
COST_LIMIT = 1.2  # B's tokens against A's


class CaseOutcome(FrozenModel):
    """One run of one case."""

    passed: bool
    tokens: int | None  # None: not known
    injected: tuple[tuple[str, str, str], ...] = ()  # (agent, skill, digest)
    cut: bool = False  # a limit stopped an agent
    errored: bool = False  # it broke (model, sandbox, time): it says nothing about the skills
    important: bool = False  # a review case's planted defect was reported as important
    reason: str = ""


# (case, learned skills, most tokens it may use)
CaseRunner = Callable[[str, Learned, int], Awaitable[CaseOutcome]]


class Run(FrozenModel):
    arm: Literal["current", "proposed"]
    case: str
    passed: bool
    errored: bool = False
    tokens: int | None
    given: int  # agents that had the proposed text in their prompt
    reason: str = ""


class GateResult(FrozenModel):
    proposal: str
    verdict: Literal["passed", "blocked"]
    reasons: tuple[str, ...] = ()
    cases: tuple[str, ...] = ()
    # Those that could show harm: both ran, and the current skills did something to lose.
    compared: tuple[str, ...] = ()
    runs: tuple[Run, ...] = ()
    tokens_current: int = 0  # first run of each case, for the cost comparison
    tokens_proposed: int = 0
    tokens_total: int = 0
    max_tokens: int


class _Stop(Exception):
    pass


class _Gate:
    def __init__(self, proposal: Proposal, run_case: CaseRunner, max_tokens: int) -> None:
        self.run_case = run_case
        self.max_tokens = max_tokens
        self.mark = (proposal.name, digest(proposal.skill))
        self.runs: list[Run] = []
        self.spent = 0
        self.reached: set[str] = set()  # kinds of agent that were given the proposed text

    async def run(
        self, arm: Literal["current", "proposed"], case: str, learned: Learned
    ) -> CaseOutcome:
        left = self.max_tokens - self.spent
        if left <= 0:
            raise _Stop(f"the token budget ({self.max_tokens}) was used up before the gate ended")
        outcome = await self.run_case(case, learned, left)
        given = [agent for agent, *mark in outcome.injected if tuple(mark) == self.mark]
        if arm == "proposed":
            self.reached.update(role for agent in given for role in roles_of(agent))
        self.runs.append(
            Run(
                arm=arm,
                case=case,
                passed=outcome.passed,
                errored=outcome.errored,
                tokens=outcome.tokens,
                given=len(given),
                reason=outcome.reason,
            )
        )
        if outcome.tokens is None:
            raise _Stop(f"the tokens {case} used are unknown, so the budget can't be held to")
        self.spent += outcome.tokens
        return outcome


def _worse(a: CaseOutcome, b: CaseOutcome) -> bool:
    return (a.passed and not b.passed) or (a.important and not b.important)


def _regression(case: str, a: CaseOutcome, b: CaseOutcome) -> str:
    times = f"{RERUNS + 1} times with the proposed one"
    if b.errored:
        return f"{case} errored with the proposed skill, after {RERUNS} reruns ({b.reason})"
    if a.passed and not b.passed:
        return f"regression on {case}: it passes with the current skills and failed {times}"
    return (
        f"regression on {case}: the defect is important with the current skills and was not {times}"
    )


async def run_gate(
    proposal: Proposal,
    current: Learned,
    cases: Sequence[str],
    run_case: CaseRunner,
    *,
    max_tokens: int,
) -> GateResult:
    def verdict(reasons: Sequence[str], **fields: object) -> GateResult:
        return GateResult.model_validate(
            {
                "proposal": proposal.id,
                "verdict": "blocked" if reasons else "passed",
                "reasons": tuple(reasons),
                "cases": tuple(cases),
                "max_tokens": max_tokens,
                **fields,
            }
        )

    if problems := static_problems(proposal, current):
        return verdict(problems)
    proposed = with_proposal(current, proposal)
    gate = _Gate(proposal, run_case, max_tokens)
    reasons: list[str] = []
    first: list[tuple[CaseOutcome, CaseOutcome]] = []  # the runs the costs are compared on
    compared: list[str] = []
    try:
        for case in cases:
            a = await gate.run("current", case, current)
            for _ in range(RERUNS):
                if not a.errored:
                    break
                a = await gate.run("current", case, current)
            if a.errored:
                raise _Stop(
                    f"the run of {case} with the current skills errored {RERUNS + 1} times: "
                    f"there is no baseline ({a.reason})"
                )
            if a.cut and not a.passed:
                raise _Stop(
                    f"the run of {case} with the current skills was cut short by a limit: there "
                    "is no baseline (a larger --max-tokens may help)"
                )
            b = await gate.run("proposed", case, proposed)
            for _ in range(RERUNS):
                if not _worse(a, b):
                    break
                again = await gate.run("proposed", case, proposed)
                if b.errored or not _worse(a, again):
                    b = again  # a broken run's tokens are not what the skill costs
                if not _worse(a, again):
                    break
            first.append((a, b))
            if _worse(a, b):
                raise _Stop(_regression(case, a, b))
            if a.passed or a.important:
                compared.append(case)
    except _Stop as stop:
        reasons.append(str(stop))
    current_tokens = sum(a.tokens or 0 for a, _ in first)
    proposed_tokens = sum(b.tokens or 0 for _, b in first)
    if not reasons:  # these need the whole comparison
        if not compared:
            reasons.append("no case passed with the current skills: there is nothing to compare")
        affected = affected_roles(current, proposal)
        if missing := [role for role in affected if role not in gate.reached]:
            reasons.append(f"the skill was never given to a {' or '.join(missing)} in these runs")
        if current_tokens <= 0 or proposed_tokens > COST_LIMIT * current_tokens:
            reasons.append(
                f"tokens: {proposed_tokens} with the proposed skill against {current_tokens}, "
                f"more than {COST_LIMIT - 1:.0%} over"
            )
    return verdict(
        reasons,
        compared=tuple(compared),
        runs=tuple(gate.runs),
        tokens_current=current_tokens,
        tokens_proposed=proposed_tokens,
        tokens_total=gate.spent,
    )
