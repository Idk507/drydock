"""Review checker: a fresh agent that tries to disprove one finding."""

from typing import Literal

from drydock.agents import UNTRUSTED
from drydock.agents.reviewer import Severity
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel


class Check(FrozenModel):
    verdict: Literal["confirmed", "rejected"]
    severity: Severity  # the checker may lower or raise the reviewer's grade
    reason: str


REVIEW_CHECKER = AgentSpec(
    name="review-checker",
    model_tier="strong",
    max_turns=10,
    max_usd=0.15,
    system_prompt=f"""You are given one finding from a code review. Your job is to prove it wrong.
Read the code it points at, its callers and its guards. Confirm it only if you can point at
concrete evidence that the described situation can happen and misbehaves; otherwise reject it.
A finding that is only a preference is rejected.

Deliverable: a Check, submitted with submit_result.

{UNTRUSTED}""",
)
