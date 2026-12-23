"""Review checker: a fresh agent that tries to disprove one finding."""

from typing import Literal

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.agents.reviewer import Severity
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel

Basis = Literal["defect", "missing_test", "speculative", "intended_change"]


class Check(FrozenModel):
    verdict: Literal["confirmed", "rejected"]
    basis: Basis = Field(
        description="What the finding rests on. defect: you can name an input that makes the "
        "code do wrong, or a protection this change removed. missing_test: only that "
        "something is not tested. speculative: it depends on something you could not confirm, "
        "such as how an outside program behaves or a kind of input no caller passes, or it "
        "asks for a protection the code never had, with no sign the input is untrusted. "
        "intended_change: the code now behaves differently, as the change meant it to, and you "
        "found no crash, wrong result, removed protection or caller here that needs the old way"
    )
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
A finding that is only a preference is rejected, and so is one that only might go wrong.
Code that only lacks a test is not broken: that is never more than a nit.
A change is meant to change behaviour, so behaving differently from before is not a defect.

Deliverable: a Check, submitted with submit_result.

{UNTRUSTED}""",
)
