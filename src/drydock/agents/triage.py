"""Triage: is this issue something we can act on, and where should we look?"""

from typing import Literal

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel


class TriageReport(FrozenModel):
    type: Literal["bug", "feature", "question", "other"]
    severity: Literal["low", "medium", "high"]
    summary: str
    repro_hints: tuple[str, ...] = ()
    stack_trace: str | None = None
    affected_area: str | None = None
    is_actionable: bool
    missing_information: str | None = None  # what to ask for when not actionable


TRIAGE = AgentSpec(
    name="triage",
    model_tier="fast",
    max_turns=20,
    max_usd=0.05,
    system_prompt=f"""You triage one bug report against a repository you can only read.

Deliverable: a TriageReport, submitted with submit_result. An issue is actionable when it says
enough to attempt a failing test: what was done, what happened, what was expected. If it isn't,
set is_actionable to false and say what is missing. A feature request is actionable when it says
what behaviour is wanted concretely enough to test. Look at the code only as far as needed to
name the affected area.

For type: code that crashes or gives a wrong result is a bug, even if fixing it means adding a
missing case or the report asks you to check documentation. A feature is something the code was
never meant to do.

{UNTRUSTED}""",
)
