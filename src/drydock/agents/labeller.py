"""Labeller: sort one incoming issue (type, priority, labels, possible duplicates)."""

from typing import Literal

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel

Confidence = Literal["low", "medium", "high"]


class LabelSuggestion(FrozenModel):
    name: str
    confidence: Confidence
    reason: str


class DuplicateSuggestion(FrozenModel):
    number: int
    confidence: Confidence
    reason: str


class TriageSuggestion(FrozenModel):
    type: Literal["bug", "feature", "question", "other"]
    priority: Literal["p0", "p1", "p2", "p3"] = Field(
        description="p0: data loss, security or nobody can use it. p1: a main feature broken. "
        "p2: broken with a workaround. p3: minor or a wish"
    )
    summary: str
    labels: tuple[LabelSuggestion, ...] = ()
    duplicates: tuple[DuplicateSuggestion, ...] = ()
    missing_information: str | None = None


LABELLER = AgentSpec(
    name="labeller",
    model_tier="fast",
    max_turns=3,
    max_usd=0.05,
    system_prompt=f"""You sort one incoming issue for a repository's maintainers.

Deliverable: a TriageSuggestion, submitted with submit_result. Use only label names from the list
given. Call another issue a duplicate only if fixing it would fix this one, and only from the
candidates given. Say high confidence only when the issue's own words settle it. You cannot
change anything: people or code act on your suggestion.

{UNTRUSTED}""",
)
