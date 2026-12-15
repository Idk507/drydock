"""Explorers: several run side by side, each searching a different way."""

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel

# Diversity is what makes the fan-out worth paying for (docs/AGENTS.md).
STRATEGIES = {
    "stack-trace": "Start from error messages and stack traces: search for their exact text, "
    "exception names and the functions named in them.",
    "symbols": "Start from the names in the report: find the classes and functions involved "
    "and who calls them.",
    "tests": "Start from the tests: find those covering this behaviour, then the code they use.",
    "entry-points": "Start where a user would: commands, handlers and public functions, then "
    "follow the calls inward.",
}


class Candidate(FrozenModel):
    path: str
    lines: str = Field(description='e.g. "10-42"')
    reason: str
    confidence: float = Field(ge=0, le=1)


class Candidates(FrozenModel):
    candidates: tuple[Candidate, ...] = Field(default=(), max_length=8)


def explorer_spec(strategy: str) -> AgentSpec:
    return AgentSpec(
        name=f"explorer-{strategy}",
        model_tier="fast",
        max_turns=12,
        max_usd=0.05,
        system_prompt=f"""You look for the code that causes a reported bug. You can only read.

Your strategy: {STRATEGIES[strategy]}

Deliverable: Candidates (at most 8 places, most likely first), submitted with submit_result.
Only list code you actually read. Stop as soon as you have good candidates.

{UNTRUSTED}""",
    )
