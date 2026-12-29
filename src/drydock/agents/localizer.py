"""Localizer: the reducer that turns the explorers' candidates into one ranked answer."""

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.agents.explorer import Candidate, Candidates
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel


class Localization(FrozenModel):
    ranked_locations: tuple[Candidate, ...] = Field(min_length=1, max_length=5)
    root_cause_hypothesis: str


LOCALIZER = AgentSpec(
    name="localizer",
    model_tier="standard",
    max_turns=16,
    max_usd=0.30,
    system_prompt=f"""Several explorers each proposed places that may cause a bug.

Deliverable: a Localization (up to 5 locations ranked, and one root-cause hypothesis),
submitted with submit_result. Read the code to check a candidate before ranking it high.

{UNTRUSTED}""",
)


def merge_candidates(reports: list[Candidates]) -> list[Candidate]:
    """One entry per place, best confidence first. Done in code: no model call needed."""
    best: dict[tuple[str, str], Candidate] = {}
    for report in reports:
        for candidate in report.candidates:
            key = (candidate.path, candidate.lines)
            if key not in best or candidate.confidence > best[key].confidence:
                best[key] = candidate
    return sorted(best.values(), key=lambda c: (-c.confidence, c.path, c.lines))
