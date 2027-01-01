"""Limits a user may change, with the built-in values as defaults.

They are read by `config.Settings` from Drydock's side only and carried by the `Spawner`, which
every agent goes through. Nothing here can loosen the sandbox: there is no field for that.
"""

from typing import TYPE_CHECKING

from pydantic import Field, NonNegativeFloat, PositiveInt

from drydock.core.messages import FrozenModel

if TYPE_CHECKING:  # `core.agent` imports `config`, which imports this module
    from drydock.core.agent import AgentSpec

# Agents that can be capped. A family name (before the "-") covers all of its members.
AGENT_NAMES = frozenset(
    {
        "approvals",
        "ask",
        "docs_researcher",
        "explorer",
        "fixer",
        "labeller",
        "localizer",
        "pr-author",
        "repro-judge",
        "reproducer",
        "review-checker",
        "reviewer",
        "solver",
        "steward",
        "triage",
    }
)
_FAMILIES = ("explorer", "fixer", "reviewer")


class AgentCaps(FrozenModel):
    """What to change for one agent. Unset fields keep the built-in value."""

    max_turns: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    max_output_ceiling: PositiveInt | None = None
    max_total_tokens: PositiveInt | None = None
    max_context_tokens: PositiveInt | None = None
    max_usd: NonNegativeFloat | None = None


class Caps(FrozenModel):
    patch_max_files: PositiveInt = 5
    patch_max_lines: PositiveInt = 200
    review_max_checks: PositiveInt = 20
    review_max_nits: int = Field(default=5, ge=0)
    agents: dict[str, AgentCaps] = Field(default_factory=dict)

    def apply(self, spec: "AgentSpec") -> "AgentSpec":
        """The spec with the user's numbers. An exact name wins over its family."""
        update: dict[str, object] = {}
        family = next((f for f in _FAMILIES if spec.name.startswith(f"{f}-")), None)
        for name in (family, spec.name):
            if name and (chosen := self.agents.get(name)):
                update |= chosen.model_dump(exclude_none=True)
        return spec.model_copy(update=update) if update else spec


def check_agent_names(agents: dict[str, AgentCaps]) -> None:
    for name in agents:
        if name not in AGENT_NAMES and not name.startswith(tuple(f"{f}-" for f in _FAMILIES)):
            raise ValueError(f"no agent {name!r} to limit; choose from {sorted(AGENT_NAMES)}")
