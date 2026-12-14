"""Spawning a subagent: a fresh context in, a typed `AgentResult` out.

The parent hands over a task string and gets back the result. It never sees the child's
messages; those are only in the trace. `Spawner` holds what every child in a run shares (the
model client and the tracer), so callers name only what differs: spec, tools and output type.
"""

from dataclasses import dataclass, field

from drydock.core.agent import Agent, AgentSpec
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer
from drydock.llm.client import LLMClient


@dataclass(frozen=True)
class Spawner:
    client: LLMClient
    tracer: Tracer = field(default_factory=Tracer)

    async def spawn[T: FrozenModel](
        self, spec: AgentSpec, task: str, *, tools: ToolRegistry, output_type: type[T]
    ) -> AgentResult[T]:
        """Run one child to completion with a new conversation."""
        agent = Agent(spec, self.client, tools, output_type, tracer=self.tracer)
        return await agent.run(task)


@dataclass(frozen=True)
class MeteredSpawner(Spawner):
    """Adds up what the children cost, so a run that aborts can still say what it spent."""

    spent: list[tuple[float, bool]] = field(default_factory=list)

    async def spawn[T: FrozenModel](
        self, spec: AgentSpec, task: str, *, tools: ToolRegistry, output_type: type[T]
    ) -> AgentResult[T]:
        result = await super().spawn(spec, task, tools=tools, output_type=output_type)
        self.spent.append((result.cost_usd, result.unpriced))
        return result

    @property
    def cost_usd(self) -> float:
        return sum(cost for cost, _ in self.spent)

    @property
    def unpriced(self) -> bool:
        return any(unknown for _, unknown in self.spent)
