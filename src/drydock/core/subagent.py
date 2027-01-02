"""Spawning a subagent: a fresh context in, a typed `AgentResult` out.

The parent hands over a task string and gets back the result. It never sees the child's
messages; those are only in the trace. `Spawner` holds what every child in a run shares (the
model client, the tracer and the hooks), so callers name only what differs: spec, tools and
output type.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from time import monotonic

from drydock.core.agent import Agent, AgentSpec
from drydock.core.caps import Caps
from drydock.core.hooks import AgentStop, Hooks, default_hooks
from drydock.core.learned import NO_LEARNED, Learned, digest, notes, roles_of
from drydock.core.messages import AgentResult, FrozenModel
from drydock.core.skills import Skill, builtin_skills, catalog, select, skill_tool
from drydock.core.steering import steerable
from drydock.core.tools import Tool, ToolRegistry
from drydock.core.trace import Tracer
from drydock.llm.client import LLMClient
from drydock.llm.pricing import CostLedger, prices_of


@dataclass(frozen=True)
class Spawner:
    client: LLMClient
    tracer: Tracer = field(default_factory=Tracer)
    hooks: Hooks | None = field(default=None, kw_only=True)  # None: the built-in ones
    skills: tuple[Skill, ...] = field(default_factory=builtin_skills, kw_only=True)
    caps: Caps = field(default_factory=Caps, kw_only=True)  # the user's limits
    # More tools for an agent, chosen by its name (e.g. from the user's MCP servers).
    extra_tools: Callable[[str], Sequence[Tool]] = field(default=lambda name: (), kw_only=True)

    # The user's notes so far (core/steering.py), for the agents that may hear them.
    guidance: Callable[[], Sequence[str]] | None = field(default=None, kw_only=True)

    # The target repository's learned skills (core/learned.py), put into prompts.
    learned: Learned = field(default=NO_LEARNED, kw_only=True)
    # Plugins' guides for a kind of agent (`fixer`, `reviewer`), listed beside its own.
    offered: Mapping[str, tuple[Skill, ...]] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        if self.hooks is None:
            object.__setattr__(self, "hooks", default_hooks(self.tracer))

    async def spawn[T: FrozenModel](
        self,
        spec: AgentSpec,
        task: str,
        *,
        tools: ToolRegistry,
        output_type: type[T],
        ledger: CostLedger | None = None,
    ) -> AgentResult[T]:
        """Run one child to completion with a new conversation."""
        assert self.hooks is not None  # set in __post_init__
        spec = self.caps.apply(spec)
        ledger = ledger or CostLedger(prices_of(self.client))
        if extra := self.extra_tools(spec.name):
            tools = tools.with_tools(*extra)
        guides = {skill.name: skill for skill in select(spec.skills, self.skills)}
        for role in roles_of(spec.name):
            guides.update({skill.name: skill for skill in self.offered.get(role, ())})
        if guides:  # names and descriptions now, a body only if the child asks
            listed = tuple(guides.values())
            tools = tools.with_tools(skill_tool(listed, self.tracer, spec.name))
            prompt = f"{spec.system_prompt}\n\n{catalog(listed)}"
            spec = spec.model_copy(update={"system_prompt": prompt})
        if given := self.learned.for_agent(spec.name):  # already in the prompt, not on demand
            for skill in given:
                self.tracer.event(
                    "skill_injected", agent=spec.name, skill=skill.name, digest=digest(skill)
                )
            prompt = f"{spec.system_prompt}\n\n{notes(given)}"
            spec = spec.model_copy(update={"system_prompt": prompt})
        tools = tools.with_hooks(self.hooks)
        heard = self.guidance if steerable(spec.name) else None
        agent = Agent(spec, self.client, tools, output_type, tracer=self.tracer, guidance=heard)
        lost = True  # until a result says otherwise: a cancelled call may still be billed
        try:
            result = await agent.run(task, ledger=ledger)
            lost = result.unpriced  # also set when a call failed and its cost is unknown
            return result
        finally:  # what a failed or cancelled child spent is recorded too
            await self.hooks.agent_stop(
                AgentStop(
                    agent=spec.name,
                    usage=ledger.usage,
                    cost_usd=ledger.total_usd,
                    unpriced=lost or bool(ledger.unpriced_models),
                )
            )


MIN_SHARE_TOKENS = 50_000


@dataclass(frozen=True)
class MeteredSpawner(Spawner):
    """Adds up what the children cost, so a run that aborts can still say what it spent, and
    holds the whole run to a budget.

    No child starts once the money or time is gone, a child still running at the deadline is
    cancelled, and each is capped at the money left when it starts. Children running side by side
    can together overshoot, by no more than their own caps.
    Models with no known price cost "0.0", so for those the token limit does the work of the
    money one.
    """

    spent: list[tuple[float, bool]] = field(default_factory=list)
    max_usd: float | None = None
    max_seconds: float | None = None
    max_tokens: int | None = None
    used_tokens: list[int] = field(default_factory=list)
    cut_short: list[str] = field(default_factory=list)  # agents the run's limits stopped
    timed_out: list[str] = field(default_factory=list)  # those the time limit stopped
    reserved: list[int] = field(default_factory=list)  # the caps of children still running
    started: float = field(default_factory=monotonic)

    async def spawn[T: FrozenModel](
        self,
        spec: AgentSpec,
        task: str,
        *,
        tools: ToolRegistry,
        output_type: type[T],
        ledger: CostLedger | None = None,
    ) -> AgentResult[T]:
        spec = own = self.caps.apply(spec)
        time_up = f"the run's {self.max_seconds or 0:.0f}s are used up"
        seconds_left = None
        if self.max_seconds is not None:
            seconds_left = self.max_seconds - (monotonic() - self.started)
            if seconds_left <= 0:
                self.timed_out.append(spec.name)
                return self._refuse(spec, output_type, time_up)
        if self.max_usd is not None:
            left = self.max_usd - self.cost_usd
            if left <= 0:
                return self._refuse(spec, output_type, f"the run's ${self.max_usd:.2f} is spent")
            spec = spec.model_copy(update={"max_usd": min(spec.max_usd, left)})
        capped = None
        if self.max_tokens is not None:
            left_tokens = self.max_tokens - sum(self.used_tokens) - sum(self.reserved)
            if left_tokens <= 0:
                why = f"the run's {self.max_tokens} tokens are used up"
                return self._refuse(spec, output_type, why)
            # Half of what is left, so agents side by side don't take it all from the last one.
            share = max(left_tokens // 2, min(left_tokens, MIN_SHARE_TOKENS))
            capped = min(spec.max_total_tokens, share)
            spec = spec.model_copy(update={"max_total_tokens": capped})
        ledger = ledger or CostLedger(prices_of(self.client))
        if capped is not None:
            self.reserved.append(capped)  # before the first await, so siblings see it
        try:
            async with asyncio.timeout(seconds_left) as deadline:
                result = await super().spawn(
                    spec, task, tools=tools, output_type=output_type, ledger=ledger
                )
        except TimeoutError:
            if not deadline.expired():
                raise
            self.tracer.event("agent_cancelled", agent=spec.name, reason=time_up)
            self.timed_out.append(spec.name)
            result = self._refuse(spec, output_type, time_up).model_copy(
                update={
                    "usage": ledger.usage,
                    "cost_usd": ledger.total_usd,
                    "unpriced": True,  # the call in flight may be billed, with no usage back
                }
            )
        finally:
            if capped is not None:
                self.reserved.remove(capped)
            # From the ledger, so a child that raised is counted too.
            self.used_tokens.append(ledger.usage.budget_tokens())
        self.spent.append((result.cost_usd, result.unpriced))
        lowered = spec.max_usd < own.max_usd or spec.max_total_tokens < own.max_total_tokens
        if result.stop_reason == "budget" and lowered:
            self.cut_short.append(spec.name)
        return result

    def _refuse[T: FrozenModel](
        self, spec: AgentSpec, output_type: type[T], why: str
    ) -> AgentResult[T]:
        self.cut_short.append(spec.name)
        self.tracer.event("agent_refused", agent=spec.name, reason=why)
        return _refused(spec, output_type, why)

    def fresh(self) -> "MeteredSpawner":
        """The same limits with nothing spent yet, for the next run."""
        return MeteredSpawner(
            self.client,
            self.tracer,
            hooks=self.hooks,
            skills=self.skills,
            caps=self.caps,
            extra_tools=self.extra_tools,
            learned=self.learned,
            offered=self.offered,
            max_usd=self.max_usd,
            max_seconds=self.max_seconds,
            max_tokens=self.max_tokens,
        )

    @property
    def time_is_up(self) -> bool:
        return self.max_seconds is not None and monotonic() - self.started >= self.max_seconds

    @property
    def cost_usd(self) -> float:
        return sum(cost for cost, _ in self.spent)

    @property
    def unpriced(self) -> bool:
        return any(unknown for _, unknown in self.spent)


def _refused[T: FrozenModel](spec: AgentSpec, output_type: type[T], why: str) -> AgentResult[T]:
    return AgentResult[output_type](agent=spec.name, stop_reason="budget", summary=why)  # type: ignore[valid-type]
