"""The agent loop: think, call tools, observe, until there is an answer or a limit is hit.

An `Agent` gets a fresh conversation per `run` and returns a typed `AgentResult`. The caller
never sees the transcript; it goes to the trace.

Finishing: with `output_type=Answer` the model's plain reply is the answer. With any other
output model the loop offers a `submit_result` tool whose schema is that model, and the run
ends when the model calls it with valid arguments.

Some models keep reading until the turns run out, and everything read is lost. So the last
reply offers only `submit_result`, and a model that calls something else anyway gets one call
beyond `max_turns` to submit.

Every way out is a result, not an exception: `final`, `max_turns`, `budget` or `error`.
Only cancellation propagates.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import NonNegativeFloat, PositiveInt, ValidationError

from drydock.config import ModelTier
from drydock.core.compact import compact, drop_provider_blocks
from drydock.core.messages import (
    AgentResult,
    FrozenModel,
    Message,
    StopReason,
    ToolCall,
    ToolResult,
    thaw_json,
)
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer
from drydock.llm.client import LLMClient, LLMError, LLMResponse, ToolDefinition
from drydock.llm.pricing import CostLedger

SUBMIT_TOOL = "submit_result"
MIN_EXTRA_TOKENS = 1000  # below this, a second try isn't worth a request
RETRY_OUTPUT_TOKENS = 16_000  # for the second try at a reply that was cut off
MAX_LLM_RETRIES = 2
TOKEN_WARNING_AT = 0.8  # of `max_total_tokens`
RETRY_DELAY_S = 2.0
CUT_OFF = (
    "Your last reply was cut off by the length limit before it was usable. Think briefly and "
    "act now: make one tool call, or finish with what you have."
)
REPEATED = "[same call, same result as before: repeating it will not show anything new]"


class Answer(FrozenModel):
    """The output of an agent whose plain reply is the deliverable."""

    text: str


class AgentSpec(FrozenModel):
    """Who the agent is and how much it may spend."""

    name: str
    system_prompt: str
    model_tier: ModelTier = "standard"
    max_turns: PositiveInt = 10  # model calls
    max_output_tokens: PositiveInt = 4096  # per model call
    max_usd: NonNegativeFloat = 0.5
    # A second budget, because models without a price cost "0.0".
    max_total_tokens: PositiveInt = 300_000
    # Above this, old tool results are cut from the conversation (core/compact.py).
    max_context_chars: PositiveInt = 240_000
    skills: tuple[str, ...] = ()  # guides it may load; the Spawner offers them


class Agent[T: FrozenModel]:
    def __init__(
        self,
        spec: AgentSpec,
        client: LLMClient,
        tools: ToolRegistry,
        output_type: type[T],
        *,
        tracer: Tracer | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if SUBMIT_TOOL in tools.names():
            raise ValueError(f"the tool name {SUBMIT_TOOL!r} is reserved for the agent loop")
        self.spec = spec
        self._client = client
        self._tools = tools
        self._output_type = output_type
        self._plain_answer = output_type is Answer
        self._tracer = tracer or Tracer()
        self._sleep = sleep

    async def run(self, task: str, *, ledger: CostLedger | None = None) -> AgentResult[T]:
        """A caller that may cancel the run passes its own `ledger`, to know what was spent."""
        run = _Run[T](self, task, ledger or CostLedger())
        self._tracer.event("agent_start", agent=self.spec.name, task=task)
        result = await run.loop()
        self._tracer.event(
            "agent_end",
            agent=self.spec.name,
            stop_reason=result.stop_reason,
            summary=result.summary,
            turns=result.turns,
            usage=result.usage,
            cost_usd=result.cost_usd,
            unpriced_models=sorted(run.ledger.unpriced_models),
        )
        return result


class _Run[T: FrozenModel]:
    """The state of one `Agent.run`: conversation, turn count and spend."""

    def __init__(self, agent: Agent[T], task: str, ledger: CostLedger) -> None:
        self.agent = agent
        self.spec = agent.spec
        self.messages = [
            Message(role="system", text=agent.spec.system_prompt),
            Message(role="user", text=task),
        ]
        self.ledger = ledger
        self.turns = 0
        self.output_limit = agent.spec.max_output_tokens
        self.enlarged = False  # a cut-off reply raises the limit only once
        self.hurried = False  # and after that is asked only once to be brief
        self.warned = False  # told once that the token budget is nearly used
        self.lost_call = False  # a call failed: it may be billed, with no usage to show
        self.wrapping_up = False  # a typed agent may now only submit
        self.seen: dict[tuple[str, str], str] = {}  # call -> the result it last gave

    def _definitions(self) -> list[ToolDefinition]:
        definitions = self.agent._tools.definitions()
        if not self.agent._plain_answer:
            schema = self.agent._output_type.model_json_schema()
            schema.pop("title", None)
            definitions.append(
                ToolDefinition(
                    name=SUBMIT_TOOL,
                    description="Finish the task by submitting your result. Call it once, alone.",
                    input_schema=schema,
                )
            )
        return definitions

    async def loop(self) -> AgentResult[T]:
        definitions = self._definitions()
        # One call more for a typed agent, in case it ignores being told to submit.
        limit = self.spec.max_turns + (not self.agent._plain_answer)
        while True:
            over = self._over_budget()
            if over:
                return self._stop("budget", over)
            if self.turns >= limit:
                return self._stop("max_turns", f"no answer after {self.turns} model calls")
            offered = definitions
            self._warn_of_budget()
            if self.turns >= self.spec.max_turns - 1:
                how = "Answer" if self.agent._plain_answer else f"Call {SUBMIT_TOOL}"
                last = f"This is your last reply. {how} now with what you have."
                if self.turns >= self.spec.max_turns:
                    last = f"Nothing else is available. {how} now, with what you have."
                if self.messages[-1].text != last:  # not again when a cut-off reply is retried
                    self.messages.append(Message(role="user", text=last))
                # Being told isn't always enough: take the other tools away too.
                if not self.agent._plain_answer:
                    if not self.wrapping_up:  # thinking is bound to the tool list too
                        drop_provider_blocks(self.messages)
                    self.wrapping_up = True
                    offered = [d for d in definitions if d.name == SUBMIT_TOOL]
            self._compact()
            try:
                response = await self._ask(offered)
            except LLMError as error:
                # Some servers refuse a reply limit that doesn't fit the model's context next to
                # the prompt. Meet halfway until it fits, or is no longer worth it.
                room = self.output_limit - self.spec.max_output_tokens
                if self.enlarged and error.status_code == 400 and room >= MIN_EXTRA_TOKENS:
                    self.output_limit -= room // 2
                    continue
                self.lost_call = True
                return self._stop("error", str(error))
            except Exception as error:  # e.g. a reply a client couldn't parse
                self.lost_call = True
                return self._stop("error", f"model call failed: {type(error).__name__}: {error}")
            self.turns += 1
            self.ledger.record_response(response)
            self.messages.append(response.message)
            self.agent._tracer.event(
                "llm_response",
                agent=self.spec.name,
                turn=self.turns,
                stop_reason=response.stop_reason,
                model=response.model,
                usage=response.usage,
                text=response.message.text,
                tool_calls=response.message.tool_calls,
            )

            if response.stop_reason == "refusal":
                return self._stop("error", f"the model refused: {response.message.text or ''}")
            if response.stop_reason == "max_tokens":
                # A cut-off reply can't be trusted, and its tool calls may be incomplete. A model
                # that thinks before it answers can need far more room, so drop it and ask once
                # more with the larger limit.
                if not self.enlarged and self.output_limit < RETRY_OUTPUT_TOKENS:
                    self.enlarged, self.output_limit = True, RETRY_OUTPUT_TOKENS
                    self.messages.pop()
                    continue
                # A model that reasons can use up any limit. Asking for less thought helps
                # where more room did not.
                if not self.hurried:
                    self.hurried = True
                    self.messages[-1] = Message(role="user", text=CUT_OFF)
                    continue
                return self._stop(
                    "error", f"the reply hit the {self.output_limit}-token output limit"
                )
            if response.message.tool_calls:
                finished = await self._run_tools(response.message.tool_calls)
                if finished is not None:
                    return self._final(finished)
                continue
            # A client puts placeholder text in an empty reply; that is not an answer.
            text = "" if response.empty else (response.message.text or "").strip()
            if self.agent._plain_answer and text:
                return self._final(self.agent._output_type.model_validate({"text": text}))
            nudge = (
                "Your reply was empty. Answer the task."
                if self.agent._plain_answer
                else f"Finish by calling the {SUBMIT_TOOL} tool."
            )
            self.messages.append(Message(role="user", text=nudge))

    def _warn_of_budget(self) -> None:
        """Said in time, a model submits what it has instead of being cut off with nothing."""
        used = self.ledger.usage.budget_tokens()
        if self.warned or used < self.spec.max_total_tokens * TOKEN_WARNING_AT:
            return
        self.warned = True
        how = "answer" if self.agent._plain_answer else f"call {SUBMIT_TOOL}"
        warning = (
            f"You have used about {used * 100 // self.spec.max_total_tokens}% of your token "
            f"budget. Finish what matters most and {how} soon, or your work is lost."
        )
        self.messages.append(Message(role="user", text=warning))

    def _compact(self) -> None:
        cut = compact(self.messages, limit=self.spec.max_context_chars)
        if not cut:
            return
        self.seen.clear()  # a repeated call is how the model gets a removed result back
        self.agent._tracer.event(
            "context_compacted", agent=self.spec.name, turn=self.turns, results_cut=cut
        )

    async def _ask(self, definitions: list[ToolDefinition]) -> LLMResponse:
        attempt = 0
        while True:
            try:
                # Passed only when wanted, so a client need not know the argument otherwise.
                force = {"require_tool": SUBMIT_TOOL} if self.wrapping_up else {}
                return await self.agent._client.complete(
                    self.messages,
                    tools=definitions,
                    model_tier=self.spec.model_tier,
                    max_tokens=self.output_limit,
                    **force,
                )
            except LLMError as error:
                attempt += 1
                if not error.retryable or attempt > MAX_LLM_RETRIES:
                    raise
                self.agent._tracer.event(
                    "llm_retry", agent=self.spec.name, attempt=attempt, error=str(error)
                )
                await self.agent._sleep(RETRY_DELAY_S * attempt)

    async def _run_tools(self, calls: tuple[ToolCall, ...]) -> T | None:
        """Run the calls (side by side) and append their results. Returns a submitted output."""
        submitted: list[T] = []

        async def run_one(call: ToolCall) -> ToolResult:
            if call.name == SUBMIT_TOOL and not self.agent._plain_answer:
                try:
                    output = self.agent._output_type.model_validate(thaw_json(call.arguments))
                except ValidationError as error:
                    return ToolResult(call_id=call.id, content=_problems(error), is_error=True)
                submitted.append(output)
                return ToolResult(call_id=call.id, content="received")
            if self.wrapping_up:
                # Not "unknown tool, available: ...": that invites another search.
                refusal = f"{call.name} is no longer available. Call {SUBMIT_TOOL} now."
                return ToolResult(call_id=call.id, content=refusal, is_error=True)
            result = await self.agent._tools.run(call)
            # A configured key can sit in a repo file in a shape no pattern knows.
            return result.model_copy(update={"content": self.agent._tracer.redact(result.content)})

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run_one(call)) for call in calls]
        for call, task in zip(calls, tasks, strict=True):
            result = self._note_repeat(call, task.result())
            self.messages.append(Message(role="tool", tool_result=result))
            self.agent._tracer.event(
                "tool_result",
                agent=self.spec.name,
                turn=self.turns,
                tool=call.name,
                is_error=result.is_error,
                content=result.content,
            )
        return submitted[0] if submitted else None

    def _note_repeat(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """Say so when a call gave exactly what it gave before: small models loop on one."""
        if call.name == SUBMIT_TOOL or self.wrapping_up:
            return result
        key = (call.name, json.dumps(thaw_json(call.arguments), sort_keys=True))
        repeated = self.seen.get(key) == result.content
        self.seen[key] = result.content
        if not repeated:
            return result
        return result.model_copy(update={"content": f"{result.content}\n{REPEATED}"})

    def _over_budget(self) -> str | None:
        if self.turns == 0:
            return None
        if self.ledger.total_usd >= self.spec.max_usd:
            return f"spent ${self.ledger.total_usd:.4f} of ${self.spec.max_usd:.2f}"
        tokens = self.ledger.usage.budget_tokens()
        if tokens >= self.spec.max_total_tokens:
            return f"used {tokens} of {self.spec.max_total_tokens} tokens"
        return None

    def _final(self, output: T) -> AgentResult[T]:
        summary: Any = getattr(output, "text", None) or f"{type(output).__name__} submitted"
        return self._result("final", str(summary)[:500], output)

    def _stop(self, reason: StopReason, summary: str) -> AgentResult[T]:
        return self._result(reason, summary, None)

    def _result(self, reason: StopReason, summary: str, output: T | None) -> AgentResult[T]:
        return AgentResult[self.agent._output_type](  # type: ignore[name-defined]
            agent=self.spec.name,
            stop_reason=reason,
            output=output,
            summary=summary,
            usage=self.ledger.usage,
            cost_usd=self.ledger.total_usd,
            unpriced=bool(self.ledger.unpriced_models) or self.lost_call,
            turns=self.turns,
        )


def _problems(error: ValidationError) -> str:
    listed = "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'result'}: {e['msg']}"
        for e in error.errors(include_url=False, include_input=False)
    )
    return f"invalid result: {listed}. Fix it and call {SUBMIT_TOOL} again."
