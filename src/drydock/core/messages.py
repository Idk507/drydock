"""Messages that cross agent, tool and LLM-client boundaries.

These are provider-neutral: `llm/` translates them to and from Anthropic's and OpenAI's formats,
and nothing outside `llm/` sees a vendor type. Every model is frozen (history can't be edited after
the fact), rejects unknown fields (a misspelt field fails loudly), and round-trips through JSON
(traces and resume depend on that).
"""

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    NonNegativeFloat,
    NonNegativeInt,
    model_validator,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(_Frozen):
    """The model asking for a tool to be run."""

    id: str  # the provider's call id; the matching ToolResult echoes it
    name: str  # e.g. "fs.read"
    # The one free-form field: each tool validates it against its own schema (Session 1.3).
    arguments: dict[str, JsonValue] = {}


class ToolResult(_Frozen):
    """What a tool returned. Tool failures come back here with `is_error`, they are not raised."""

    call_id: str
    content: str
    is_error: bool = False


Role = Literal["system", "user", "assistant", "tool"]


class Message(_Frozen):
    """One turn of a conversation.

    The shape follows OpenAI's (a `tool` role per result); the Anthropic client regroups tool
    results into a user message when it sends.
    """

    role: Role
    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_result: ToolResult | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only an assistant message can carry tool_calls")
        if self.role == "tool":
            if self.tool_result is None:
                raise ValueError("a tool message needs a tool_result")
            if self.text is not None:
                raise ValueError("a tool message carries its text in tool_result.content")
        elif self.tool_result is not None:
            raise ValueError("only a tool message can carry a tool_result")
        if self.role in ("system", "user") and not self.text:
            raise ValueError(f"a {self.role} message needs text")
        if self.role == "assistant" and not self.text and not self.tool_calls:
            raise ValueError("an assistant message needs text or tool_calls")
        return self


class Usage(_Frozen):
    """Token counts from one or more model calls. Cost is worked out in llm/pricing.py."""

    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cache_read_tokens: NonNegativeInt = 0
    cache_write_tokens: NonNegativeInt = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


# Matches the agent loop's stop conditions (Session 1.4).
StopReason = Literal["final", "max_turns", "budget", "error"]


class AgentResult[T: BaseModel](_Frozen):
    """The typed summary a subagent hands its parent. The parent never sees the transcript."""

    agent: str
    stop_reason: StopReason
    # The agent's output schema, e.g. AgentResult[TriageReport]. Set only when it finished.
    output: T | None = None
    summary: str  # a short note for the parent, also shown in reports
    usage: Usage = Usage()
    cost_usd: NonNegativeFloat = 0.0
    turns: NonNegativeInt = 0

    @model_validator(mode="after")
    def _output_only_when_final(self) -> Self:
        if self.stop_reason == "final" and self.output is None:
            raise ValueError("a final result needs output")
        if self.stop_reason != "final" and self.output is not None:
            raise ValueError(f"a result that stopped on {self.stop_reason!r} can't carry output")
        return self
