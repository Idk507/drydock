"""Messages that cross agent, tool and LLM-client boundaries.

These are provider-neutral: `llm/` translates them to and from Anthropic's and OpenAI's formats,
and nothing outside `llm/` sees a vendor type. Every model is frozen all the way down (history
can't be edited after it was logged, so a replay matches the trace), rejects unknown fields (a
misspelt field fails loudly), and round-trips through JSON (traces and resume depend on that).
"""

import copy
from collections.abc import Iterator, Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeFloat,
    NonNegativeInt,
    field_serializer,
    field_validator,
    model_validator,
)


class FrozenModel(BaseModel):
    """Base for records that cross a boundary. Agent output schemas should inherit from it."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class FrozenDict(Mapping[str, Any]):
    """A read-only dict. Unlike `MappingProxyType` it can be deep-copied and pickled, which
    `model_copy(deep=True)` and replay tooling need."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenDict({self._data!r})"

    def __deepcopy__(self, memo: dict[int, Any]) -> "FrozenDict":
        return FrozenDict(copy.deepcopy(self._data, memo))

    def __reduce__(self) -> tuple[Any, ...]:
        return (FrozenDict, (self._data,))


def freeze_json(value: Any) -> Any:
    """Read-only copy of JSON data: dicts become FrozenDicts, lists become tuples."""
    if isinstance(value, Mapping):
        return FrozenDict({key: freeze_json(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(freeze_json(item) for item in value)
    return value


def thaw_json(value: Any) -> Any:
    """Plain dicts and lists again, for JSON output."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


class ToolCall(FrozenModel):
    """The model asking for a tool to be run."""

    id: str  # the provider's call id; the matching ToolResult echoes it
    name: str  # e.g. "fs.read"
    # The one free-form field: each tool validates it against its own schema (Session 1.3).
    # Stored read-only, nested values included. validate_default: a default isn't validated
    # otherwise, so an empty one would stay a plain, writable dict.
    arguments: Mapping[str, JsonValue] = Field(default_factory=dict, validate_default=True)
    # Opaque; written and read only inside llm/. Gemini rejects a call sent back without it.
    signature: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("arguments", mode="after")
    @classmethod
    def _freeze_arguments(cls, value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        frozen: Mapping[str, JsonValue] = freeze_json(value)
        return frozen

    @field_serializer("arguments")
    def _thaw_arguments(self, value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        thawed: dict[str, JsonValue] = thaw_json(value)
        return thawed


class ToolResult(FrozenModel):
    """What a tool returned. Tool failures come back here with `is_error`, they are not raised."""

    call_id: str
    content: str
    is_error: bool = False


class ProviderBlocks(FrozenModel):
    """Vendor content a client must send back unchanged on later requests.

    Example: Claude's thinking blocks, which the API wants replayed within a tool loop. Only the
    client that wrote them reads them; other clients skip them and agents never look inside.
    """

    protocol: str  # the client that produced them, e.g. "anthropic"
    model: str  # such blocks are tied to the model that wrote them
    blocks: tuple[Mapping[str, JsonValue], ...]

    @field_validator("blocks", mode="after")
    @classmethod
    def _freeze_blocks(
        cls, value: tuple[Mapping[str, JsonValue], ...]
    ) -> tuple[Mapping[str, JsonValue], ...]:
        frozen: tuple[Mapping[str, JsonValue], ...] = freeze_json(value)
        return frozen

    @field_serializer("blocks")
    def _thaw_blocks(self, value: tuple[Mapping[str, JsonValue], ...]) -> list[JsonValue]:
        thawed: list[JsonValue] = thaw_json(value)
        return thawed


Role = Literal["system", "user", "assistant", "tool"]


class Message(FrozenModel):
    """One turn of a conversation.

    The shape follows OpenAI's (a `tool` role per result); the Anthropic client regroups tool
    results into a user message when it sends.
    """

    role: Role
    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_result: ToolResult | None = None
    # Opaque; written and read only inside llm/.
    provider_blocks: ProviderBlocks | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only an assistant message can carry tool_calls")
        if self.provider_blocks is not None and self.role != "assistant":
            raise ValueError("only an assistant message can carry provider_blocks")
        if self.role == "tool":
            if self.tool_result is None:
                raise ValueError("a tool message needs a tool_result")
            if self.text is not None:
                raise ValueError("a tool message carries its text in tool_result.content")
        elif self.tool_result is not None:
            raise ValueError("only a tool message can carry a tool_result")
        if self.role in ("system", "user") and not self.text:
            raise ValueError(f"a {self.role} message needs text")
        if (
            self.role == "assistant"
            and not self.text
            and not self.tool_calls
            and self.provider_blocks is None
        ):
            # provider_blocks alone is allowed: a reply cut off at max_tokens may hold only them.
            raise ValueError("an assistant message needs text, tool_calls or provider_blocks")
        ids = [call.id for call in self.tool_calls]
        if len(ids) != len(set(ids)):
            # Each result is matched to its call by id, so ids must be unique.
            raise ValueError(f"tool_calls repeat an id: {ids}")
        return self


CACHE_READS_PER_TOKEN = 10


class ModelPrice(FrozenModel):
    """USD per million tokens."""

    # Never negative: a bad price must not make recorded spend go down.
    input: NonNegativeFloat
    output: NonNegativeFloat
    cache_read: NonNegativeFloat
    cache_write: NonNegativeFloat  # the 5-minute cache write, which the Anthropic client uses
    # Claude Haiku 5.5 costs more for a prompt over 100K tokens; the whole request is repriced.
    long_prompt: "ModelPrice | None" = None


class Usage(FrozenModel):
    """Token counts from one or more model calls. Cost is worked out in llm/pricing.py."""

    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cache_read_tokens: NonNegativeInt = 0
    cache_write_tokens: NonNegativeInt = 0

    def budget_tokens(self) -> int:
        """What counts against a token budget. A cache read costs about a tenth of a fresh
        token, and every turn reads the whole conversation again, so it counts as a tenth."""
        cached = self.cache_read_tokens // CACHE_READS_PER_TOKEN
        return self.input_tokens + self.output_tokens + self.cache_write_tokens + cached

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


# Matches the agent loop's stop conditions (Session 1.4).
StopReason = Literal["final", "max_turns", "budget", "output_limit", "error"]


# Leaf values that can't be changed in place. Anything not listed here (or a container handled
# below) is rejected, since an unknown object may be mutable.
_IMMUTABLE_LEAVES = (
    str,
    bytes,
    int,
    float,
    complex,
    bool,
    Decimal,
    UUID,
    PurePath,
    datetime,
    date,
    time,
    timedelta,
)


def _mutable_part(value: Any, path: str) -> str | None:
    """Describe the first part of `value` that can still be changed, or None if there is none."""
    if isinstance(value, BaseModel):
        if not type(value).model_config.get("frozen"):
            return f"{path} is not a frozen model"
        for name in type(value).model_fields:
            found = _mutable_part(getattr(value, name), f"{path}.{name}")
            if found is not None:
                return found
        return None
    if isinstance(value, list | dict | set | bytearray):
        return f"{path} is a mutable {type(value).__name__}"
    if isinstance(value, FrozenDict):  # the one mapping known to be read-only: check its values
        for key, item in value.items():
            found = _mutable_part(item, f"{path}[{key!r}]")
            if found is not None:
                return found
        return None
    if isinstance(value, Mapping):
        # UserDict and friends can be changed; even a MappingProxyType only hides a dict that
        # whoever made it may still hold. Only FrozenDict owns its data.
        return f"{path} is a {type(value).__name__}, which may be mutable"
    if isinstance(value, tuple | frozenset):
        for index, item in enumerate(value):
            found = _mutable_part(item, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if isinstance(value, Enum):
        # A member's value can be a mutable list or dict, so check what backs it.
        return _mutable_part(value.value, f"{path}.value")
    if value is None or isinstance(value, _IMMUTABLE_LEAVES):
        return None
    # Anything else (a user-defined object, say) is unknown: it may be changed later.
    return f"{path} is a {type(value).__name__}, which isn't known to be immutable"


class AgentResult[T: FrozenModel](FrozenModel):
    """The typed summary a subagent hands its parent. The parent never sees the transcript."""

    agent: str
    stop_reason: StopReason
    # The agent's output schema, e.g. AgentResult[TriageReport]. Set only when it finished.
    # It must be deeply immutable: a frozen model holding only tuples, frozensets and FrozenDicts
    # (checked below).
    output: T | None = None
    summary: str  # a short note for the parent, also shown in reports
    usage: Usage = Usage()
    cost_usd: NonNegativeFloat = 0.0
    unpriced: bool = False  # some calls had no known price, so `cost_usd` leaves them out
    turns: NonNegativeInt = 0

    @model_validator(mode="after")
    def _output_only_when_final(self) -> Self:
        if self.stop_reason == "final" and self.output is None:
            raise ValueError("a final result needs output")
        if self.stop_reason != "final" and self.output is not None:
            raise ValueError(f"a result that stopped on {self.stop_reason!r} can't carry output")
        if self.output is not None:
            # Deeply immutable, so a reference the caller kept can't change the result later and
            # the trace of it stays true. (Nothing is copied: there is nothing to change.)
            problem = _mutable_part(self.output, type(self.output).__name__)
            if problem is not None:
                raise ValueError(
                    f"{problem}. An agent's output must be deeply immutable: inherit from "
                    "FrozenModel and use tuples, frozensets and FrozenDict instead of "
                    "lists, dicts, sets and other mappings"
                )
        return self
