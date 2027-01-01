"""The LLM interface the rest of Drydock sees.

Agents call `LLMClient.complete(...)` with provider-neutral messages and get an `LLMResponse`
back. Which vendor answered is invisible outside `llm/`: vendor types never leave this package,
and vendor errors are wrapped in `LLMError`.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, Self

from pydantic import JsonValue, field_serializer, field_validator, model_validator

from drydock.config import ModelTier
from drydock.core.messages import FrozenModel, Message, Usage, freeze_json, thaw_json

__all__ = [
    "AttemptUsage",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LLMStopReason",
    "ModelTier",
    "ToolDefinition",
    "context_window",
    "redact_key",
    "wire_name",
    "wire_name_map",
]

# Vendors' stop reasons, normalised. A refusal is a normal result: the agent loop decides
# what to do with it.
# "max_tokens" is the reply's own limit; "context_window" means the conversation left it no room.
LLMStopReason = Literal["end_turn", "tool_use", "max_tokens", "context_window", "refusal", "other"]


_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_MAX_WIRE_NAME = 64  # the shortest limit among the APIs


def wire_name(tool_name: str) -> str:
    """A tool name as APIs accept it: they allow no dots, so "fs.read" is sent as "fs__read"."""
    return tool_name.replace(".", "__")


class ToolDefinition(FrozenModel):
    """A tool offered to the model. Session 1.3's registry builds these from Python functions."""

    name: str
    description: str

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _TOOL_NAME.fullmatch(value) or len(wire_name(value)) > _MAX_WIRE_NAME:
            raise ValueError(
                f"tool name {value!r} must use only letters, digits, '_', '-' and '.', and be "
                f"at most {_MAX_WIRE_NAME} characters once each '.' becomes '__'"
            )
        return value

    # JSON Schema of the tool's input object. Stored read-only.
    input_schema: Mapping[str, JsonValue]

    @field_validator("input_schema", mode="after")
    @classmethod
    def _freeze_schema(cls, value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        if value.get("type") != "object":
            raise ValueError('input_schema must describe an object ("type": "object")')
        frozen: Mapping[str, JsonValue] = freeze_json(value)
        return frozen

    @field_serializer("input_schema")
    def _thaw_schema(self, value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        thawed: dict[str, JsonValue] = thaw_json(value)
        return thawed


class AttemptUsage(FrozenModel):
    """Tokens one model used on a request that was not the one that answered."""

    model: str
    usage: Usage


class LLMResponse(FrozenModel):
    """One model reply."""

    message: Message  # an assistant message, ready to append to the conversation
    stop_reason: LLMStopReason
    usage: Usage  # the answering model's tokens only
    model: str  # the model id that actually answered; pricing needs it
    # Other attempts made for this reply (e.g. a model that declined before a server-side
    # fallback answered). They can be billed too, at their own model's rates, so cost
    # accounting must include them (`CostLedger.record_response` does).
    other_attempts: tuple[AttemptUsage, ...] = ()
    # True when the model returned nothing and `message.text` is a placeholder.
    empty: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError("an LLMResponse carries an assistant message")
        if self.stop_reason == "tool_use" and not self.message.tool_calls:
            raise ValueError('stop_reason "tool_use" needs tool_calls in the message')
        return self


def wire_name_map(tools: Sequence[ToolDefinition]) -> dict[str, str]:
    """Wire name -> real name for the offered tools. Raises if two tools share a wire name.

    Dots become "__", so "fs.read" and "fs__read" (or "a._b" and "a_.b") would be told apart
    by us but not by the provider, and a call could reach the wrong tool.
    """
    names: dict[str, str] = {}
    for tool in tools:
        wire = wire_name(tool.name)
        if wire in names and names[wire] != tool.name:
            raise ValueError(
                f"tools {names[wire]!r} and {tool.name!r} both go to the provider as {wire!r}"
            )
        names[wire] = tool.name
    return names


class LLMError(Exception):
    """Any failure talking to a provider, after the SDK's own retries.

    The only LLM error agents catch. `retryable` says whether trying again later may help
    (rate limits, overload, network), as opposed to a bad request or a bad key.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


def redact_key(error: LLMError, key: str | None) -> bool:
    """Remove the API key from `error`'s message if a server echoed it back.

    Returns True if it was there. The caller must then not chain the vendor exception
    (`raise error from None`): that exception still holds the key.
    """
    if not key or key not in str(error):
        return False
    error.args = (str(error).replace(key, "[redacted]"),)
    return True


DEFAULT_CONTEXT_WINDOW = 128_000  # tokens, where the model's is not configured


def context_window(client: object, tier: ModelTier) -> int:
    """The window of the client's model for `tier`. A client need not say: then the default."""
    ask = getattr(client, "context_window", None)
    return int(ask(tier)) if ask else DEFAULT_CONTEXT_WINDOW


class LLMClient(Protocol):
    """What every client (Anthropic, OpenAI-compatible, the fake) provides.

    A Protocol, not a base class: a client fits by having this method, without inheriting.
    """

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] = (),
        model_tier: ModelTier,
        max_tokens: int,
        require_tool: str | None = None,
    ) -> LLMResponse:
        """Send the conversation and return the model's next message.

        `require_tool` names the one tool the reply must call, where the provider can force it.
        It is a request, not a promise: callers still check what came back.

        Raises `LLMError` for any provider failure.
        """
        ...
