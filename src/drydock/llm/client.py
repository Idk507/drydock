"""The LLM interface the rest of Drydock sees.

Agents call `LLMClient.complete(...)` with provider-neutral messages and get an `LLMResponse`
back. Which vendor answered is invisible outside `llm/`: vendor types never leave this package,
and vendor errors are wrapped in `LLMError`.
"""

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, Self

from pydantic import JsonValue, field_serializer, field_validator, model_validator

from drydock.config import ModelTier
from drydock.core.messages import FrozenModel, Message, Usage, freeze_json, thaw_json

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LLMStopReason",
    "ModelTier",
    "ToolDefinition",
]

# Vendors' stop reasons, normalised. A refusal is a normal result: the agent loop decides
# what to do with it.
LLMStopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


def wire_name(tool_name: str) -> str:
    """A tool name as APIs accept it: they allow no dots, so "fs.read" is sent as "fs__read"."""
    return tool_name.replace(".", "__")


class ToolDefinition(FrozenModel):
    """A tool offered to the model. Session 1.3's registry builds these from Python functions."""

    name: str
    description: str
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


class LLMResponse(FrozenModel):
    """One model reply."""

    message: Message  # an assistant message, ready to append to the conversation
    stop_reason: LLMStopReason
    usage: Usage
    model: str  # the model id that actually answered; pricing needs it

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError("an LLMResponse carries an assistant message")
        if self.stop_reason == "tool_use" and not self.message.tool_calls:
            raise ValueError('stop_reason "tool_use" needs tool_calls in the message')
        return self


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
    ) -> LLMResponse:
        """Send the conversation and return the model's next message.

        Raises `LLMError` for any provider failure.
        """
        ...
