"""Tests for drydock.llm.client: the shared types and the LLMClient protocol."""

from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from drydock.core.messages import Message, ToolCall, Usage
from drydock.llm.client import (
    LLMClient,
    LLMError,
    LLMResponse,
    ModelTier,
    ToolDefinition,
    redact_key,
    wire_name_map,
)

READ_FILE = ToolDefinition(
    name="fs.read",
    description="Read a file from the repository.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)
CALL = ToolCall(id="call_1", name="fs.read", arguments={"path": "src/app.py"})


# --- ToolDefinition ---


def test_tool_definition_round_trips() -> None:
    assert ToolDefinition.model_validate_json(READ_FILE.model_dump_json()) == READ_FILE
    assert READ_FILE.model_dump()["input_schema"]["required"] == ["path"]  # plain JSON out


def test_tool_schema_must_describe_an_object() -> None:
    with pytest.raises(ValidationError, match="object"):
        ToolDefinition(name="t", description="d", input_schema={"type": "string"})


def test_tool_schema_is_read_only() -> None:
    with pytest.raises(TypeError):
        READ_FILE.input_schema["type"] = "array"  # type: ignore[index]


# --- LLMResponse ---


def test_response_round_trips() -> None:
    response = LLMResponse(
        message=Message(role="assistant", tool_calls=(CALL,)),
        stop_reason="tool_use",
        usage=Usage(input_tokens=100, output_tokens=20),
        model="claude-opus-5-5",
    )

    assert LLMResponse.model_validate_json(response.model_dump_json()) == response


def test_response_carries_an_assistant_message() -> None:
    with pytest.raises(ValidationError, match="assistant"):
        LLMResponse(
            message=Message(role="user", text="hi"),
            stop_reason="end_turn",
            usage=Usage(),
            model="m",
        )


def test_tool_use_stop_needs_tool_calls() -> None:
    with pytest.raises(ValidationError, match="tool_calls"):
        LLMResponse(
            message=Message(role="assistant", text="I'll read it."),
            stop_reason="tool_use",
            usage=Usage(),
            model="m",
        )


def test_rejects_unknown_stop_reason() -> None:
    with pytest.raises(ValidationError):
        LLMResponse.model_validate(
            {
                "message": {"role": "assistant", "text": "hi"},
                "stop_reason": "stop_sequence",  # vendors' names are normalised first
                "usage": {},
                "model": "m",
            }
        )


# --- LLMError ---


def test_llm_error_carries_details() -> None:
    error = LLMError("rate limited", provider="anthropic", status_code=429, retryable=True)

    assert str(error) == "rate limited"
    assert (error.provider, error.status_code, error.retryable) == ("anthropic", 429, True)


# --- The protocol ---


class EchoClient:
    """Fits LLMClient without inheriting from it; mypy checks the assignment below."""

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] = (),
        model_tier: ModelTier,
        max_tokens: int,
    ) -> LLMResponse:
        return LLMResponse(
            message=Message(role="assistant", text=messages[-1].text),
            stop_reason="end_turn",
            usage=Usage(),
            model=f"echo-{model_tier}",
        )


async def test_a_client_fits_the_protocol_structurally() -> None:
    client: LLMClient = EchoClient()

    response = await client.complete(
        [Message(role="user", text="ping")], model_tier="fast", max_tokens=10
    )

    assert response.message.text == "ping"
    assert response.model == "echo-fast"


# --- Tool names on the wire ---


def tool(name: str) -> ToolDefinition:
    return ToolDefinition(name=name, description="d", input_schema={"type": "object"})


def test_wire_names_map_back_to_the_real_names() -> None:
    assert wire_name_map([tool("fs.read"), tool("search")]) == {
        "fs__read": "fs.read",
        "search": "search",
    }


@pytest.mark.parametrize(("a", "b"), [("fs.read", "fs__read"), ("a._b", "a_.b")])
def test_tools_that_share_a_wire_name_are_rejected(a: str, b: str) -> None:
    with pytest.raises(ValueError, match="both go to the provider as"):
        wire_name_map([tool(a), tool(b)])


@pytest.mark.parametrize("name", ["", "has space", "slash/name", "x" * 64 + ".y"])
def test_bad_tool_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError, match="tool name"):
        tool(name)


# --- Keeping the API key out of errors ---


def test_redact_key_removes_an_echoed_key() -> None:
    error = LLMError("401: bad key sk-secret-123", provider="x")

    assert redact_key(error, "sk-secret-123") is True
    assert "sk-secret-123" not in str(error)
    assert "[redacted]" in str(error)


def test_redact_key_leaves_clean_errors_alone() -> None:
    error = LLMError("429: slow down", provider="x")

    assert redact_key(error, "sk-secret-123") is False
    assert redact_key(error, None) is False
    assert str(error) == "429: slow down"
