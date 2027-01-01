"""Tests for drydock.llm.anthropic_client. No network: a fake HTTP transport stands in."""

import json
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from drydock.config import ANTHROPIC_MODELS, LLMEndpoint
from drydock.core.messages import Message, ProviderBlocks, ToolCall, ToolResult
from drydock.llm.anthropic_client import (
    FALLBACK_BETA,
    AnthropicClient,
    build_request,
    map_error,
    parse_response,
)
from drydock.llm.client import LLMClient, LLMError, ToolDefinition

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
ENDPOINT = LLMEndpoint(
    provider="anthropic",
    protocol="anthropic",
    base_url=None,
    api_key=SecretStr("test-not-a-real-key"),  # secret-scan: allow
    models=ANTHROPIC_MODELS,
)
READ_FILE = ToolDefinition(
    name="fs.read",
    description="Read a file.",
    input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
)
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-abc"}


def request_for(messages: list[Message], model: str = OPUS, **kwargs: Any) -> dict[str, Any]:
    options: dict[str, Any] = {"max_tokens": 100, "fallbacks": False, **kwargs}
    return build_request(messages, [], model=model, **options)


# --- Request building ---


def test_system_messages_become_the_system_field() -> None:
    request = request_for(
        [
            Message(role="system", text="You are the triage agent."),
            Message(role="system", text="Be brief."),
            Message(role="user", text="Hi"),
        ]
    )

    assert request["system"] == "You are the triage agent.\n\nBe brief."
    assert request["messages"] == [{"role": "user", "content": "Hi"}]
    assert request["cache_control"] == {"type": "ephemeral"}


def test_no_system_field_without_a_system_message() -> None:
    assert "system" not in request_for([Message(role="user", text="Hi")])


def test_assistant_tool_calls_become_tool_use_blocks() -> None:
    call = ToolCall(id="toolu_1", name="fs.read", arguments={"path": "a.py", "lines": [1, 2]})

    request = request_for(
        [
            Message(role="user", text="Read it"),
            Message(role="assistant", text="Reading.", tool_calls=(call,)),
        ]
    )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Reading."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "fs__read",
                "input": {"path": "a.py", "lines": [1, 2]},  # plain JSON, not read-only types
            },
        ],
    }
    json.dumps(request)  # the whole request must be JSON-serialisable


def test_parallel_tool_results_share_one_user_message() -> None:
    calls = (ToolCall(id="a", name="fs.read"), ToolCall(id="b", name="fs.read"))

    request = request_for(
        [
            Message(role="user", text="Read both"),
            Message(role="assistant", tool_calls=calls),
            Message(role="tool", tool_result=ToolResult(call_id="a", content="one")),
            Message(
                role="tool", tool_result=ToolResult(call_id="b", content="boom", is_error=True)
            ),
            Message(role="assistant", text="Done."),
        ]
    )

    assert len(request["messages"]) == 4
    assert request["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "one"},
            {"type": "tool_result", "tool_use_id": "b", "content": "boom", "is_error": True},
        ],
    }


def test_tools_are_sent_with_their_schema() -> None:
    request = build_request(
        [Message(role="user", text="Hi")],
        [READ_FILE],
        model=OPUS,
        max_tokens=10,
        fallbacks=False,
    )

    assert request["tools"] == [
        {
            "name": "fs__read",  # the API allows no dots in tool names
            "description": "Read a file.",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    assert "tool_choice" not in request  # forced tool use is gone on current models


@pytest.mark.parametrize(
    ("model", "enabled", "expect"),
    [
        (OPUS, True, True),
        ("claude-sonnet-5-5", True, True),
        (OPUS, False, False),  # switched off
        (HAIKU, True, False),  # no server-side fallback exists for Haiku
        ("some-custom-model", True, False),  # unknown models are left alone
    ],
)
def test_fallbacks_only_where_supported(model: str, enabled: bool, expect: bool) -> None:
    request = request_for([Message(role="user", text="Hi")], model=model, fallbacks=enabled)

    assert ("fallbacks" in request) is expect
    if expect:
        assert request["fallbacks"] == "default"
        assert request["betas"] == [FALLBACK_BETA]
    else:
        assert "betas" not in request


# --- Replaying the model's own content ---


def thinking_reply(model: str = OPUS) -> dict[str, Any]:
    return {
        "model": model,
        "stop_reason": "tool_use",
        "content": [
            THINKING,
            {"type": "tool_use", "id": "toolu_1", "name": "fs__read", "input": {"path": "a.py"}},
        ],
        "usage": {"input_tokens": 5, "output_tokens": 7},
    }


def test_thinking_blocks_are_replayed_to_the_same_model() -> None:
    assistant = parse_response(thinking_reply()).message
    history = [Message(role="user", text="Read a.py"), assistant]

    sent = request_for(history, model=OPUS)["messages"][1]["content"]

    assert sent == thinking_reply()["content"]  # exactly what the model returned


def test_thinking_blocks_are_not_sent_to_another_model() -> None:
    assistant = parse_response(thinking_reply()).message
    history = [Message(role="user", text="Read a.py"), assistant]

    sent = request_for(history, model=HAIKU)["messages"][1]["content"]

    assert sent == [
        {"type": "tool_use", "id": "toolu_1", "name": "fs__read", "input": {"path": "a.py"}}
    ]


def test_blocks_from_another_provider_are_ignored() -> None:
    other = ProviderBlocks(protocol="openai", model=OPUS, blocks=({"type": "x"},))
    history = [
        Message(role="user", text="Hi"),
        Message(role="assistant", text="Yo", provider_blocks=other),
    ]

    assert request_for(history)["messages"][1]["content"] == [{"type": "text", "text": "Yo"}]


# --- Parsing replies ---


def test_parses_text_and_usage() -> None:
    response = parse_response(
        {
            "model": OPUS,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": None,
            },
        }
    )

    assert response.message.text == "Hello there"
    assert response.stop_reason == "end_turn"
    assert response.model == OPUS
    assert (response.usage.input_tokens, response.usage.output_tokens) == (10, 4)
    assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (100, 0)
    assert response.message.provider_blocks is None  # nothing would be lost


def test_parses_tool_calls() -> None:
    response = parse_response(thinking_reply(), [READ_FILE])  # "fs__read" comes back as "fs.read"

    assert response.stop_reason == "tool_use"
    assert response.message.tool_calls == (
        ToolCall(id="toolu_1", name="fs.read", arguments={"path": "a.py"}),
    )
    assert response.message.provider_blocks is not None  # the thinking block is kept
    assert response.message.provider_blocks.model == OPUS


@pytest.mark.parametrize(
    ("api_value", "expected"),
    [
        ("end_turn", "end_turn"),
        ("stop_sequence", "end_turn"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "context_window"),
        ("refusal", "refusal"),
        ("pause_turn", "other"),
        (None, "other"),
    ],
)
def test_stop_reasons_are_normalised(api_value: str | None, expected: str) -> None:
    content: list[dict[str, Any]] = [{"type": "text", "text": "x"}]
    if api_value == "tool_use":
        content = [{"type": "tool_use", "id": "t", "name": "n", "input": {}}]

    response = parse_response(
        {"model": OPUS, "stop_reason": api_value, "content": content, "usage": {}}
    )

    assert response.stop_reason == expected


def test_a_refusal_with_no_content_still_parses() -> None:
    response = parse_response(
        {"model": OPUS, "stop_reason": "refusal", "content": [], "usage": {"input_tokens": 3}}
    )

    assert response.stop_reason == "refusal"
    assert response.message.text is not None
    assert "refusal" in response.message.text


def test_only_the_answer_after_a_fallback_counts() -> None:
    reply = {
        "model": "claude-opus-4-8",
        "stop_reason": "end_turn",
        "content": [
            THINKING,
            {"type": "text", "text": "partial from the model that declined"},
            {"type": "fallback", "from": {"model": OPUS}, "to": {"model": "claude-opus-4-8"}},
            {"type": "text", "text": "the real answer"},
        ],
        "usage": {},
    }

    response = parse_response(reply)

    assert response.message.text == "the real answer"
    blocks = response.message.provider_blocks
    assert blocks is not None and blocks.model == OPUS  # replayed to the model that was asked
    # The switch point stays; the declined attempt's thinking does not.
    assert [b["type"] for b in blocks.blocks] == ["text", "fallback", "text"]
    assert response.model == "claude-opus-4-8"  # who actually answered


# --- Errors ---


def _http_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    return cls("nope", response=response, body=None)


@pytest.mark.parametrize(
    ("cls", "status", "retryable"),
    [
        (anthropic.RateLimitError, 429, True),
        (anthropic.InternalServerError, 500, True),
        (anthropic.InternalServerError, 529, True),  # overloaded
        (anthropic.BadRequestError, 400, False),
        (anthropic.AuthenticationError, 401, False),
        (anthropic.NotFoundError, 404, False),
    ],
)
def test_status_errors_are_wrapped(
    cls: type[anthropic.APIStatusError], status: int, retryable: bool
) -> None:
    error = map_error(_http_error(cls, status))

    assert isinstance(error, LLMError)
    assert (error.provider, error.status_code, error.retryable) == ("anthropic", status, retryable)


def test_connection_errors_are_retryable() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    error = map_error(anthropic.APIConnectionError(request=request))

    assert error.retryable is True
    assert error.status_code is None


# --- The client, against a fake HTTP transport ---


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def text_stream(text: str, model: str = OPUS) -> bytes:
    return sse(
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 25, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 15},
        },
        {"type": "message_stop"},
    )


def client_with(handler: Any) -> AnthropicClient:
    sdk = anthropic.AsyncAnthropic(
        api_key="test-not-a-real-key",  # secret-scan: allow
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicClient(ENDPOINT, sdk=sdk)


async def test_complete_end_to_end() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=text_stream("Hi there")
        )

    client: LLMClient = client_with(handler)  # fits the protocol (checked by mypy)

    response = await client.complete(
        [Message(role="system", text="Be brief."), Message(role="user", text="Hello")],
        tools=[READ_FILE],
        model_tier="strong",
        max_tokens=64,
    )

    assert response.message.text == "Hi there"
    assert response.stop_reason == "end_turn"
    assert response.model == OPUS
    assert (response.usage.input_tokens, response.usage.output_tokens) == (25, 15)

    (request,) = seen
    body = json.loads(request.content)
    assert body["model"] == OPUS  # the "strong" tier
    assert body["max_tokens"] == 64
    assert body["system"] == "Be brief."
    assert body["stream"] is True
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in request.headers["anthropic-beta"]
    assert request.headers["authorization"] == "Bearer test-not-a-real-key"


async def test_complete_picks_the_model_by_tier() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=text_stream("ok", model=HAIKU),
        )

    client = client_with(handler)
    await client.complete([Message(role="user", text="Hi")], model_tier="fast", max_tokens=8)

    assert bodies[0]["model"] == HAIKU
    assert "fallbacks" not in bodies[0]  # none for Haiku


async def test_complete_wraps_api_errors() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        )

    client = client_with(handler)

    with pytest.raises(LLMError) as raised:
        await client.complete([Message(role="user", text="Hi")], model_tier="fast", max_tokens=8)

    assert raised.value.status_code == 529
    assert raised.value.retryable is True
    assert "test-not-a-real-key" not in str(raised.value)  # never leak the key


def test_rejects_an_endpoint_for_another_protocol() -> None:
    wrong = ENDPOINT.model_copy(update={"protocol": "openai"})

    with pytest.raises(ValueError, match="anthropic endpoint"):
        AnthropicClient(wrong)


# --- Review fixes ---


def test_thinking_only_turn_for_another_model_is_not_sent_empty() -> None:
    thinking_only = Message(
        role="assistant",
        provider_blocks=ProviderBlocks(protocol="anthropic", model=OPUS, blocks=(THINKING,)),
    )

    sent = request_for([Message(role="user", text="Hi"), thinking_only], model=HAIKU)

    assert sent["messages"][1]["content"] == [{"type": "text", "text": "[no visible content]"}]


async def test_an_echoed_api_key_never_reaches_the_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            401,
            json={
                "type": "error",
                "error": {"type": "authentication_error", "message": "bad key test-not-a-real-key"},
            },
        )

    with pytest.raises(LLMError) as raised:
        await client_with(handler).complete(
            [Message(role="user", text="Hi")], model_tier="fast", max_tokens=8
        )

    assert "test-not-a-real-key" not in str(raised.value)
    assert raised.value.__cause__ is None  # the vendor error still holds the key


async def test_the_client_keeps_its_own_copy_of_the_model_mapping() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=text_stream("ok", HAIKU)
        )

    endpoint = ENDPOINT.model_copy(update={"models": dict(ANTHROPIC_MODELS)})
    sdk = anthropic.AsyncAnthropic(
        api_key="k",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    client = AnthropicClient(endpoint, sdk=sdk)

    endpoint.models["fast"] = "some-other-model"  # changed after the client was built
    await client.complete([Message(role="user", text="Hi")], model_tier="fast", max_tokens=8)

    assert bodies[0]["model"] == HAIKU


def test_colliding_tool_names_are_rejected_before_sending() -> None:
    clash = ToolDefinition(name="fs__read", description="d", input_schema={"type": "object"})

    with pytest.raises(ValueError, match="both go to the provider as"):
        build_request(
            [Message(role="user", text="Hi")],
            [READ_FILE, clash],
            model=OPUS,
            max_tokens=10,
            fallbacks=False,
        )


def test_declined_fallback_attempts_are_reported_for_billing() -> None:
    reply = {
        "model": "claude-opus-4-8",
        "stop_reason": "end_turn",
        "content": [
            {"type": "fallback", "from": {"model": "claude-fable-5"}, "to": {"model": "x"}},
            {"type": "text", "text": "Hi"},
        ],
        "usage": {
            "input_tokens": 412,
            "output_tokens": 264,
            "iterations": [
                {
                    "type": "message",
                    "model": "claude-fable-5",
                    "input_tokens": 535,
                    "output_tokens": 7,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-opus-4-8",
                    "input_tokens": 412,
                    "output_tokens": 264,
                },
            ],
        },
    }

    response = parse_response(reply)

    assert response.usage.input_tokens == 412
    assert [
        (a.model, a.usage.input_tokens, a.usage.output_tokens) for a in response.other_attempts
    ] == [("claude-fable-5", 535, 7)]


def test_the_serving_model_comes_from_the_fallback_not_message_start() -> None:
    base = {
        "model": "claude-fable-5",  # what message_start named: the requested model
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "Hi"}],
    }
    by_usage = {
        **base,
        "usage": {"iterations": [{"type": "fallback_message", "model": "claude-opus-4-8"}]},
    }
    by_block = {
        **base,
        "content": [
            {"type": "fallback", "from": {"model": "claude-fable-5"}, "to": {"model": "m2"}},
            {"type": "text", "text": "Hi"},
        ],
        "usage": {},
    }

    assert parse_response(by_usage).model == "claude-opus-4-8"
    assert parse_response(by_block).model == "m2"
    assert parse_response({**base, "usage": {}}).model == "claude-fable-5"


def test_a_fallback_turn_is_replayed_with_its_switch_point() -> None:
    switch = {"type": "fallback", "from": {"model": OPUS}, "to": {"model": "claude-opus-4-8"}}
    reply = {
        "model": "claude-opus-4-8",
        "stop_reason": "tool_use",
        "content": [
            {"type": "tool_use", "id": "old", "name": "read", "input": {}},
            {"type": "server_tool_use", "id": "lonely", "name": "web_search", "input": {}},
            switch,
            THINKING,
            {"type": "tool_use", "id": "new", "name": "read", "input": {}},
        ],
        "usage": {},
    }

    response = parse_response(reply)

    assert response.message.provider_blocks is not None
    kept = response.message.provider_blocks.blocks
    assert [b["type"] for b in kept] == ["fallback", "thinking", "tool_use"]
    assert [call.id for call in response.message.tool_calls] == ["new"]
