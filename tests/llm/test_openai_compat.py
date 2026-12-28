"""Tests for drydock.llm.openai_compat. No network: a fake HTTP transport stands in."""

import asyncio
import json
from typing import Any

import httpx2
import openai
import pytest
from pydantic import SecretStr

from drydock.config import LLMEndpoint
from drydock.core.messages import Message, ToolCall, ToolResult
from drydock.llm.client import LLMClient, LLMError, LLMResponse, ToolDefinition
from drydock.llm.openai_compat import (
    OpenAICompatClient,
    build_request,
    map_error,
    parse_response,
)

KEY = "test-not-a-real-key"
ENDPOINT = LLMEndpoint(
    provider="openai_compatible",
    protocol="openai",
    base_url="http://localhost:11434/v1",
    api_key=SecretStr(KEY),
    models={"fast": "small", "standard": "medium", "strong": "large"},
)
READ_FILE = ToolDefinition(
    name="fs.read",
    description="Read a file.",
    input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
)


def reply(finish: str = "stop", **message: Any) -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "medium",
        "choices": [
            {"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}
        ],
    }


def tool_call(arguments: str = '{"path": "a.py"}', call_id: str = "call_1") -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "fs__read", "arguments": arguments},
    }


def parse(data: dict[str, Any]) -> LLMResponse:
    return parse_response(data, provider="openai", model="medium", tools=[READ_FILE])


def test_builds_the_whole_conversation() -> None:
    call = ToolCall(id="call_1", name="fs.read", arguments={"path": "a.py"})

    request = build_request(
        [
            Message(role="system", text="Be brief."),
            Message(role="user", text="Read it"),
            Message(role="assistant", tool_calls=(call,)),
            Message(
                role="tool",
                tool_result=ToolResult(call_id="call_1", content="missing", is_error=True),
            ),
        ],
        [READ_FILE],
        provider="huggingface",
        model="m",
        max_tokens=50,
    )

    assert request["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Read it"},
        {"role": "assistant", "content": None, "tool_calls": [tool_call()]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Error: missing"},
    ]
    assert request["tools"][0]["function"]["name"] == "fs__read"  # no dots on the wire
    assert request["max_tokens"] == 50
    json.dumps(request)


def test_openai_itself_gets_max_completion_tokens() -> None:
    request = build_request(
        [Message(role="user", text="Hi")], [], provider="openai", model="m", max_tokens=9
    )

    assert request["max_completion_tokens"] == 9
    assert "max_tokens" not in request
    assert "tools" not in request


@pytest.mark.parametrize("finish", ["tool_calls", "stop"])  # some servers say "stop"
def test_parses_tool_calls_with_their_real_names(finish: str) -> None:
    response = parse(reply(finish, tool_calls=[tool_call()]))

    assert response.stop_reason == "tool_use"
    assert response.message.tool_calls == (
        ToolCall(id="call_1", name="fs.read", arguments={"path": "a.py"}),
    )


def test_repeated_or_missing_ids_are_replaced() -> None:
    calls = [tool_call(call_id=""), tool_call(call_id="x"), tool_call(call_id="x")]

    ids = [c.id for c in parse(reply("tool_calls", tool_calls=calls)).message.tool_calls]

    assert len(set(ids)) == 3
    assert all(ids)


@pytest.mark.parametrize("arguments", ['{"path": ', "[1]"])
def test_malformed_arguments_are_a_retryable_error(arguments: str) -> None:
    with pytest.raises(LLMError) as raised:
        parse(reply("tool_calls", tool_calls=[tool_call(arguments)]))

    assert raised.value.retryable is True


def test_a_call_cut_off_by_the_token_limit_is_dropped() -> None:
    response = parse(reply("length", tool_calls=[tool_call('{"path": ')]))

    assert response.stop_reason == "max_tokens"
    assert response.message.tool_calls == ()


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (reply("stop", content="hi"), "end_turn"),
        (reply("length", content="hi"), "max_tokens"),
        (reply("content_filter"), "refusal"),
        (reply("stop", refusal="I can't help."), "refusal"),
        (reply("tool_calls", content="hi"), "other"),  # asked for tools but named none
        (reply("eos", content="hi"), "other"),
    ],
)
def test_stop_reasons_are_normalised(data: dict[str, Any], expected: str) -> None:
    assert parse(data).stop_reason == expected


def test_cached_tokens_are_not_counted_twice() -> None:
    data = reply(content="hi")
    data["usage"] = {
        "prompt_tokens": 100,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 80},
    }

    usage = parse(data).usage

    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (20, 80, 7)


def test_no_choices_is_an_error() -> None:
    with pytest.raises(LLMError, match="no choices"):
        parse({"choices": []})


def client_with(handler: Any) -> OpenAICompatClient:
    sdk = openai.AsyncOpenAI(
        api_key=KEY,
        base_url=ENDPOINT.base_url,
        max_retries=0,
        http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAICompatClient(ENDPOINT, sdk=sdk)


async def test_complete_end_to_end() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=reply(content="Hi there"))

    client: LLMClient = client_with(handler)  # fits the protocol (checked by mypy)

    response = await client.complete(
        [Message(role="user", text="Hello")], model_tier="strong", max_tokens=64
    )

    assert response.message.text == "Hi there"
    (request,) = seen
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    assert json.loads(request.content)["model"] == "large"  # the "strong" tier
    assert request.headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (503, True), (401, False)])
async def test_api_errors_are_wrapped_without_the_key(status: int, retryable: bool) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json={"error": {"message": f"bad key {KEY}"}})

    with pytest.raises(LLMError) as raised:
        await client_with(handler).complete(
            [Message(role="user", text="Hi")], model_tier="fast", max_tokens=8
        )

    assert (raised.value.status_code, raised.value.retryable) == (status, retryable)
    assert raised.value.provider == "openai_compatible"
    assert KEY not in str(raised.value)


async def test_a_web_page_instead_of_json_is_an_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/html"}, text="<html></html>")

    with pytest.raises(LLMError, match="base URL"):
        await client_with(handler).complete(
            [Message(role="user", text="Hi")], model_tier="fast", max_tokens=8
        )


def test_a_keyless_server_never_gets_the_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-key")

    client = OpenAICompatClient(ENDPOINT.model_copy(update={"api_key": None}))

    assert client._sdk.api_key == "not-needed"


def test_rejects_an_endpoint_for_another_protocol() -> None:
    wrong = ENDPOINT.model_copy(update={"protocol": "anthropic"})

    with pytest.raises(ValueError, match="openai endpoint"):
        OpenAICompatClient(wrong)


def test_a_required_tool_is_forced_by_its_wire_name() -> None:
    message = [Message(role="user", text="Hi")]
    definition = ToolDefinition(name="fs.read", description="d", input_schema={"type": "object"})

    request = build_request(
        message, [definition], provider="nvidia", model="m", max_tokens=9, require_tool="fs.read"
    )

    assert request["tool_choice"] == {"type": "function", "function": {"name": "fs__read"}}


SIGNED = {"google": {"thought_signature": "opaque"}}


def test_gemini_gets_its_thought_signature_back() -> None:
    # Gemini 3 and later answer 400 to a tool result whose call lost its signature.
    call = {"id": "c1", "function": {"name": "fs_read", "arguments": "{}"}, "extra_content": SIGNED}
    reply = {"choices": [{"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
    message = parse_response(reply, provider="gemini", model="m").message

    sent = build_request([message], [], provider="gemini", model="m", max_tokens=9)
    elsewhere = build_request([message], [], provider="nvidia", model="m", max_tokens=9)

    assert sent["messages"][0]["tool_calls"][0]["extra_content"] == SIGNED
    assert "extra_content" not in elsewhere["messages"][0]["tool_calls"][0]


@pytest.mark.parametrize(("provider", "retries"), [("gemini", 10), ("nvidia", 2)])
def test_gemini_waits_out_its_per_minute_limit(provider: str, retries: int) -> None:
    client = OpenAICompatClient(ENDPOINT.model_copy(update={"provider": provider}))

    assert client._sdk.max_retries == retries


async def test_gemini_runs_at_most_two_requests_at_once() -> None:
    # Parallel agents on a free key hit its per-minute limit; a small gate keeps them under it.
    running = peak = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return httpx2.Response(200, json=reply(content="ok"))

    sdk = openai.AsyncOpenAI(
        api_key=KEY,
        base_url=ENDPOINT.base_url,
        max_retries=0,
        http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    client = OpenAICompatClient(ENDPOINT.model_copy(update={"provider": "gemini"}), sdk=sdk)

    await asyncio.gather(
        *(
            client.complete([Message(role="user", text="Hi")], model_tier="fast", max_tokens=8)
            for _ in range(6)
        )
    )

    assert peak == 2


def test_a_daily_quota_error_says_so_and_is_not_retried() -> None:
    # Gemini's free tier allows 20 requests a day per model; waiting a minute won't help.
    body = [
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded: Generate content requests per day limit exceeded."
                " Please retry in 13h40m.",
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ]
                    }
                ],
            }
        }
    ]
    response = httpx2.Response(429, json=body, request=httpx2.Request("POST", "http://x"))
    error = openai.RateLimitError("Error code: 429", response=response, body=body)

    wrapped = map_error(error, provider="gemini")

    assert wrapped.retryable is False
    assert "per day" in str(wrapped)
    assert "13h40m" in str(wrapped)


def test_a_per_minute_limit_is_still_retryable() -> None:
    body = {"error": {"message": "Too many requests per minute."}}
    response = httpx2.Response(429, json=body, request=httpx2.Request("POST", "http://x"))
    error = openai.RateLimitError("Error code: 429", response=response, body=body)

    assert map_error(error, provider="gemini").retryable is True
