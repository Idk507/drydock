"""Tests for drydock.llm.fake.FakeLLMClient."""

import pytest
from pydantic import ValidationError

from drydock.core.messages import Message, ToolCall, ToolResult, Usage
from drydock.llm.client import LLMClient, LLMError, ToolDefinition
from drydock.llm.fake import FAKE_MODEL, FakeLLMClient, FakeScriptExhaustedError

QUESTION = Message(role="user", text="Where is main()?")
READ_FILE = ToolDefinition(
    name="fs.read",
    description="Read a file.",
    input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
)


async def test_plays_the_script_in_order() -> None:
    fake = FakeLLMClient(
        [
            FakeLLMClient.tool_call("fs.read", path="src/app.py"),
            FakeLLMClient.reply("It is in src/app.py."),
        ]
    )
    client: LLMClient = fake  # fits the protocol (checked by mypy)

    first = await client.complete([QUESTION], tools=[READ_FILE], model_tier="fast", max_tokens=100)
    assert first.stop_reason == "tool_use"
    assert first.message.tool_calls[0].arguments == {"path": "src/app.py"}

    history = [
        QUESTION,
        first.message,
        Message(role="tool", tool_result=ToolResult(call_id="call_fs.read", content="def main()")),
    ]
    second = await client.complete(history, model_tier="fast", max_tokens=100)
    assert second.message.text == "It is in src/app.py."
    assert second.model == FAKE_MODEL
    assert fake.remaining == 0


async def test_records_every_request() -> None:
    fake = FakeLLMClient([FakeLLMClient.reply("ok")])

    await fake.complete([QUESTION], tools=[READ_FILE], model_tier="strong", max_tokens=42)

    (request,) = fake.requests
    assert request.messages == (QUESTION,)
    assert request.tools == (READ_FILE,)
    assert (request.model_tier, request.max_tokens) == ("strong", 42)


async def test_running_past_the_script_fails_loudly() -> None:
    fake = FakeLLMClient([FakeLLMClient.reply("only one")])
    await fake.complete([QUESTION], model_tier="fast", max_tokens=10)

    with pytest.raises(FakeScriptExhaustedError, match="call 2"):
        await fake.complete([QUESTION], model_tier="fast", max_tokens=10)


async def test_scripted_errors_are_raised() -> None:
    error = LLMError("overloaded", provider="fake", status_code=529, retryable=True)
    fake = FakeLLMClient([error, FakeLLMClient.reply("recovered")])

    with pytest.raises(LLMError) as raised:
        await fake.complete([QUESTION], model_tier="fast", max_tokens=10)
    assert raised.value is error

    reply = await fake.complete([QUESTION], model_tier="fast", max_tokens=10)
    assert reply.message.text == "recovered"


async def test_rejects_invalid_requests() -> None:
    fake = FakeLLMClient([FakeLLMClient.reply("never sent")])

    with pytest.raises(ValidationError):
        await fake.complete([QUESTION], model_tier="huge", max_tokens=10)  # type: ignore[arg-type]
    assert fake.remaining == 1  # a bad request doesn't use up a reply


def test_tool_calls_builds_parallel_calls() -> None:
    calls = (
        ToolCall(id="a", name="fs.read", arguments={"path": "a.py"}),
        ToolCall(id="b", name="fs.read", arguments={"path": "b.py"}),
    )

    response = FakeLLMClient.tool_calls(*calls, text="Reading both.", usage=Usage(output_tokens=9))

    assert response.message.tool_calls == calls
    assert response.message.text == "Reading both."
    assert response.usage.output_tokens == 9


def test_reply_can_simulate_a_cut_off_answer() -> None:
    response = FakeLLMClient.reply("The answer is", stop_reason="max_tokens")

    assert response.stop_reason == "max_tokens"
