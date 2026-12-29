"""Context compaction in the agent loop."""

from typing import Any

from drydock.core.agent import SUBMIT_TOOL, Agent, AgentSpec, Answer
from drydock.core.compact import clear_old_results
from drydock.core.messages import FrozenModel, Message, ProviderBlocks, ToolCall, ToolResult, Usage
from drydock.core.tools import ToolRegistry, tool
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient


class SizeArgs(FrozenModel):
    tag: str


@tool("util.big", "A lot of text.")
async def big(args: SizeArgs) -> str:
    return args.tag * 3_000


class Verdict(FrozenModel):
    file: str


BLOCKS = ProviderBlocks(
    protocol="anthropic",
    model="m",
    blocks=({"type": "thinking", "thinking": "", "signature": "s"},),
)


def thought(response: LLMResponse) -> LLMResponse:
    message = response.message.model_copy(update={"provider_blocks": BLOCKS})
    return response.model_copy(update={"message": message})


def call(tag: str) -> LLMResponse:
    return thought(FakeLLMClient.tool_call("util.big", call_id=f"c{tag}", usage=Usage(), tag=tag))


def results(messages: tuple[Message, ...]) -> list[ToolResult]:
    return [m.tool_result for m in messages if m.tool_result is not None]


def paired(messages: tuple[Message, ...]) -> bool:
    asked = [c.id for m in messages for c in m.tool_calls]
    return asked == [r.call_id for r in results(messages)]


async def run(limit: int, script: list[LLMResponse], **spec: Any) -> FakeLLMClient:
    client = FakeLLMClient(script)
    agent = Agent(
        AgentSpec(name="t", system_prompt="s", max_context_tokens=limit // 4, **spec),
        client,
        ToolRegistry([big]),
        Answer,
    )
    assert (await agent.run("go")).stop_reason == "final"
    return client


async def test_old_results_are_stubbed_and_pairing_kept() -> None:
    script = [call(t) for t in "abcdefg"] + [FakeLLMClient.reply("done")]

    client = await run(16_000, script, max_turns=20)

    last = client.requests[-1].messages
    assert paired(last)
    contents = [r.content for r in results(last)]
    assert "removed to save context" in contents[0] and "util.big" in contents[0]
    assert contents[-1] == "g" * 3_000 and contents[-2] == "f" * 3_000
    assert sum(len(c) for c in contents) < 16_000


async def test_thinking_is_dropped_only_once_history_was_rewritten() -> None:
    script = [call(t) for t in "abcdefg"] + [FakeLLMClient.reply("done")]

    client = await run(16_000, script, max_turns=20)

    before = [m.provider_blocks for m in client.requests[2].messages if m.role == "assistant"]
    assert before == [BLOCKS, BLOCKS]
    first_cut = next(
        r for r in client.requests if any("removed" in x.content for x in results(r.messages))
    )
    assert all(m.provider_blocks is None for m in first_cut.messages)


async def test_a_short_run_is_left_alone() -> None:
    client = await run(100_000, [call("a"), call("b"), FakeLLMClient.reply("done")])

    last = client.requests[-1].messages
    assert [r.content[0] for r in results(last)] == ["a", "b"]
    assert [m.provider_blocks for m in last if m.role == "assistant"] == [BLOCKS, BLOCKS]


def test_the_newest_turn_is_never_cut() -> None:
    calls = tuple(ToolCall(id=str(i), name="util.big") for i in range(6))
    messages = [
        Message(role="user", text="go"),
        Message(role="assistant", tool_calls=calls, provider_blocks=BLOCKS),
        *(
            Message(role="tool", tool_result=ToolResult(call_id=c.id, content="x" * 5_000))
            for c in calls
        ),
    ]
    before = list(messages)

    assert clear_old_results(messages, free=10**9) == 0
    assert messages == before


def test_a_turn_of_only_provider_blocks_stays_a_valid_message() -> None:
    messages = [Message(role="user", text="go"), Message(role="assistant", provider_blocks=BLOCKS)]
    for i in range(8):
        messages.append(Message(role="assistant", tool_calls=(ToolCall(id=str(i), name="a.b"),)))
        result = ToolResult(call_id=str(i), content="x" * 2_000, is_error=True)
        messages.append(Message(role="tool", tool_result=result))

    assert clear_old_results(messages, free=10**9) > 0
    assert messages[1] == Message(role="assistant", text="[no visible content]")
    assert messages[3].tool_result is not None and messages[3].tool_result.is_error


async def test_taking_tools_away_on_the_last_reply_drops_thinking() -> None:
    # The API rejects thinking that was produced with a different tool list.
    client = FakeLLMClient([call("a"), FakeLLMClient.tool_call(SUBMIT_TOOL, file="x")])
    agent = Agent(
        AgentSpec(name="t", system_prompt="s", max_turns=2),
        client,
        ToolRegistry([big]),
        Verdict,
    )

    assert (await agent.run("go")).stop_reason == "final"

    assert all(m.provider_blocks is None for m in client.requests[-1].messages)
