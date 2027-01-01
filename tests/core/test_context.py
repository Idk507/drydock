"""Stage 2 (Context): pinned notes, summarising compaction and retrievable long output."""

import re
from typing import Any

import pytest

from drydock.core.agent import Agent, AgentSpec, Answer
from drydock.core.compact import is_overflow
from drydock.core.messages import FrozenModel, Message, ToolCall, ToolResult, Usage
from drydock.core.scratch import MAX_NOTES_CHARS, OutputStore
from drydock.core.tools import ToolRegistry, tool
from drydock.llm.client import LLMError, LLMResponse
from drydock.llm.fake import FakeLLMClient


class SizeArgs(FrozenModel):
    tag: str


@tool("util.big", "A lot of text.")
async def big(args: SizeArgs) -> str:
    return args.tag * 3_000


@tool("util.huge", "More text than a result may hold.")
async def huge(args: SizeArgs) -> str:
    return "HEAD\n" + args.tag * 5_000 + "\nMIDDLE-MARKER\n" + args.tag * 5_000 + "\nTAIL"


UNCOUNTED = Usage()  # a provider that reports no usage: the loop estimates the size itself


def call(tag: str, **kwargs: Any) -> LLMResponse:
    kwargs.setdefault("usage", UNCOUNTED)
    return FakeLLMClient.tool_call("util.big", call_id=f"c{tag}", tag=tag, **kwargs)


def note(text: str, call_id: str = "n1") -> LLMResponse:
    write = ToolCall(id=call_id, name="notes.write", arguments={"text": text})
    return FakeLLMClient.tool_calls(write, usage=UNCOUNTED)


def overflow() -> LLMError:
    return LLMError(
        "API error 400: prompt is too long: 210000 tokens > 200000 maximum",
        provider="fake",
        status_code=400,
    )


class Summarising(FakeLLMClient):
    """Answers every summary request (one sent without tools) itself, whenever it comes."""

    def __init__(self, script: list[Any], handoff: str) -> None:
        super().__init__(script)
        self.handoff = handoff

    async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
        if not kwargs.get("tools"):
            self._script.insert(0, FakeLLMClient.reply(self.handoff, usage=UNCOUNTED))
        return await super().complete(messages, **kwargs)


def make(
    script: list[Any], *, handoff: str | None = None, **spec: Any
) -> tuple[Agent[Answer], FakeLLMClient]:
    client = FakeLLMClient(script) if handoff is None else Summarising(script, handoff)
    spec.setdefault("max_turns", 30)
    agent = Agent(
        AgentSpec(name="t", system_prompt="SYSTEM", **spec),
        client,
        ToolRegistry([big, huge], max_output_chars=4_000),
        Answer,
    )
    return agent, client


def all_text(messages: tuple[Message, ...]) -> str:
    return "\n".join(
        (m.text or "") + (m.tool_result.content if m.tool_result else "") for m in messages
    )


def results(messages: tuple[Message, ...]) -> list[ToolResult]:
    return [m.tool_result for m in messages if m.tool_result is not None]


def paired(messages: tuple[Message, ...]) -> bool:
    asked = [c.id for m in messages for c in m.tool_calls]
    return asked == [r.call_id for r in results(messages)]


def summaries(client: FakeLLMClient) -> list[int]:
    """Which requests asked for a summary: those are sent without tools."""
    return [i for i, r in enumerate(client.requests) if not r.tools]


async def test_tools_are_offered_in_a_stable_order() -> None:
    agent, client = make([call("a"), FakeLLMClient.reply("done")])

    await agent.run("go")

    names = [[t.name for t in r.tools] for r in client.requests]
    assert names[0] == ["util.big", "util.huge", "notes.write", "output.read"]
    assert names[0] == names[1]


async def test_a_long_run_keeps_its_plan_and_task_after_compaction() -> None:
    # Big narration that clearing tool results can't remove, so a summary is needed.
    chatty = [call(t, text=t.upper() * 6_000) for t in "abcdef"]
    script: list[Any] = [note("PLAN: fix the parser"), *chatty, FakeLLMClient.reply("done")]
    agent, client = make(script, handoff="HANDOFF: parser half done", max_context_tokens=8_000)

    result = await agent.run("TASK: the issue text")

    assert result.stop_reason == "final"
    asked = summaries(client)
    assert asked, "no summary call was made"
    after = client.requests[-1].messages
    assert [m.role for m in after[:2]] == ["system", "user"]
    assert after[0].text == "SYSTEM" and after[1].text == "TASK: the issue text"
    seen = all_text(after)
    assert "HANDOFF: parser half done" in seen and "PLAN: fix the parser" in seen
    assert paired(after)
    # The summariser was given the history as fenced data.
    transcript = client.requests[asked[0]].messages[-1].text or ""
    assert re.search(r"<history-[0-9a-f]{8}>", transcript) and "util.big" in transcript


async def test_notes_and_handoff_are_fenced_and_notes_are_pinned_once() -> None:
    script: list[Any] = [note("PLAN")]
    script += [call(t, text=t * 6_000) for t in "abcdefgh"]
    script += [FakeLLMClient.reply("done")]
    agent, client = make(script, handoff="HANDOFF", max_context_tokens=8_000)

    await agent.run("go")

    last = client.requests[-1].messages
    pinned = [m.text or "" for m in last if m.role == "user" and "<notes-" in (m.text or "")]
    assert len(pinned) == 1 and "PLAN" in pinned[0]


async def test_reported_usage_triggers_compaction() -> None:
    small = Usage(input_tokens=100, output_tokens=5)
    nearly_full = Usage(input_tokens=1_000, cache_read_tokens=90_000, output_tokens=5)
    script = [call(t, usage=small) for t in "abc"]
    script += [call("d", usage=nearly_full), FakeLLMClient.reply("done")]
    agent, client = make(script, max_context_tokens=100_000, max_total_tokens=1_000_000)

    await agent.run("go")

    assert "removed to save context" not in all_text(client.requests[3].messages)
    assert "removed to save context" in all_text(client.requests[4].messages)


async def test_summary_tokens_count_in_the_budget() -> None:
    script: list[Any] = [call(t, text=t * 6_000) for t in "ab"]
    handoff = FakeLLMClient.reply("H", usage=Usage(input_tokens=7_000, output_tokens=1))
    script += [handoff, FakeLLMClient.reply("done")]
    agent, client = make(script, max_context_tokens=5_000)

    result = await agent.run("go")

    assert summaries(client) == [2]
    assert result.usage.input_tokens == 10 + 7_000  # the last reply and the summary
    assert result.turns == 3  # a summary is not a turn


async def test_a_context_overflow_compacts_and_retries_once() -> None:
    script: list[Any] = [call(t, text=t * 2_000) for t in "abcd"]
    script += [overflow(), FakeLLMClient.reply("HANDOFF"), FakeLLMClient.reply("done")]
    agent, client = make(script)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert "HANDOFF" in all_text(client.requests[-1].messages)


async def test_a_second_overflow_in_a_row_ends_the_run() -> None:
    script: list[Any] = [call(t, text=t * 2_000) for t in "abcd"]
    script += [overflow(), FakeLLMClient.reply("HANDOFF"), overflow()]
    agent, client = make(script)

    result = await agent.run("go")

    assert result.stop_reason == "error" and "too long" in result.summary
    assert client.remaining == 0


def full(text: str = "half") -> LLMResponse:
    return FakeLLMClient.reply(text, stop_reason="context_window", usage=UNCOUNTED)


async def test_a_reply_cut_off_by_the_context_window_compacts_and_retries() -> None:
    script: list[Any] = [call(t, text=t * 2_000) for t in "abcd"]
    script += [full(), FakeLLMClient.reply("HANDOFF"), FakeLLMClient.reply("done")]
    agent, client = make(script)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert "HANDOFF" in all_text(client.requests[-1].messages)
    assert client.requests[-1].max_tokens == client.requests[0].max_tokens  # not enlarged


async def test_a_context_window_still_full_after_compacting_ends_the_run() -> None:
    script: list[Any] = [call(t, text=t * 2_000) for t in "abcd"]
    script += [full(), FakeLLMClient.reply("HANDOFF"), full()]
    agent, client = make(script)

    result = await agent.run("go")

    assert result.stop_reason == "error" and "context window" in result.summary
    assert client.remaining == 0


async def test_long_output_can_be_read_back_in_pages() -> None:
    first = FakeLLMClient.tool_call("util.huge", call_id="h", tag="x")
    seen: list[str] = []

    class Reading(FakeLLMClient):
        async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
            if len(self.requests) == 1:  # the id is only known from the clipped result
                found = re.search(r"output\.read id=(\w+)", results(tuple(messages))[0].content)
                assert found
                seen.append(found[1])
                self._script.insert(
                    0,
                    FakeLLMClient.tool_call("output.read", call_id="r", id=found[1], offset=4_000),
                )
            return await super().complete(messages, **kwargs)

    client = Reading([first, FakeLLMClient.reply("done")])
    registry = ToolRegistry([huge], max_output_chars=4_000)
    agent = Agent(AgentSpec(name="t", system_prompt="s"), client, registry, Answer)

    await agent.run("go")

    clipped_result, page = results(client.requests[-1].messages)
    assert seen and "MIDDLE-MARKER" not in clipped_result.content
    assert "MIDDLE-MARKER" in page.content and "continue with offset=" in page.content
    assert len(page.content) <= 4_000


def test_the_store_is_bounded_and_forgets_the_oldest() -> None:
    store = OutputStore(max_chars=1_000, max_entry_chars=600)

    first = store.put("a" * 500)
    second = store.put("b" * 500)
    third = store.put("c" * 5_000)

    assert store.get(first) is None
    assert store.get(second) is None or len(store.get(second) or "") == 500
    assert len(store.get(third) or "") <= 700
    assert sum(len(store.get(k) or "") for k in (first, second, third)) <= 1_000


def test_a_page_from_inside_a_fence_stays_fenced() -> None:
    store = OutputStore()
    key = store.put("<result-0123abcd>\n" + "z" * 300 + "\n</result-0123abcd>\nafter")

    page = store.page(key, offset=50, limit=100)

    assert page is not None
    assert page.startswith("<result-0123abcd>\n")
    assert page.index("z") < page.index("</result-0123abcd>")


async def test_notes_are_size_capped_and_redacted() -> None:
    script = [
        note("k" * (MAX_NOTES_CHARS + 1)),
        FakeLLMClient.reply("done"),
    ]
    agent, client = make(script)

    await agent.run("go")

    (refused,) = results(client.requests[-1].messages)
    assert refused.is_error and "at most 4000 characters" in refused.content


@pytest.mark.parametrize(
    "message",
    [
        "input length and `max_tokens` exceed context limit: 188240 + 21333 > 200000",
        "the request exceeds the available context size. try increasing it",
    ],
)
def test_other_wordings_of_an_overflow_are_recognised(message: str) -> None:
    assert is_overflow(LLMError(message, provider="fake", status_code=400))


async def test_a_summary_that_spends_the_budget_stops_the_run() -> None:
    script: list[Any] = [call(t, text=t * 6_000) for t in "ab"]
    script.append(FakeLLMClient.reply("H", usage=Usage(input_tokens=7_000, output_tokens=1)))
    agent, client = make(script, max_context_tokens=5_000, max_total_tokens=5_000)

    result = await agent.run("go")

    assert result.stop_reason == "budget"
    assert client.remaining == 0 and len(client.requests) == 3


async def test_a_summary_that_keeps_failing_is_not_asked_for_every_turn() -> None:
    chatty = [call(t, text=t * 6_000) for t in "abcdefgh"]
    agent, client = make(
        [*chatty, FakeLLMClient.reply("done")], handoff=" ", max_context_tokens=5_000
    )

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert len(summaries(client)) == 2
