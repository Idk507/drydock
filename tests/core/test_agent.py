"""Tests for drydock.core.agent, with the scripted fake model."""

from pathlib import Path
from typing import Any

import pytest

from drydock.core.agent import SUBMIT_TOOL, Agent, AgentSpec, Answer
from drydock.core.messages import FrozenModel, ToolCall, Usage
from drydock.core.tools import ToolRegistry, tool
from drydock.core.trace import Tracer, read_trace
from drydock.llm.client import LLMError, LLMResponse
from drydock.llm.fake import FakeLLMClient


class EchoArgs(FrozenModel):
    value: str


@tool("util.echo", "Repeat some text.")
async def echo(args: EchoArgs) -> str:
    return args.value


class Verdict(FrozenModel):
    file: str
    line: int


SPEC = AgentSpec(name="tester", system_prompt="Be brief.")


def make(
    script: list[LLMResponse | LLMError],
    output_type: type[FrozenModel] = Answer,
    spec: AgentSpec = SPEC,
    **kwargs: Any,
) -> tuple[Agent[Any], FakeLLMClient]:
    client = FakeLLMClient(script)
    return Agent(spec, client, ToolRegistry([echo]), output_type, **kwargs), client


async def test_a_plain_reply_is_the_answer() -> None:
    agent, client = make([FakeLLMClient.reply("42")])

    result = await agent.run("question")

    assert (result.stop_reason, result.turns) == ("final", 1)
    assert result.output == Answer(text="42")
    assert [m.role for m in client.requests[0].messages] == ["system", "user"]


async def test_tool_results_go_back_to_the_model() -> None:
    agent, client = make(
        [FakeLLMClient.tool_call("util.echo", value="hi"), FakeLLMClient.reply("done")]
    )

    result = await agent.run("go")

    last = client.requests[1].messages[-1]
    assert last.tool_result is not None and last.tool_result.content == "hi"
    assert result.turns == 2
    assert result.usage == Usage(input_tokens=20, output_tokens=10)


async def test_parallel_calls_keep_their_order() -> None:
    calls = [ToolCall(id=f"c{i}", name="util.echo", arguments={"value": str(i)}) for i in range(3)]
    agent, client = make([FakeLLMClient.tool_calls(*calls), FakeLLMClient.reply("ok")])

    await agent.run("go")

    results = [m.tool_result for m in client.requests[1].messages if m.role == "tool"]
    assert [r.call_id for r in results if r] == ["c0", "c1", "c2"]


async def test_typed_output_is_submitted_through_a_tool() -> None:
    agent, client = make(
        [
            FakeLLMClient.tool_call(SUBMIT_TOOL, call_id="a", file="x.py"),  # line missing
            FakeLLMClient.tool_call(SUBMIT_TOOL, call_id="b", file="x.py", line=3),
        ],
        Verdict,
    )

    result = await agent.run("where?")

    assert result.output == Verdict(file="x.py", line=3)
    assert SUBMIT_TOOL in [t.name for t in client.requests[0].tools]
    error = client.requests[1].messages[-1].tool_result
    assert error is not None and error.is_error and "line: Field required" in error.content


async def test_a_typed_agent_is_nudged_when_it_just_talks() -> None:
    agent, client = make(
        [
            FakeLLMClient.reply("It is x.py line 3"),
            FakeLLMClient.tool_call(SUBMIT_TOOL, file="x.py", line=3),
        ],
        Verdict,
    )

    result = await agent.run("where?")

    assert result.stop_reason == "final"
    assert SUBMIT_TOOL in (client.requests[1].messages[-1].text or "")


async def test_max_turns() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_turns=2)
    agent, client = make(
        [FakeLLMClient.tool_call("util.echo", call_id=f"c{i}", value="x") for i in range(2)],
        spec=spec,
    )

    result = await agent.run("loop")

    assert (result.stop_reason, result.turns, result.output) == ("max_turns", 2, None)
    assert client.remaining == 0


async def test_token_budget_stops_before_the_next_call() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_total_tokens=10)
    agent, client = make([FakeLLMClient.tool_call("util.echo", value="x")], spec=spec)

    result = await agent.run("go")

    assert result.stop_reason == "budget"
    assert len(client.requests) == 1


async def test_dollar_budget() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_usd=0.001)
    pricey = FakeLLMClient.tool_call(
        "util.echo", value="x", model="claude-opus-5-5", usage=Usage(output_tokens=10_000)
    )
    agent, _ = make([pricey], spec=spec)

    result = await agent.run("go")

    assert result.stop_reason == "budget"
    assert result.cost_usd > 0.001


async def test_a_refusal_is_an_error() -> None:
    agent, _ = make([FakeLLMClient.reply("partial", stop_reason="refusal")])

    result = await agent.run("go")

    assert result.stop_reason == "error"


async def test_a_cut_off_reply_is_dropped_and_asked_again_with_more_room() -> None:
    cut = FakeLLMClient.reply("half an ans", stop_reason="max_tokens")
    agent, client = make([cut, FakeLLMClient.reply("the answer")])

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert [request.max_tokens for request in client.requests] == [4096, 16_000]
    assert all("half an ans" not in (m.text or "") for m in client.requests[1].messages)


async def test_a_reply_cut_off_at_the_larger_limit_is_asked_once_to_be_brief() -> None:
    # A model that reasons can spend all 16000 tokens and say nothing.
    cut = FakeLLMClient.reply("thinking", stop_reason="max_tokens")
    agent, client = make([cut, cut, FakeLLMClient.reply("the answer")])

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert [request.max_tokens for request in client.requests] == [4096, 16_000, 16_000]
    assert "cut off" in (client.requests[2].messages[-1].text or "")
    assert client.requests[2].tools == client.requests[0].tools  # it may still read
    assert all(m.role != "assistant" for m in client.requests[2].messages)


async def test_retryable_errors_are_retried() -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    busy = LLMError("overloaded", provider="fake", retryable=True)
    agent, _ = make([busy, FakeLLMClient.reply("ok")], sleep=sleep)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert waits == [2.0]


async def test_a_permanent_error_ends_the_run() -> None:
    agent, _ = make([LLMError("bad key", provider="fake", status_code=401)])

    result = await agent.run("go")

    assert (result.stop_reason, result.turns) == ("error", 0)
    assert "bad key" in result.summary


def test_the_submit_name_is_reserved() -> None:
    @tool(SUBMIT_TOOL, "clash")
    async def clash(args: EchoArgs) -> str:
        return ""

    with pytest.raises(ValueError, match="reserved"):
        Agent(SPEC, FakeLLMClient([]), ToolRegistry([clash]), Answer)


async def test_the_run_is_traced(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "trace.jsonl")
    agent, _ = make(
        [FakeLLMClient.tool_call("util.echo", value="hi"), FakeLLMClient.reply("done")],
        tracer=tracer,
    )

    await agent.run("go")

    kinds = [e["kind"] for e in read_trace(tmp_path / "trace.jsonl")]
    assert kinds == ["agent_start", "llm_response", "tool_result", "llm_response", "agent_end"]


async def test_an_empty_reply_is_not_an_answer() -> None:
    blank = FakeLLMClient.reply("[no content returned; finish_reason=stop]").model_copy(
        update={"empty": True}
    )
    agent, client = make([blank, FakeLLMClient.reply("42")])

    result = await agent.run("q")

    assert result.output == Answer(text="42")
    assert len(client.requests) == 2


async def test_an_unexpected_client_error_is_a_result() -> None:
    class Broken:
        async def complete(self, *args: object, **kwargs: object) -> LLMResponse:
            raise KeyError("boom")

    agent: Agent[Answer] = Agent(SPEC, Broken(), ToolRegistry(), Answer)

    result = await agent.run("q")

    assert result.stop_reason == "error" and "KeyError" in result.summary


async def test_configured_secrets_are_removed_from_tool_results() -> None:
    class Args(FrozenModel):
        pass

    secret = "plain-looking-configured-value"  # secret-scan: allow

    @tool("leak", "returns a configured value")
    async def leak(args: Args) -> str:
        return f"key = {secret}"

    client = FakeLLMClient([FakeLLMClient.tool_call("leak"), FakeLLMClient.reply("done")])
    agent: Agent[Answer] = Agent(
        SPEC, client, ToolRegistry([leak]), Answer, tracer=Tracer(secrets=[secret])
    )

    await agent.run("q")

    assert secret not in client.requests[1].model_dump_json()


async def test_a_refused_larger_limit_is_lowered_until_it_fits() -> None:
    cut = FakeLLMClient.reply("half", stop_reason="max_tokens")
    full = LLMError("context too long", provider="fake", status_code=400)
    agent, client = make([cut, full, FakeLLMClient.reply("done")])

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert [request.max_tokens for request in client.requests] == [4096, 16_000, 10_048]


async def test_lowering_the_limit_gives_up_and_never_loops() -> None:
    cut = FakeLLMClient.reply("half", stop_reason="max_tokens")
    full = LLMError("context too long", provider="fake", status_code=400)
    agent, client = make([cut, *[full] * 10])

    result = await agent.run("go")

    assert result.stop_reason == "error" and "context too long" in result.summary
    assert len(client.requests) < 8

    agent, client = make([cut, full, *[cut] * 5])
    assert (await agent.run("go")).stop_reason == "output_limit"
    assert len(client.requests) == 6


BIG = AgentSpec(name="t", system_prompt="s", max_output_tokens=32_000, max_output_ceiling=64_000)


async def test_the_limit_doubles_up_to_the_ceiling_then_the_model_is_asked_to_be_brief() -> None:
    cut = FakeLLMClient.reply("thinking", stop_reason="max_tokens")
    agent, client = make([cut] * 5, spec=BIG)

    result = await agent.run("go")

    assert result.stop_reason == "output_limit" and "64000-token" in result.summary
    assert [r.max_tokens for r in client.requests] == [32_000, *[64_000] * 4]
    last = client.requests[-1].messages
    assert [m.role for m in last] == ["system", "user", "user"]  # one nudge, not a pile
    assert "shorter" in (last[-1].text or "") and "tool" in (last[-1].text or "")


async def test_a_good_reply_gives_the_cut_off_retries_back() -> None:
    cut = FakeLLMClient.reply("thinking", stop_reason="max_tokens")
    work = FakeLLMClient.tool_call("util.echo", value="x")
    agent, _ = make([cut, cut, cut, work, cut, cut, FakeLLMClient.reply("done")], spec=BIG)

    assert (await agent.run("go")).stop_reason == "final"


@pytest.mark.parametrize("status", [400, 422])
async def test_a_provider_that_refuses_a_large_limit_gets_a_smaller_one(status: int) -> None:
    no = LLMError("max_tokens must be at most 8192", provider="fake", status_code=status)
    cut = FakeLLMClient.reply("half", stop_reason="max_tokens")
    agent, client = make([no, no, cut, cut, FakeLLMClient.reply("done")], spec=BIG)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    # Having been refused, it does not grow back.
    assert [r.max_tokens for r in client.requests] == [32_000, 16_000, *[8_000] * 3]


async def test_a_refusal_naming_max_tokens_does_not_loop() -> None:
    no = LLMError("bad max_tokens", provider="fake", status_code=400)
    agent, client = make([no] * 10, spec=BIG)

    assert (await agent.run("go")).stop_reason == "error"
    assert [r.max_tokens for r in client.requests] == [32_000, 16_000, 8_000, 4096]


@pytest.mark.parametrize("output_type", [Answer, Verdict])
async def test_cut_off_replies_that_use_up_the_turns_end_as_output_limit(
    output_type: type[FrozenModel],
) -> None:
    cut = FakeLLMClient.reply("thinking", stop_reason="max_tokens")
    spec = SPEC.model_copy(update={"max_turns": 2})
    agent, _ = make([cut] * 3, output_type, spec=spec)

    result = await agent.run("go")

    assert result.stop_reason == "output_limit"


async def test_a_reply_is_given_no_more_room_than_the_token_budget_has() -> None:
    used = Usage(input_tokens=0, output_tokens=30_000)
    cut = FakeLLMClient.reply("half", stop_reason="max_tokens", usage=used)
    spec = BIG.model_copy(update={"max_total_tokens": 50_000})
    agent, client = make([cut, FakeLLMClient.reply("done")], spec=spec)

    await agent.run("go")

    assert [r.max_tokens for r in client.requests] == [32_000, 20_000]


async def test_a_reply_is_given_no_more_room_than_the_money_left_buys() -> None:
    work = FakeLLMClient.tool_call(
        "util.echo",
        value="x",
        model="claude-sonnet-5-5",  # $10 per million output tokens
        usage=Usage(input_tokens=0, output_tokens=100_000),
    )
    spec = BIG.model_copy(update={"max_usd": 1.25})
    agent, client = make([work, FakeLLMClient.reply("done")], spec=spec)

    await agent.run("go")

    assert [r.max_tokens for r in client.requests] == [32_000, 25_000]


async def test_a_nearly_spent_budget_still_leaves_a_usable_reply() -> None:
    work = FakeLLMClient.tool_call(
        "util.echo", value="x", usage=Usage(input_tokens=0, output_tokens=49_000)
    )
    spec = BIG.model_copy(update={"max_total_tokens": 50_000})
    agent, client = make([work, FakeLLMClient.reply("done")], spec=spec)

    await agent.run("go")

    assert client.requests[-1].max_tokens == 4096


async def test_the_model_is_told_when_its_last_reply_has_come() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_turns=2)
    agent, client = make(
        [
            FakeLLMClient.tool_call("nothing"),
            FakeLLMClient.tool_call("submit_result", file="a", line=1),
        ],
        spec=spec,
        output_type=Verdict,
    )

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert "last reply" not in str(client.requests[0].messages)
    assert "last reply" in (client.requests[1].messages[-1].text or "")
    assert [t.name for t in client.requests[1].tools] == ["submit_result"]


async def test_a_plain_answer_agent_is_told_too() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_turns=2)
    agent, client = make(
        [FakeLLMClient.tool_call("nothing"), FakeLLMClient.reply("done")], spec=spec
    )

    assert (await agent.run("go")).stop_reason == "final"
    assert "last reply" in (client.requests[1].messages[-1].text or "")


async def test_a_single_turn_agent_gets_the_last_reply_handling() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_turns=1)
    agent, client = make(
        [FakeLLMClient.tool_call("submit_result", file="a", line=1)],
        spec=spec,
        output_type=Verdict,
    )

    assert (await agent.run("go")).stop_reason == "final"
    assert [t.name for t in client.requests[0].tools] == ["submit_result"]


async def test_a_tool_call_on_the_last_reply_gets_one_more_chance_to_submit() -> None:
    # Seen in a live eval: told to submit, the model searched again, and everything was lost.
    spec = AgentSpec(name="t", system_prompt="s", max_turns=1)
    agent, client = make(
        [
            FakeLLMClient.tool_call("util__echo", value="x"),
            FakeLLMClient.tool_call(SUBMIT_TOOL, file="a", line=1),
        ],
        Verdict,
        spec,
    )

    result = await agent.run("go")

    assert (result.stop_reason, result.turns) == ("final", 2)
    refused = client.requests[1].messages[-2].tool_result
    assert refused is not None and refused.is_error
    assert SUBMIT_TOOL in refused.content and "Available tools" not in refused.content
    assert [t.name for t in client.requests[1].tools] == [SUBMIT_TOOL]


async def test_the_extra_chance_is_given_only_once() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_turns=1)
    again = [FakeLLMClient.tool_call("util.echo", call_id=f"c{i}", value="x") for i in range(2)]
    agent, client = make(list(again), Verdict, spec)

    result = await agent.run("go")

    assert (result.stop_reason, result.turns) == ("max_turns", 2)
    # A tool that is no longer offered is not run either.
    refused = client.requests[1].messages[-2].tool_result
    assert refused is not None and refused.is_error


async def test_a_repeated_call_is_pointed_out() -> None:
    agent, client = make(
        [
            FakeLLMClient.tool_call("util.echo", call_id="a", value="x"),
            FakeLLMClient.tool_call("util.echo", call_id="b", value="x"),
            FakeLLMClient.tool_call("util.echo", call_id="c", value="y"),
            FakeLLMClient.reply("done"),
        ]
    )

    await agent.run("go")

    first, second, third = (
        m.tool_result.content for m in client.requests[3].messages if m.tool_result
    )
    assert (first, third) == ("x", "y")
    assert second.startswith("x\n") and "same call" in second


async def test_only_the_last_reply_is_forced_to_submit() -> None:
    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call("util.echo", value="a"),
            FakeLLMClient.tool_call(SUBMIT_TOOL, file="a.py", line=1),
        ]
    )
    spec = AgentSpec(name="a", system_prompt="s", max_turns=2)

    await Agent(spec, client, ToolRegistry([echo]), Verdict).run("task")

    assert [r.require_tool for r in client.requests] == [None, SUBMIT_TOOL]


def spent(input_tokens: int = 0, cache_read: int = 0) -> LLMResponse:
    reply = FakeLLMClient.tool_call("util.echo", value="x")
    usage = Usage(input_tokens=input_tokens, cache_read_tokens=cache_read)
    return reply.model_copy(update={"usage": usage})


async def test_cache_reads_count_a_tenth_toward_the_token_budget() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_total_tokens=1000)
    agent, _ = make([spent(100, 5000), FakeLLMClient.reply("done")], spec=spec)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert result.usage.cache_read_tokens >= 5000  # reported as it was


async def test_the_model_is_warned_once_near_its_token_budget() -> None:
    spec = AgentSpec(name="t", system_prompt="s", max_total_tokens=1000)
    agent, client = make([spent(850), spent(10), FakeLLMClient.reply("done")], spec=spec)

    result = await agent.run("go")

    assert result.stop_reason == "final"
    assert not [m for m in client.requests[0].messages if "token budget" in (m.text or "")]
    warned = [m for m in client.requests[2].messages if "token budget" in (m.text or "")]
    assert len(warned) == 1
