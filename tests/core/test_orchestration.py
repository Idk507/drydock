"""Tests for drydock.core.subagent, fanout and blackboard."""

import asyncio
from pathlib import Path

import pytest

from drydock.core.agent import AgentSpec, Answer
from drydock.core.blackboard import Blackboard
from drydock.core.fanout import fan_out, fan_out_reduce
from drydock.core.messages import FrozenModel, Usage
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer, read_trace
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient

SPEC = AgentSpec(name="child", system_prompt="s")


async def test_each_spawn_starts_with_a_fresh_context() -> None:
    client = FakeLLMClient([FakeLLMClient.reply("a"), FakeLLMClient.reply("b")])
    spawner = Spawner(client)

    first = await spawner.spawn(SPEC, "one", tools=ToolRegistry(), output_type=Answer)
    second = await spawner.spawn(SPEC, "two", tools=ToolRegistry(), output_type=Answer)

    assert (first.summary, second.summary) == ("a", "b")
    assert [m.text for m in client.requests[1].messages] == ["s", "two"]


async def test_outcomes_keep_task_order_and_respect_the_limit() -> None:
    running = peak = 0

    async def work(n: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01 * (3 - n % 3))
        running -= 1
        return n * 10

    outcomes = await fan_out(work, range(6), max_parallel=2)

    assert [o.value for o in outcomes] == [0, 10, 20, 30, 40, 50]
    assert peak == 2


async def test_one_failure_does_not_stop_the_others() -> None:
    async def work(n: int) -> int:
        if n == 1:
            raise RuntimeError("nope")
        return n

    outcomes = await fan_out(work, [0, 1, 2], max_parallel=3)

    assert [o.ok for o in outcomes] == [True, False, True]
    assert outcomes[1].error == "RuntimeError: nope"
    assert await fan_out_reduce(work, [0, 1, 2], sum, max_parallel=3) == 2


async def test_the_first_winner_cancels_the_rest() -> None:
    finished: list[int] = []

    async def work(n: int) -> int:
        await asyncio.sleep(0.01 if n == 1 else 5)
        finished.append(n)
        return n

    outcomes = await asyncio.wait_for(
        fan_out(work, [0, 1, 2, 3], max_parallel=2, stop_when=lambda value: value == 1), 3
    )

    assert finished == [1]
    assert [o.cancelled for o in outcomes] == [True, False, True, True]


async def test_cancelling_the_caller_cancels_the_children() -> None:
    cancelled: list[int] = []

    async def work(n: int) -> int:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(n)
            raise
        return n

    parent = asyncio.create_task(fan_out(work, [1, 2], max_parallel=2))
    await asyncio.sleep(0.02)
    parent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent

    assert sorted(cancelled) == [1, 2]


async def test_limit_must_be_positive() -> None:
    with pytest.raises(ValueError):
        await fan_out(asyncio.sleep, [0], max_parallel=0)


class Triage(FrozenModel):
    kind: str
    files: tuple[str, ...] = ()


def test_blackboard_saves_and_resumes(tmp_path: Path) -> None:
    board = Blackboard.open(tmp_path, "r1")
    board.put("triage", Triage(kind="bug", files=("a.py",)))
    board.advance("TRIAGED")

    resumed = Blackboard.open(tmp_path, "r1")

    assert resumed.stage == "TRIAGED"
    assert resumed.get("triage", Triage) == Triage(kind="bug", files=("a.py",))
    assert resumed.get("missing", Triage) is None
    assert not resumed.finished
    assert not list(tmp_path.glob("r1/*.tmp"))


def test_blackboard_waits_for_a_reader_to_let_go_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = Blackboard.open(tmp_path, "r3")
    replace, refusals = Path.replace, [PermissionError(), PermissionError()]

    def busy(self: Path, target: Path) -> Path:
        if refusals:
            raise refusals.pop()  # what Windows does while another program reads `target`
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    board.advance("TRIAGED")

    assert not refusals and Blackboard.open(tmp_path, "r3").stage == "TRIAGED"


def test_blackboard_refuses_skipping_stages(tmp_path: Path) -> None:
    board = Blackboard.open(tmp_path, "r2")

    with pytest.raises(ValueError, match="INTAKE to FIXING"):
        board.advance("FIXING")

    board.advance("NEEDS_INFO")
    assert board.finished
    with pytest.raises(ValueError, match="run is over"):
        board.advance("TRIAGED")


async def test_the_reducer_keeps_successful_none_results() -> None:
    async def work(n: int) -> int | None:
        return n or None

    assert await fan_out_reduce(work, [0, 1], len, max_parallel=2) == 2


async def test_a_spent_run_starts_no_more_agents() -> None:
    client = FakeLLMClient([])
    spawner = MeteredSpawner(client, max_usd=1.0, spent=[(1.0, False)])

    result = await spawner.spawn(SPEC, "task", tools=ToolRegistry(), output_type=Triage)

    assert result.stop_reason == "budget"
    assert "$1.00 is spent" in result.summary
    assert client.requests == []


async def test_a_run_out_of_time_starts_no_more_agents() -> None:
    client = FakeLLMClient([])
    spawner = MeteredSpawner(client, max_seconds=0.0)

    result = await spawner.spawn(SPEC, "task", tools=ToolRegistry(), output_type=Triage)

    assert result.stop_reason == "budget"
    assert client.requests == []


async def test_an_agent_still_running_at_the_deadline_is_cancelled() -> None:
    class Stuck(FakeLLMClient):
        async def complete(self, *args: object, **kwargs: object) -> LLMResponse:
            await asyncio.sleep(60)
            raise AssertionError("not reached")

    spawner = MeteredSpawner(Stuck([]), max_seconds=0.05)

    result = await spawner.spawn(SPEC, "task", tools=ToolRegistry(), output_type=Answer)

    assert result.stop_reason == "budget"
    assert spawner.spent == [(0.0, True)]  # the cancelled call may be billed


async def test_an_unpriced_model_is_still_bounded_by_tokens() -> None:
    reply = FakeLLMClient.reply("ok", model="nobody-knows-this")
    client = FakeLLMClient([reply, reply])
    spawner = MeteredSpawner(client, max_tokens=10)  # one reply uses 15

    first = await spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer)
    second = await spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer)

    assert (first.stop_reason, first.cost_usd) == ("final", 0.0)
    assert second.stop_reason == "budget" and "tokens" in second.summary
    assert len(client.requests) == 1


async def test_children_running_side_by_side_share_the_token_limit() -> None:
    client = FakeLLMClient([FakeLLMClient.reply("ok")])
    spawner = MeteredSpawner(client, max_tokens=10)

    first, second = await asyncio.gather(
        *(spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer) for _ in range(2))
    )

    assert (first.stop_reason, second.stop_reason) == ("final", "budget")
    assert spawner.reserved == []


async def test_one_agent_does_not_reserve_everything_that_is_left() -> None:
    client = FakeLLMClient([FakeLLMClient.reply("a"), FakeLLMClient.reply("b")])
    spawner = MeteredSpawner(client, max_tokens=400_000)

    results = await asyncio.gather(
        *(spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer) for _ in range(2))
    )

    assert [r.stop_reason for r in results] == ["final", "final"]


async def test_a_child_that_is_refused_is_traced(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "trace.jsonl")
    spawner = MeteredSpawner(FakeLLMClient([]), tracer, max_tokens=10, used_tokens=[10])

    await spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer)

    (event,) = read_trace(tmp_path / "trace.jsonl")
    assert (event["kind"], event["agent"]) == ("agent_refused", "child")
    assert "tokens" in event["reason"]


async def test_four_children_all_start_late_in_a_long_run() -> None:
    # The live eval's fourth reviewer was refused after 134k of 1M tokens.
    client = FakeLLMClient([FakeLLMClient.reply("ok") for _ in range(4)])
    spawner = MeteredSpawner(client, max_tokens=1_000_000, used_tokens=[350_000])

    results = await asyncio.gather(
        *(spawner.spawn(SPEC, "go", tools=ToolRegistry(), output_type=Answer) for _ in range(4))
    )

    assert [r.stop_reason for r in results] == ["final"] * 4


async def test_a_failed_model_call_leaves_the_cost_marked_unknown() -> None:
    class Broken:
        async def complete(self, *args: object, **kwargs: object) -> LLMResponse:
            raise RuntimeError("billed, then lost")

    spawner = MeteredSpawner(Broken())
    spec = AgentSpec(name="a", system_prompt="s")

    result = await spawner.spawn(spec, "t", tools=ToolRegistry(), output_type=Answer)

    assert result.stop_reason == "error" and spawner.unpriced


async def test_cache_reads_count_a_tenth_toward_the_run_budget() -> None:
    usage = Usage(input_tokens=10, cache_read_tokens=1000)
    reply = FakeLLMClient.reply("ok").model_copy(update={"usage": usage})
    spawner = MeteredSpawner(FakeLLMClient([reply]), max_tokens=1_000_000)

    result = await spawner.spawn(
        AgentSpec(name="t", system_prompt="s"), "go", tools=ToolRegistry(), output_type=Answer
    )

    assert spawner.used_tokens == [110]
    assert result.usage.cache_read_tokens == 1000
