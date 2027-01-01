"""Tests for drydock.llm.pricing. Expected figures are worked out by hand from the price table."""

import pytest
from pydantic import ValidationError

from drydock.config import Settings
from drydock.core.agent import AgentSpec, Answer
from drydock.core.messages import Message, Usage
from drydock.core.subagent import MeteredSpawner
from drydock.core.tools import ToolRegistry
from drydock.llm.client import AttemptUsage, LLMResponse
from drydock.llm.factory import create_client
from drydock.llm.fake import FAKE_MODEL, FakeLLMClient
from drydock.llm.pricing import (
    PRICES,
    CostLedger,
    ModelPrice,
    cost_usd,
    find_price,
    prices_of,
)

MILLION = 1_000_000


def test_every_kind_of_token_is_priced() -> None:
    usage = Usage(
        input_tokens=MILLION,
        output_tokens=MILLION,
        cache_read_tokens=MILLION,
        cache_write_tokens=MILLION,
    )

    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(4 + 20 + 0.20 + 5)


def test_a_small_haiku_call() -> None:
    usage = Usage(input_tokens=10_000, output_tokens=2_000)

    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.001 + 0.001)


def test_haiku_is_repriced_for_a_prompt_over_100k_tokens() -> None:
    long_call = Usage(input_tokens=150_000, output_tokens=1_000)

    assert cost_usd("claude-haiku-5-5", long_call) == pytest.approx(0.075 + 0.0025)


def test_cached_tokens_count_toward_the_haiku_threshold() -> None:
    # 50k + 60k = 110k prompt tokens: the whole call is at the long-prompt rates.
    usage = Usage(input_tokens=50_000, cache_read_tokens=60_000)

    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.025 + 0.003)


def test_exactly_100k_is_not_over_the_threshold() -> None:
    usage = Usage(input_tokens=100_000)

    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.01)


def test_a_dated_model_id_finds_its_price() -> None:
    assert find_price("claude-opus-5-5-20260401") is PRICES["claude-opus-5-5"]


def test_unknown_models_have_no_price() -> None:
    assert find_price("gpt-5") is None
    assert cost_usd("gpt-5", Usage(input_tokens=5)) is None


def test_you_can_supply_prices_for_other_models() -> None:
    mine = {"my-model": ModelPrice(input=1, output=2, cache_read=0.5, cache_write=1)}

    assert cost_usd("my-model", Usage(input_tokens=MILLION), mine) == pytest.approx(1)


def test_the_ledger_adds_calls_up() -> None:
    ledger = CostLedger()

    first = ledger.record("claude-haiku-5-5", Usage(input_tokens=10_000, output_tokens=2_000))
    ledger.record("claude-opus-5-5", Usage(input_tokens=MILLION))
    ledger.record("claude-haiku-5-5", Usage(output_tokens=2_000))

    assert first == pytest.approx(0.002)
    assert ledger.total_usd == pytest.approx(0.002 + 4 + 0.001)
    assert ledger.by_model == pytest.approx({"claude-haiku-5-5": 0.003, "claude-opus-5-5": 4})
    assert ledger.usage == Usage(input_tokens=MILLION + 10_000, output_tokens=4_000)
    assert ledger.unpriced_models == frozenset()


def test_unpriced_calls_are_counted_but_flagged() -> None:
    ledger = CostLedger()

    cost = ledger.record("some-local-model", Usage(input_tokens=500, output_tokens=50))

    assert cost == 0.0
    assert ledger.total_usd == 0.0
    assert ledger.usage.input_tokens == 500  # tokens still add up
    assert ledger.unpriced_models == {"some-local-model"}


def test_by_model_is_a_copy() -> None:
    ledger = CostLedger()
    ledger.record("claude-haiku-5-5", Usage(input_tokens=1))

    ledger.by_model["claude-haiku-5-5"] = 99.0

    assert ledger.by_model["claude-haiku-5-5"] < 1


def test_negative_prices_are_rejected() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        ModelPrice(input=-1, output=1, cache_read=0, cache_write=0)


def test_record_response_counts_every_attempt() -> None:
    ledger = CostLedger()
    answered = LLMResponse(
        message=Message(role="assistant", text="ok"),
        stop_reason="end_turn",
        usage=Usage(input_tokens=1000, output_tokens=100),
        model="claude-opus-5-5",
        other_attempts=(
            AttemptUsage(model="claude-sonnet-5-5", usage=Usage(input_tokens=500, output_tokens=5)),
        ),
    )

    total = ledger.record_response(answered)

    assert total == pytest.approx(
        cost_usd("claude-opus-5-5", answered.usage)
        + cost_usd("claude-sonnet-5-5", answered.other_attempts[0].usage)
    )
    assert ledger.usage.input_tokens == 1500
    assert set(ledger.by_model) == {"claude-opus-5-5", "claude-sonnet-5-5"}


def test_prices_from_settings_reach_the_ledger_of_a_client() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:1/v1",
        model_fast="a",
        model_standard="a",
        model_strong="a",
        model_prices={"mine": {"input": 1, "output": 2, "cache_read": 0.5}},
    )
    prices = prices_of(create_client(settings))
    usage = Usage(input_tokens=MILLION, output_tokens=MILLION, cache_write_tokens=MILLION)

    # A cache write costs as input unless a price for it is given.
    assert CostLedger(prices).record("mine", usage) == pytest.approx(1 + 2 + 1)
    assert prices["claude-opus-5-5"] is PRICES["claude-opus-5-5"]
    assert cost_usd("other", usage, prices) is None


def test_the_users_price_replaces_a_built_in_one() -> None:
    client = FakeLLMClient([])
    client.prices = {"claude-opus-5-5": ModelPrice(input=1, output=1, cache_read=0, cache_write=0)}

    assert cost_usd("claude-opus-5-5", Usage(input_tokens=MILLION), prices_of(client)) == 1
    assert prices_of(FakeLLMClient([])) == PRICES


async def test_a_spawned_agent_is_priced_by_the_clients_prices() -> None:
    reply = FakeLLMClient.reply("done").model_copy(update={"usage": Usage(input_tokens=MILLION)})
    client = FakeLLMClient([reply])
    client.prices = {FAKE_MODEL: ModelPrice(input=3, output=0, cache_read=0, cache_write=0)}
    spawner = MeteredSpawner(client)
    spec = AgentSpec(name="a", system_prompt="s", max_total_tokens=2 * MILLION, max_usd=10)

    result = await spawner.spawn(spec, "t", tools=ToolRegistry(), output_type=Answer)

    assert (result.cost_usd, result.unpriced, spawner.cost_usd) == (3, False, 3)


@pytest.mark.parametrize(
    "price",
    [
        {"input": 1, "output": 2},
        {"input": -1, "output": 2, "cache_read": 0},
        {"input": float("inf"), "output": 2, "cache_read": 0},
        {"input": 1, "output": 2, "cache_read": 0, "cache_reed": 1},
    ],
)
def test_a_bad_price_is_refused(price: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_prices={"m": price})


def test_prices_are_read_as_json_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    text = '{"m": {"input": 1, "output": 2, "cache_read": 3}}'
    monkeypatch.setenv("DRYDOCK_MODEL_PRICES", text)

    assert Settings(_env_file=None).model_prices["m"].cache_read == 3
