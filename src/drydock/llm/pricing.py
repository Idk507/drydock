"""What model calls cost: a price table and a ledger that adds calls up.

Prices are USD per million tokens, copied from Anthropic's pricing page
(https://platform.claude.com/docs/en/about-claude/pricing) on 2026-12-09. They change, so
check that page before trusting a number. Models not in the table (OpenAI, Hugging Face,
local servers...) have no price here: they are reported as unpriced, never guessed at.
Pass your own `prices` for them.

Known gap: a cost is counted from the reply we received. If an SDK retry followed a lost
connection and the provider had already billed the first attempt, that usage is invisible to
us, so the real bill can be slightly higher than the ledger. Plan budgets with some margin.
"""

import re
from collections.abc import Mapping

from pydantic import NonNegativeFloat

from drydock.core.messages import FrozenModel, Usage
from drydock.llm.client import LLMResponse

PRICES_AS_OF = "2026-12-09"


class ModelPrice(FrozenModel):
    """USD per million tokens."""

    # Never negative: a bad price must not make recorded spend go down.
    input: NonNegativeFloat
    output: NonNegativeFloat
    cache_read: NonNegativeFloat
    cache_write: NonNegativeFloat  # the 5-minute cache write, which the Anthropic client uses
    # Claude Haiku 5.5 costs more for a prompt over 100K tokens; the whole request is repriced.
    long_prompt: "ModelPrice | None" = None


_LONG_PROMPT_TOKENS = 100_000

PRICES: Mapping[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        cache_write=0.125,
        long_prompt=ModelPrice(input=0.50, output=2.50, cache_read=0.05, cache_write=0.625),
    ),
    "claude-sonnet-5-5": ModelPrice(input=2, output=10, cache_read=0.10, cache_write=2.50),
    "claude-sonnet-5": ModelPrice(input=2, output=10, cache_read=0.20, cache_write=2.50),
    "claude-opus-5-5": ModelPrice(input=4, output=20, cache_read=0.20, cache_write=5),
    "claude-opus-5": ModelPrice(input=5, output=25, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-8": ModelPrice(input=5, output=25, cache_read=0.50, cache_write=6.25),
    "claude-fable-5-2": ModelPrice(input=8, output=40, cache_read=0.20, cache_write=10),
    "claude-fable-5-1": ModelPrice(input=10, output=50, cache_read=0.25, cache_write=12.50),
    "claude-fable-5": ModelPrice(input=10, output=50, cache_read=1, cache_write=12.50),
}

_DATE_SUFFIX = re.compile(r"-\d{8}$")  # "claude-opus-5-5-20260401" is the same model


def find_price(model: str, prices: Mapping[str, ModelPrice] = PRICES) -> ModelPrice | None:
    """The price of `model`, or None if it isn't in the table."""
    return prices.get(model) or prices.get(_DATE_SUFFIX.sub("", model))


def cost_usd(model: str, usage: Usage, prices: Mapping[str, ModelPrice] = PRICES) -> float | None:
    """What one call cost, or None if the model has no price."""
    price = find_price(model, prices)
    if price is None:
        return None
    # The prompt's length counts cached tokens too.
    prompt_tokens = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    if price.long_prompt is not None and prompt_tokens > _LONG_PROMPT_TOKENS:
        price = price.long_prompt
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000


class CostLedger:
    """Adds up the cost and tokens of many calls, e.g. one agent run.

    An agent calls `record()` after every model reply; the loop's budget check reads
    `total_usd`. Calls to unpriced models still count toward `usage` and are listed in
    `unpriced_models`, so a total that leaves them out is never mistaken for the full cost.
    """

    def __init__(self, prices: Mapping[str, ModelPrice] = PRICES) -> None:
        self._prices = prices
        self._total_usd = 0.0
        self._usage = Usage()
        self._by_model: dict[str, float] = {}
        self._unpriced: set[str] = set()

    def record(self, model: str, usage: Usage) -> float:
        """Add one call. Returns its cost (0.0 if the model is unpriced)."""
        self._usage += usage
        cost = cost_usd(model, usage, self._prices)
        if cost is None:
            self._unpriced.add(model)
            return 0.0
        self._total_usd += cost
        self._by_model[model] = self._by_model.get(model, 0.0) + cost
        return cost

    def record_response(self, response: LLMResponse) -> float:
        """Add a reply and every other attempt made for it (e.g. a declined fallback attempt).

        Returns the total cost of all of them. Prefer this to `record()` for client replies.
        """
        cost = self.record(response.model, response.usage)
        for attempt in response.other_attempts:
            cost += self.record(attempt.model, attempt.usage)
        return cost

    def output_tokens_for(self, model: str, usd: float) -> int | None:
        """How much output `usd` buys, at the dearest rate. None if that isn't limited."""
        price = find_price(model, self._prices)
        if price is None:
            return None
        rate = max(price.output, price.long_prompt.output if price.long_prompt else 0.0)
        return int(max(usd, 0.0) * 1_000_000 / rate) if rate else None

    @property
    def total_usd(self) -> float:
        return self._total_usd

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def by_model(self) -> dict[str, float]:
        """Cost per model id (a copy)."""
        return dict(self._by_model)

    @property
    def unpriced_models(self) -> frozenset[str]:
        """Models used that have no price, so `total_usd` leaves them out."""
        return frozenset(self._unpriced)


def cost_text(usd: float, unpriced: bool) -> str:
    """For people. A call with no known price is never shown as free."""
    if not unpriced:
        return f"${usd:.4f}"
    return f"over ${usd:.4f} (some calls unpriced)" if usd else "unknown"
