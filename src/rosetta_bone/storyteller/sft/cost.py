"""Token & dollar accounting from Anthropic usage objects.

PRICE_TABLE is list price per million tokens in USD, from
https://platform.claude.com/docs/en/about-claude/pricing (checked
2026-12-09). Update it when Anthropic changes prices. `cache_creation`
is the 5-minute write price (1.25x input); a 1-hour write is 2x input.
The Batch API halves every line, and the discount stacks with caching:
apply it with batch=True.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


def _row(inp: float, out: float, cache_read: float) -> dict[str, float]:
    return {"input": inp, "output": out, "cache_read": cache_read,
            "cache_creation": inp * 1.25}


PRICE_TABLE: dict[str, dict[str, float]] = {
    "claude-fable-5-2": _row(8.0, 40.0, 0.20),
    "claude-opus-5-5": _row(4.0, 20.0, 0.20),
    "claude-opus-5": _row(5.0, 25.0, 0.50),
    "claude-opus-4-8": _row(5.0, 25.0, 0.50),
    "claude-opus-4-7": _row(5.0, 25.0, 0.50),
    "claude-sonnet-5-5": _row(2.0, 10.0, 0.10),
    "claude-sonnet-5": _row(2.0, 10.0, 0.20),
    "claude-sonnet-4-6": _row(3.0, 15.0, 0.30),
    "claude-haiku-5-5": _row(0.10, 0.50, 0.01),
}

BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


def estimate_cost_usd(u: Usage, *, model: str, batch: bool = False) -> float:
    rates = PRICE_TABLE[model]
    cost = (
        u.input_tokens * rates["input"]
        + u.output_tokens * rates["output"]
        + u.cache_read_input_tokens * rates["cache_read"]
        + u.cache_creation_input_tokens * rates["cache_creation"]
    ) / 1_000_000
    return cost * (BATCH_DISCOUNT if batch else 1.0)


def sum_usage(items: Iterable[Usage]) -> Usage:
    inp = out = cr = cc = 0
    for u in items:
        inp += u.input_tokens
        out += u.output_tokens
        cr += u.cache_read_input_tokens
        cc += u.cache_creation_input_tokens
    return Usage(inp, out, cr, cc)
