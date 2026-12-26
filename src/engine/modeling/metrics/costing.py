"""Centralized cost estimation using configurable per-token pricing.

This is estimated_cost — NOT provider-reported cost. TBKY OpenClaw logs may
have usage.cost.* = 0 (TBKY API does not write real billing data into
OpenClaw logs). Cost estimation always uses the four-component token formula
with configured per-1M-token prices, independent of raw usage.cost values.

Default prices are manual fallback estimates in CNY — they are NOT official
TBKY platform rates. Update pricing constants when official rate cards are
available.
"""

from __future__ import annotations

from typing import Protocol

from src.engine.platform.schemas.metrics import CostEstimate, TokenTotals

# Default pricing in CNY per 1M tokens for legacy/OpenClaw estimates.
DEFAULT_INPUT_PRICE_PER_1M: float = 2.0
DEFAULT_CACHE_READ_PRICE_PER_1M: float = 2.0
DEFAULT_CACHE_WRITE_PRICE_PER_1M: float = 2.5
DEFAULT_OUTPUT_PRICE_PER_1M: float = 12.0
PRICING_VERSION = "fallback_manual_cny_v1"

# DeepSeek official API pricing, CNY per 1M tokens.
# Source: https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
# Research context: token-optimization literature survey.
# deepseek-chat and deepseek-reasoner are compatibility aliases for
# deepseek-v4-flash until their scheduled deprecation.
DEEPSEEK_FLASH_CACHE_HIT_PRICE_PER_1M: float = 0.02
DEEPSEEK_FLASH_CACHE_MISS_PRICE_PER_1M: float = 1.0
DEEPSEEK_FLASH_OUTPUT_PRICE_PER_1M: float = 2.0
DEEPSEEK_FLASH_PRICING_VERSION = "deepseek_v4_flash_official_2026_06"

DEEPSEEK_PRO_CACHE_HIT_PRICE_PER_1M: float = 0.025
DEEPSEEK_PRO_CACHE_MISS_PRICE_PER_1M: float = 3.0
DEEPSEEK_PRO_OUTPUT_PRICE_PER_1M: float = 6.0
DEEPSEEK_PRO_PRICING_VERSION = "deepseek_v4_pro_official_2026_06"
CURRENCY: str = "CNY"
PRICING_SOURCE_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"


class _TokenLike(Protocol):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int


def estimate_cost_amount(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    *,
    input_price: float = DEFAULT_INPUT_PRICE_PER_1M,
    cache_read_price: float = DEFAULT_CACHE_READ_PRICE_PER_1M,
    cache_write_price: float = DEFAULT_CACHE_WRITE_PRICE_PER_1M,
    output_price: float = DEFAULT_OUTPUT_PRICE_PER_1M,
) -> float:
    """Compute estimated cost from token counts and per-1M-token pricing."""
    return (
        input_tokens * input_price
        + output_tokens * output_price
        + cache_read_tokens * cache_read_price
        + cache_write_tokens * cache_write_price
    ) / 1_000_000.0


def estimate_deepseek_cost_amount(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    *,
    cache_hit_price: float,
    cache_miss_price: float,
    output_price: float,
) -> float:
    """Compute DeepSeek API cost from token components and official pricing.

    DeepSeek distinguishes cache-hit input from cache-miss input. Claude Code
    OTel exports input_tokens as net-of-cache (mutually exclusive with
    cache_read/cache_write), so bill input + cache_write at cache-miss price,
    cache_read at cache-hit price, and output at output price.
    """
    cache_miss_input_tokens = input_tokens + cache_write_tokens
    return (
        cache_miss_input_tokens * cache_miss_price
        + cache_read_tokens * cache_hit_price
        + output_tokens * output_price
    ) / 1_000_000.0


def component_cost_amounts(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    *,
    pricing_profile: str,
) -> dict[str, float]:
    """Per-component estimated costs keyed input/output/cache_read/cache_write.

    Components always sum exactly to the matching total estimator
    (estimate_deepseek_flash/pro_cost_amount for DeepSeek profiles,
    estimate_cost_amount otherwise) because both formulas are linear.
    """
    if pricing_profile == "deepseek_v4_pro":
        cache_hit_price = DEEPSEEK_PRO_CACHE_HIT_PRICE_PER_1M
        cache_miss_price = DEEPSEEK_PRO_CACHE_MISS_PRICE_PER_1M
        output_price = DEEPSEEK_PRO_OUTPUT_PRICE_PER_1M
    elif pricing_profile == "deepseek_v4_flash":
        cache_hit_price = DEEPSEEK_FLASH_CACHE_HIT_PRICE_PER_1M
        cache_miss_price = DEEPSEEK_FLASH_CACHE_MISS_PRICE_PER_1M
        output_price = DEEPSEEK_FLASH_OUTPUT_PRICE_PER_1M
    else:
        return {
            "input": input_tokens * DEFAULT_INPUT_PRICE_PER_1M / 1_000_000.0,
            "output": output_tokens * DEFAULT_OUTPUT_PRICE_PER_1M / 1_000_000.0,
            "cache_read": cache_read_tokens * DEFAULT_CACHE_READ_PRICE_PER_1M / 1_000_000.0,
            "cache_write": cache_write_tokens * DEFAULT_CACHE_WRITE_PRICE_PER_1M / 1_000_000.0,
        }
    return {
        "input": input_tokens * cache_miss_price / 1_000_000.0,
        "output": output_tokens * output_price / 1_000_000.0,
        "cache_read": cache_read_tokens * cache_hit_price / 1_000_000.0,
        "cache_write": cache_write_tokens * cache_miss_price / 1_000_000.0,
    }


def estimate_deepseek_flash_cost_amount(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
) -> float:
    """Compute cost using official deepseek-v4-flash pricing."""
    return estimate_deepseek_cost_amount(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_hit_price=DEEPSEEK_FLASH_CACHE_HIT_PRICE_PER_1M,
        cache_miss_price=DEEPSEEK_FLASH_CACHE_MISS_PRICE_PER_1M,
        output_price=DEEPSEEK_FLASH_OUTPUT_PRICE_PER_1M,
    )


def estimate_deepseek_pro_cost_amount(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
) -> float:
    """Compute cost using official deepseek-v4-pro pricing."""
    return estimate_deepseek_cost_amount(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_hit_price=DEEPSEEK_PRO_CACHE_HIT_PRICE_PER_1M,
        cache_miss_price=DEEPSEEK_PRO_CACHE_MISS_PRICE_PER_1M,
        output_price=DEEPSEEK_PRO_OUTPUT_PRICE_PER_1M,
    )


def estimate_cost(totals: TokenTotals | _TokenLike) -> CostEstimate:
    """Create a fallback CostEstimate from a token-totals object."""
    return CostEstimate(
        amount=estimate_cost_amount(
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            cache_read_tokens=totals.cache_read_tokens,
            cache_write_tokens=totals.cache_write_tokens,
        ),
        currency=CURRENCY,
        pricing_version=PRICING_VERSION,
    )
