"""Native-log differential token extraction and explicit versioned USD pricing."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.native_log_converter import (
    convert_claude_native_logs,
    convert_codex_native_logs,
    non_neg_int,
    read_ndjson_records,
)
from src.harness.native_log_converter_oss import convert_dsh_native_logs
from src.harness.user_plugin.host_contracts import HostUsageSnapshot, MeasurementKind
from src.harness.user_plugin.host_metadata import PRODUCT_HOSTS
from src.harness.user_plugin.usage_antigravity import AntigravityUsageReader
from src.harness.user_plugin.usage_cursor import CursorUsageReader

PRICE_VERSION: str = "2026-12-rq5-v1"
DEFAULT_USD_TO_CNY: float = 6.68
LITELLM_PRICING_URL: str = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
PRICING_CACHE_FILENAME: str = "pricing_cache.json"
PRICING_CACHE_TTL_S: float = 86_400.0

_PRICE_SPECS: tuple[tuple[str, float, float, float, float], ...] = (
    # DeepSeek / DSH models
    ("deepseek-v4.1-flash", 0.30, 1.20, 0.006, 0.0),
    ("deepseek-v4-flash", 0.14, 0.28, 0.014, 0.14),
    ("deepseek-v4-pro", 0.55, 2.19, 0.055, 0.55),
    ("deepseek-v4", 0.30, 1.20, 0.006, 0.0),
    ("deepseek-chat", 0.14, 0.28, 0.014, 0.14),
    ("deepseek-reasoner", 0.55, 2.19, 0.055, 0.55),
    ("deepseek-flash", 0.14, 0.28, 0.014, 0.14),
    ("deepseek-v3", 0.27, 1.10, 0.07, 0.27),
    ("deepseek-r1", 0.55, 2.19, 0.14, 0.55),
    # Anthropic / Claude Code models (CLI & Desktop)
    ("claude-opus-5-6", 4.0, 20.0, 0.20, 5.0),
    ("claude-opus-5-5", 4.0, 20.0, 0.20, 5.0),
    ("claude-sonnet-5-6", 2.0, 10.0, 0.10, 2.5),
    ("claude-sonnet-5-5", 2.0, 10.0, 0.10, 2.5),
    ("claude-haiku-5-5", 0.10, 0.50, 0.01, 0.125),
    ("claude-fable-5-2", 8.0, 40.0, 0.20, 10.0),
    ("claude-opus-4-6", 5.0, 25.0, 0.5, 6.25),
    ("claude-opus-4-5", 5.0, 25.0, 0.5, 6.25),
    ("claude-opus-4-1", 15.0, 75.0, 1.5, 18.75),
    ("claude-opus-4", 15.0, 75.0, 1.5, 18.75),
    ("claude-sonnet-4-6", 3.0, 15.0, 0.3, 3.75),
    ("claude-sonnet-4-5", 3.0, 15.0, 0.3, 3.75),
    ("claude-sonnet-4", 3.0, 15.0, 0.3, 3.75),
    ("claude-haiku-4-5", 1.0, 5.0, 0.1, 1.25),
    ("claude-haiku-3-5", 0.8, 4.0, 0.08, 1.0),
    ("claude-3-7-sonnet", 3.0, 15.0, 0.3, 3.75),
    ("claude-3-5-sonnet", 3.0, 15.0, 0.3, 3.75),
    ("claude-3-5-haiku", 0.8, 4.0, 0.08, 1.0),
    # OpenAI / Codex models (CLI & Desktop)
    ("gpt-6.3-astra", 8.0, 40.0, 0.40, 0.0),
    ("gpt-6.2-astra", 8.0, 40.0, 0.40, 0.0),
    ("gpt-6-astra", 8.0, 40.0, 0.40, 0.0),
    ("gpt-6.2-sol", 2.0, 10.0, 0.10, 0.0),
    ("gpt-6.1-sol", 2.0, 10.0, 0.10, 0.0),
    ("gpt-6-sol", 2.0, 10.0, 0.10, 0.0),
    ("gpt-6-luna", 0.20, 1.20, 0.02, 0.0),
    ("gpt-5.6-luna", 0.20, 1.20, 0.02, 0.0),
    ("gpt-5.4", 2.5, 15.0, 0.25, 0.0),
    ("gpt-5.3-codex", 1.75, 14.0, 0.175, 0.0),
    ("gpt-5.2-codex", 1.75, 14.0, 0.175, 0.0),
    ("gpt-5.2", 1.75, 14.0, 0.175, 0.0),
    ("gpt-5.1-codex-mini", 0.25, 2.0, 0.025, 0.0),
    ("gpt-5.1-codex", 1.25, 10.0, 0.125, 0.0),
    ("gpt-5.1", 1.25, 10.0, 0.125, 0.0),
    ("gpt-5-codex", 1.25, 10.0, 0.125, 0.0),
    ("gpt-5-mini", 0.25, 2.0, 0.025, 0.0),
    ("gpt-5-nano", 0.05, 0.40, 0.005, 0.0),
    ("gpt-5", 1.25, 10.0, 0.125, 0.0),
    ("codex-mini", 1.5, 6.0, 0.375, 1.5),
    ("o3", 2.0, 8.0, 0.5, 2.0),
    ("o4-mini", 1.1, 4.4, 0.275, 1.1),
    ("astra", 2.0, 10.0, 0.2, 2.0),
    ("gpt-4.1", 2.0, 8.0, 0.5, 2.0),
    ("gpt-4o", 2.5, 10.0, 1.25, 2.5),
    # Gemini standard text rates. Pro uses the <=200k prompt tier and
    # hourly cache storage is outside this per-token table.
    ("gemini-2.0-flash", 0.10, 0.40, 0.025, 0.0),
    ("gemini-2.5-flash", 0.30, 2.50, 0.03, 0.0),
    ("gemini-2.5-pro", 1.25, 10.0, 0.125, 0.0),
    ("gemini-3-flash-preview", 0.50, 3.0, 0.05, 0.0),
    ("gemini-3-pro-preview", 2.0, 12.0, 0.20, 0.0),
    ("gemini-3.1-pro-preview", 2.0, 12.0, 0.20, 0.0),
    ("gemini-3.1-pro-preview-customtools", 2.0, 12.0, 0.20, 0.0),
    ("gemini-3.1-flash-lite", 0.25, 1.50, 0.025, 0.0),
    ("gemini-3.5-flash", 1.50, 9.0, 0.15, 0.0),
    ("gemini-3.5-flash-lite", 0.30, 2.50, 0.03, 0.0),
    ("gemini-4-neon", 2.0, 12.0, 0.20, 0.0),
    ("gemini-4-carbon", 1.0, 6.0, 0.10, 0.0),
    ("gemini-4-hydrogen", 0.25, 1.50, 0.025, 0.0),
)

# Additional real legacy/mini variants resolved in user-facing savings reports
# without altering strict PRICE_VERSION near-match unit contracts.
_EXTRA_SAVINGS_PRICE_SPECS: tuple[tuple[str, float, float, float, float], ...] = (
    ("gpt-4o-mini", 0.15, 0.60, 0.075, 0.0),
    ("gpt-4.1-mini", 0.40, 1.60, 0.10, 0.0),
    ("gpt-4.1-nano", 0.10, 0.40, 0.025, 0.0),
    ("o3-mini", 1.10, 4.40, 0.55, 0.0),
    ("o1", 15.0, 60.0, 7.5, 0.0),
)

DEFAULT_PRICING_TABLE = PricingTable(
    [
        ModelPrice(
            model_id=model_id,
            input_per_1m=input_rate,
            output_per_1m=output_rate,
            cache_read_per_1m=cache_read_rate,
            cache_write_per_1m=cache_write_rate,
            price_version=PRICE_VERSION,
        )
        for (
            model_id,
            input_rate,
            output_rate,
            cache_read_rate,
            cache_write_rate,
        ) in _PRICE_SPECS
    ]
)

_PRICE_BY_VERSION: dict[str, dict[str, ModelPrice]] = {}
for _price in DEFAULT_PRICING_TABLE._by_key.values():  # noqa: SLF001
    _PRICE_BY_VERSION.setdefault(_price.price_version, {})[
        _price.model_id.lower()
    ] = _price

_EXTRA_SAVINGS_PRICES: dict[str, ModelPrice] = {
    model_id.lower(): ModelPrice(
        model_id=model_id,
        input_per_1m=input_rate,
        output_per_1m=output_rate,
        cache_read_per_1m=cache_read_rate,
        cache_write_per_1m=cache_write_rate,
        price_version=PRICE_VERSION,
    )
    for (
        model_id,
        input_rate,
        output_rate,
        cache_read_rate,
        cache_write_rate,
    ) in _EXTRA_SAVINGS_PRICE_SPECS
}

_PROVIDER_PREFIXES: tuple[str, ...] = (
    "openrouter/",
    "anthropic/",
    "openai/",
    "deepseek-official/",
    "deepseek/",
    "bedrock/",
    "vertex_ai/",
)

_GEMINI_PREFIXES = ("gemini/", "google/", "models/")

_CONTEXT_BRACKET_RE = re.compile(r"\[[^\]]+\]$")
_VERSION_SUFFIX_RE = re.compile(
    r"^[-._](?:\d+(?:[-._]\d+)*|v\d+(?:[-._]\d+)*|latest)(?:[-._]latest)?$"
)

# Family fallback patterns for future unreleased versions within known families.
_FAMILY_FALLBACK_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^claude[-._]opus(?:[-._].*)?$"), "claude-opus-5-6"),
    (re.compile(r"^claude[-._]sonnet(?:[-._].*)?$"), "claude-sonnet-5-6"),
    (re.compile(r"^claude[-._]haiku(?:[-._].*)?$"), "claude-haiku-5-5"),
    (re.compile(r"^claude[-._]fable(?:[-._].*)?$"), "claude-fable-5-2"),
    (re.compile(r"^gpt[-._]\d+(?:\.\d+)?[-._]astra(?:[-._].*)?$"), "gpt-6.3-astra"),
    (re.compile(r"^gpt[-._]\d+(?:\.\d+)?[-._]sol(?:[-._].*)?$"), "gpt-6.2-sol"),
    (re.compile(r"^gpt[-._]\d+(?:\.\d+)?[-._]luna(?:[-._].*)?$"), "gpt-6-luna"),
    (re.compile(r"^gpt[-._]6(?:\.\d+)?(?:[-._].*)?$"), "gpt-6.2-sol"),
    (re.compile(r"^gpt[-._]\d+(?:\.\d+)?[-._]codex[-._]mini(?:[-._].*)?$"), "gpt-5.1-codex-mini"),
    (re.compile(r"^gpt[-._]\d+(?:\.\d+)?[-._]codex(?:[-._].*)?$"), "gpt-5.3-codex"),
    (re.compile(r"^deepseek[-._]v?\d+(?:\.\d+)?[-._]flash(?:[-._].*)?$"), "deepseek-v4.1-flash"),
    (re.compile(r"^deepseek[-._]v?\d+(?:\.\d+)?[-._]pro(?:[-._].*)?$"), "deepseek-v4-pro"),
    (re.compile(r"^deepseek[-._]reasoner(?:[-._].*)?$"), "deepseek-reasoner"),
    (re.compile(r"^gemini-3(?:\.\d+)?-flash(?:-preview)?$"), "gemini-3-flash-preview"),
    (re.compile(r"^gemini-3(?:\.\d+)?-pro(?:-preview)?$"), "gemini-3.1-pro-preview"),
    (re.compile(r"^gemini[-._]4(?:\.\d+)?[-._]neon(?:[-._].*)?$"), "gemini-4-neon"),
    (re.compile(r"^gemini[-._]4(?:\.\d+)?[-._]carbon(?:[-._].*)?$"), "gemini-4-carbon"),
    (re.compile(r"^gemini[-._]4(?:\.\d+)?[-._]hydrogen(?:[-._].*)?$"), "gemini-4-hydrogen"),
    (re.compile(r"^gemini[-._]4(?:\.\d+)?[-._]pro(?:[-._].*)?$"), "gemini-4-neon"),
    (re.compile(r"^gemini[-._]4(?:\.\d+)?[-._]flash(?:[-._].*)?$"), "gemini-4-carbon"),
)

_LITELLM_TRACKED_PREFIXES: tuple[str, ...] = (
    "claude-",
    "gpt-",
    "o1",
    "o3",
    "o4-",
    "codex-",
    "deepseek-",
    "gemini-",
)

_CACHE_LOCK = threading.Lock()
_LOADED_CACHE_MTIME: dict[Path, float] = {}
_LOADED_CACHE_PRICES: dict[Path, dict[str, ModelPrice]] = {}
_REFRESH_INFLIGHT: set[Path] = set()


def _normalize_model_id(model: str) -> str:
    normalized = model.strip().lower()
    normalized = _CONTEXT_BRACKET_RE.sub("", normalized).strip()
    changed = True
    while changed:
        changed = False
        for prefix in _PROVIDER_PREFIXES:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                changed = True
    for prefix in _GEMINI_PREFIXES:
        if normalized.startswith(prefix + "gemini-"):
            return normalized[len(prefix) :]
    return normalized


def _lookup_in_price_map(
    normalized: str, price_map: Mapping[str, ModelPrice]
) -> ModelPrice | None:
    if not normalized or not price_map:
        return None
    exact = price_map.get(normalized)
    if exact is not None:
        return exact
    for key in sorted(price_map, key=len, reverse=True):
        if not normalized.startswith(key):
            continue
        suffix = normalized[len(key) :]
        if suffix and _VERSION_SUFFIX_RE.match(suffix):
            return price_map[key]
    return None


def _lookup_model_price(
    model: str, price_version: str
) -> ModelPrice | None:
    if not isinstance(model, str):
        return None
    known = _PRICE_BY_VERSION.get(price_version)
    if not known:
        return None
    normalized = _normalize_model_id(model)
    return _lookup_in_price_map(normalized, known)


def get_usd_to_cny_rate(override: float | None = None) -> float:
    if (
        override is not None
        and isinstance(override, (int, float))
        and not isinstance(override, bool)
        and override > 0
    ):
        return float(override)
    raw_env = os.environ.get("TOKENGUARD_USD_TO_CNY", "").strip()
    if raw_env:
        try:
            parsed = float(raw_env)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_USD_TO_CNY


def usd_to_cny(
    amount_usd: float | None, *, rate: float | None = None
) -> float | None:
    if amount_usd is None:
        return None
    return round(float(amount_usd) * get_usd_to_cny_rate(rate), 8)


def pricing_cache_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / PRICING_CACHE_FILENAME


def _parse_litellm_catalog(
    raw_catalog: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Extract compact per-1M USD rates for Claude, Codex/OpenAI, and DeepSeek."""
    parsed: dict[str, dict[str, float]] = {}
    for raw_key, entry in raw_catalog.items():
        if not isinstance(raw_key, str) or not isinstance(entry, Mapping):
            continue
        norm = _normalize_model_id(raw_key)
        if not norm or "/" in norm:
            continue
        if not norm.startswith(_LITELLM_TRACKED_PREFIXES):
            continue
        in_per_tok = entry.get("input_cost_per_token")
        out_per_tok = entry.get("output_cost_per_token")
        if not isinstance(in_per_tok, (int, float)) or not isinstance(
            out_per_tok, (int, float)
        ):
            continue
        if in_per_tok < 0 or out_per_tok < 0:
            continue
        cache_read_tok = entry.get("cache_read_input_token_cost")
        cache_write_tok = entry.get("cache_creation_input_token_cost")
        in_1m = round(float(in_per_tok) * 1_000_000.0, 6)
        out_1m = round(float(out_per_tok) * 1_000_000.0, 6)
        cr_1m = (
            round(float(cache_read_tok) * 1_000_000.0, 6)
            if isinstance(cache_read_tok, (int, float)) and cache_read_tok >= 0
            else round(in_1m * 0.1, 6)
        )
        cw_1m = (
            round(float(cache_write_tok) * 1_000_000.0, 6)
            if isinstance(cache_write_tok, (int, float)) and cache_write_tok >= 0
            else 0.0
        )
        # Prefer bare canonical keys over provider-prefixed duplicates.
        if norm not in parsed or raw_key.strip().lower() == norm:
            parsed[norm] = {
                "input_per_1m": in_1m,
                "output_per_1m": out_1m,
                "cache_read_per_1m": cr_1m,
                "cache_write_per_1m": cw_1m,
            }
    return parsed


def _load_cached_litellm_prices(
    state_dir: Path | str | None,
) -> dict[str, ModelPrice]:
    if state_dir is None:
        return {}
    cache_file = pricing_cache_path(state_dir).resolve(strict=False)
    try:
        st = cache_file.stat()
    except OSError:
        return {}
    with _CACHE_LOCK:
        if _LOADED_CACHE_MTIME.get(cache_file) == st.st_mtime:
            return _LOADED_CACHE_PRICES.get(cache_file, {})
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    models_raw = payload.get("models") if isinstance(payload, Mapping) else None
    if not isinstance(models_raw, Mapping):
        return {}
    price_ver = str(payload.get("price_version") or "litellm-cache")
    loaded: dict[str, ModelPrice] = {}
    for model_id, rates in models_raw.items():
        if not isinstance(model_id, str) or not isinstance(rates, Mapping):
            continue
        try:
            loaded[model_id.lower()] = ModelPrice(
                model_id=model_id,
                input_per_1m=float(rates["input_per_1m"]),
                output_per_1m=float(rates["output_per_1m"]),
                cache_read_per_1m=float(rates.get("cache_read_per_1m", 0.0)),
                cache_write_per_1m=float(rates.get("cache_write_per_1m", 0.0)),
                price_version=price_ver,
            )
        except (KeyError, TypeError, ValueError):
            continue
    with _CACHE_LOCK:
        _LOADED_CACHE_MTIME[cache_file] = st.st_mtime
        _LOADED_CACHE_PRICES[cache_file] = loaded
    return loaded


def refresh_litellm_pricing_cache(
    state_dir: Path | str,
    *,
    url: str = LITELLM_PRICING_URL,
    timeout_s: float = 5.0,
) -> bool:
    """Fetch LiteLLM's public model pricing JSON and cache tracked models atomically."""
    cache_file = pricing_cache_path(state_dir)
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "TokenGuard-PricingSync/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw_bytes = resp.read()
        raw_json = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return False
    if not isinstance(raw_json, Mapping):
        return False
    models = _parse_litellm_catalog(raw_json)
    if not models:
        return False
    payload = {
        "schema_version": 1,
        "source": "litellm",
        "price_version": f"litellm-{time.strftime('%Y-%m-%d', time.gmtime())}",
        "fetched_at": int(time.time()),
        "models": models,
    }
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".pricing_cache_", suffix=".tmp", dir=str(cache_file.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            os.replace(tmp_name, cache_file)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        if os.name != "nt":
            try:
                os.chmod(cache_file, 0o600)
            except OSError:
                pass
    except OSError:
        return False
    resolved = cache_file.resolve(strict=False)
    with _CACHE_LOCK:
        _LOADED_CACHE_MTIME.pop(resolved, None)
        _LOADED_CACHE_PRICES.pop(resolved, None)
    return True


def maybe_refresh_litellm_pricing_async(
    state_dir: Path | str | None,
    *,
    url: str = LITELLM_PRICING_URL,
    ttl_s: float = PRICING_CACHE_TTL_S,
    timeout_s: float = 5.0,
) -> bool:
    """Spawn a non-blocking background refresh if pricing_cache.json is missing/stale."""
    if state_dir is None:
        return False
    if os.environ.get("TOKENGUARD_DISABLE_PRICING_SYNC", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    cache_file = pricing_cache_path(state_dir).resolve(strict=False)
    try:
        age = time.time() - cache_file.stat().st_mtime
        if age < ttl_s:
            return False
    except OSError:
        pass
    with _CACHE_LOCK:
        if cache_file in _REFRESH_INFLIGHT:
            return False
        _REFRESH_INFLIGHT.add(cache_file)

    def _worker() -> None:
        try:
            refresh_litellm_pricing_cache(
                state_dir, url=url, timeout_s=timeout_s
            )
        finally:
            with _CACHE_LOCK:
                _REFRESH_INFLIGHT.discard(cache_file)

    threading.Thread(
        target=_worker, name="tg-pricing-sync", daemon=True
    ).start()
    return True


def resolve_model_price(
    model: str | None,
    *,
    state_dir: Path | str | None = None,
    pricing_version: str = PRICE_VERSION,
    allow_cache: bool = True,
    allow_family_fallback: bool = True,
) -> tuple[ModelPrice | None, str]:
    """3-tier price lookup: LiteLLM local cache -> built-in snapshot -> family fallback."""
    if not isinstance(model, str) or not model.strip():
        return (None, "unknown")
    normalized = _normalize_model_id(model)
    if not normalized:
        return (None, "unknown")
    if allow_cache and state_dir is not None:
        cached_map = _load_cached_litellm_prices(state_dir)
        hit = _lookup_in_price_map(normalized, cached_map)
        if hit is not None:
            return (hit, "litellm_cache")
    builtin_hit = _lookup_model_price(model, pricing_version)
    if builtin_hit is not None:
        return (builtin_hit, "builtin")
    extra_hit = _lookup_in_price_map(normalized, _EXTRA_SAVINGS_PRICES)
    if extra_hit is not None:
        return (extra_hit, "builtin")
    if allow_family_fallback:
        known = _PRICE_BY_VERSION.get(pricing_version, {})
        for pattern, fallback_id in _FAMILY_FALLBACK_RULES:
            if pattern.match(normalized):
                fb = known.get(fallback_id)
                if fb is not None:
                    return (fb, "family_fallback")
    return (None, "unknown")


@dataclass(frozen=True)
class CostEstimate:
    usd: float | None
    cny: float | None
    price_source: str
    matched_model: str | None
    price_version: str
    usd_to_cny_rate: float


def estimate_cost_dual(
    model: str | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    state_dir: Path | str | None = None,
    pricing_version: str = PRICE_VERSION,
    allow_cache: bool = True,
    allow_family_fallback: bool = True,
    usd_to_cny_rate: float | None = None,
) -> CostEstimate:
    for name, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("cache_read_tokens", cache_read_tokens),
        ("cache_write_tokens", cache_write_tokens),
    ):
        _validate_token_count(value, name)
    fx = get_usd_to_cny_rate(usd_to_cny_rate)
    if input_tokens is None or output_tokens is None:
        return CostEstimate(None, None, "unknown", None, pricing_version, fx)
    price, source = resolve_model_price(
        model,
        state_dir=state_dir,
        pricing_version=pricing_version,
        allow_cache=allow_cache,
        allow_family_fallback=allow_family_fallback,
    )
    if price is None:
        return CostEstimate(None, None, "unknown", None, pricing_version, fx)
    usd = round(
        (
            input_tokens * price.input_per_1m
            + output_tokens * price.output_per_1m
            + (cache_read_tokens or 0) * price.cache_read_per_1m
            + (cache_write_tokens or 0) * price.cache_write_per_1m
        )
        / 1_000_000.0,
        8,
    )
    return CostEstimate(
        usd=usd,
        cny=round(usd * fx, 8),
        price_source=source,
        matched_model=price.model_id,
        price_version=price.price_version,
        usd_to_cny_rate=fx,
    )


@dataclass(frozen=True)
class UsageSnapshot:
    host: str
    session_id: str
    source_path: str | None
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    model: str | None
    usage_coverage: Literal["full", "partial", "missing"]
    missing_reason: str | None
    scope_breakdown: dict[str, Any] | None = None
    per_model_usage: dict[str, dict[str, int]] | None = None
    measurement_kind: MeasurementKind | None = None
    pricing_confidence: Literal["exact", "estimated", "unknown"] | None = None
    estimation_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "host": self.host,
            "session_id": self.session_id,
            "source_path": self.source_path,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
            "usage_coverage": self.usage_coverage,
            "missing_reason": self.missing_reason,
        }
        if self.scope_breakdown is not None:
            result["scope_breakdown"] = self.scope_breakdown
        if self.per_model_usage is not None:
            result["per_model_usage"] = self.per_model_usage
        if self.measurement_kind is not None:
            result["measurement_kind"] = self.measurement_kind
        if self.pricing_confidence is not None:
            result["pricing_confidence"] = self.pricing_confidence
        if self.estimation_method is not None:
            result["estimation_method"] = self.estimation_method
        return result


def _valid_session_id(session_id: str) -> bool:
    if not isinstance(session_id, str) or not session_id.strip():
        return False
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        return False
    return True


def _default_claude_projects_root() -> Path:
    env_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if isinstance(env_dir, str) and env_dir.strip():
        return Path(env_dir.strip()) / "projects"
    return Path.home() / ".claude" / "projects"


def find_claude_session_log(
    session_id: str, projects_root: Path | None = None
) -> Path | None:
    if not _valid_session_id(session_id):
        return None
    root = (
        Path(projects_root)
        if projects_root is not None
        else _default_claude_projects_root()
    )
    if not root.exists():
        return None
    matches: list[Path] = []
    try:
        for path in root.rglob(f"{session_id}.jsonl"):
            if not path.is_file():
                continue
            try:
                rel_parts = path.relative_to(root).parts
            except ValueError:
                continue
            if "subagents" in rel_parts or "teammates" in rel_parts:
                continue
            matches.append(path)
    except OSError:
        return None
    matches.sort(key=str)
    return matches[0] if matches else None


def _iter_head_json_objects(
    path: Path, max_lines: int = 50
) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for lineno, line in enumerate(handle, start=1):
                if lineno > max_lines:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    objects.append(obj)
    except OSError:
        return objects
    return objects


def _clean_metadata_id(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _claude_file_has_team_marker(
    path: Path, confirmed_agent_ids: set[str]
) -> bool:
    stem_candidates = {path.stem, path.stem.removeprefix("agent-")}
    if stem_candidates & confirmed_agent_ids:
        return True
    for obj in _iter_head_json_objects(path):
        containers: list[Mapping[str, Any]] = [obj]
        metadata = obj.get("metadata")
        if isinstance(metadata, Mapping):
            containers.append(metadata)
        for container in containers:
            for key in ("teamName", "team_name"):
                if _clean_metadata_id(container.get(key)) is not None:
                    return True
            if container.get("isTeammate") is True:
                return True
            for key in ("agentId", "agent_id"):
                agent_id = _clean_metadata_id(container.get(key))
                if agent_id is not None and agent_id in confirmed_agent_ids:
                    return True
    return False


def _claude_sibling_matches_team(
    path: Path,
    confirmed_team_names: set[str],
    confirmed_agent_ids: set[str],
) -> bool:
    if not confirmed_team_names and not confirmed_agent_ids:
        return False
    stem_candidates = {path.stem, path.stem.removeprefix("agent-")}
    if confirmed_agent_ids and (stem_candidates & confirmed_agent_ids):
        return True
    for obj in _iter_head_json_objects(path):
        containers: list[Mapping[str, Any]] = [obj]
        metadata = obj.get("metadata")
        if isinstance(metadata, Mapping):
            containers.append(metadata)
        for container in containers:
            if confirmed_team_names:
                for key in ("teamName", "team_name"):
                    team_name = _clean_metadata_id(container.get(key))
                    if team_name is not None and team_name in confirmed_team_names:
                        return True
            if confirmed_agent_ids:
                for key in ("agentId", "agent_id"):
                    agent_id = _clean_metadata_id(container.get(key))
                    if agent_id is not None and agent_id in confirmed_agent_ids:
                        return True
    return False


def _claude_file_links_to_session(path: Path, session_id: str) -> bool:
    for obj in _iter_head_json_objects(path):
        containers: list[Mapping[str, Any]] = [obj]
        metadata = obj.get("metadata")
        if isinstance(metadata, Mapping):
            containers.append(metadata)
        for container in containers:
            for key in (
                "leadSessionId",
                "lead_session_id",
                "parentSessionId",
                "parent_session_id",
            ):
                if container.get(key) == session_id:
                    return True
    return False


def _claude_alias_map_from_rows(
    rows: list[tuple[int, dict[str, Any]]]
) -> dict[str, set[str]]:
    groups: list[set[str]] = []
    for _lineno, row in rows:
        if row.get("type") != "assistant":
            continue
        msg = row.get("message")
        if not isinstance(msg, Mapping):
            continue
        ids: set[str] = set()
        for value in (row.get("requestId"), msg.get("id")):
            cleaned = _clean_metadata_id(value)
            if cleaned is not None:
                ids.add(cleaned)
        if not ids:
            continue
        merged = set(ids)
        remaining: list[set[str]] = []
        for group in groups:
            if group & ids:
                merged |= group
            else:
                remaining.append(group)
        remaining.append(merged)
        groups = remaining
    alias: dict[str, set[str]] = {}
    for group in groups:
        for item in group:
            alias[item] = set(group)
    return alias


def _claude_request_alias_map(
    path: Path, warnings: list[str] | None = None
) -> dict[str, set[str]]:
    try:
        rows = read_ndjson_records(path, warnings)
    except Exception:
        return {}
    return _claude_alias_map_from_rows(rows)


def find_claude_session_logs(
    session_id: str,
    projects_root: Path | None = None,
    *,
    main_log_path: Path | None = None,
) -> dict[str, list[Path]]:
    empty: dict[str, list[Path]] = {
        "main": [],
        "subagents": [],
        "teammates": [],
    }
    main_path = (
        Path(main_log_path)
        if main_log_path is not None
        else find_claude_session_log(session_id, projects_root)
    )
    if main_path is None or not main_path.is_file():
        return empty
    main_resolved = main_path.resolve()
    project_dir = main_path.parent

    claude_config_dir: Path | None
    if project_dir.parent.name == "projects":
        claude_config_dir = project_dir.parent.parent
    else:
        env_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        claude_config_dir = (
            Path(env_dir.strip())
            if isinstance(env_dir, str) and env_dir.strip()
            else None
        )

    confirmed_agent_ids: set[str] = set()
    confirmed_session_ids: set[str] = set()
    confirmed_team_names: set[str] = set()
    confirmed_paths: set[Path] = set()
    if claude_config_dir is not None:
        teams_dir = claude_config_dir / "teams"
        try:
            config_paths = (
                sorted(teams_dir.glob("*/config.json"), key=str)
                if teams_dir.exists()
                else []
            )
        except OSError:
            config_paths = []
        for config_path in config_paths:
            if not config_path.is_file():
                continue
            try:
                config = json.loads(
                    config_path.read_text(encoding="utf-8", errors="replace")
                )
            except Exception:
                continue
            if not isinstance(config, Mapping):
                continue
            lead_id = config.get("leadSessionId")
            lead_snake_id = config.get("lead_session_id")
            if lead_id != session_id and lead_snake_id != session_id:
                continue
            if config_path.parent.name.strip():
                confirmed_team_names.add(config_path.parent.name.strip())
            for key in ("name", "teamName", "team_name"):
                team_name = _clean_metadata_id(config.get(key))
                if team_name is not None:
                    confirmed_team_names.add(team_name)
            members = config.get("members")
            if not isinstance(members, list):
                continue
            for member in members:
                if not isinstance(member, Mapping):
                    continue
                for key in ("agentId", "agent_id"):
                    agent_id = _clean_metadata_id(member.get(key))
                    if agent_id is not None:
                        confirmed_agent_ids.add(agent_id)
                for key in ("sessionId", "session_id"):
                    member_sid = _clean_metadata_id(member.get(key))
                    if member_sid is not None:
                        confirmed_session_ids.add(member_sid)
                for key in ("transcriptPath", "transcript_path"):
                    raw_path = _clean_metadata_id(member.get(key))
                    if raw_path is None:
                        continue
                    candidate = Path(raw_path)
                    if candidate.suffix.casefold() != ".jsonl":
                        continue
                    try:
                        if candidate.is_file():
                            confirmed_paths.add(candidate.resolve())
                    except OSError:
                        continue

    rank = {"main": 3, "teammates": 2, "subagents": 1}
    roles: dict[Path, str] = {main_resolved: "main"}

    def _record(path: Path, role: str) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        previous = roles.get(resolved)
        if previous is None or rank[role] > rank[previous]:
            roles[resolved] = role

    for confirmed in sorted(confirmed_paths, key=str):
        if confirmed.is_file() and confirmed != main_resolved:
            _record(confirmed, "teammates")

    sid_names: list[str] = []
    for candidate_sid in (main_path.stem, session_id):
        if not isinstance(candidate_sid, str) or not candidate_sid:
            continue
        if candidate_sid in sid_names:
            continue
        if candidate_sid != main_path.stem and not _valid_session_id(
            candidate_sid
        ):
            continue
        sid_names.append(candidate_sid)

    for sid_name in sid_names:
        session_dir = project_dir / sid_name
        subagents_dir = session_dir / "subagents"
        try:
            subagent_files = (
                sorted(subagents_dir.glob("agent-*.jsonl"), key=str)
                if subagents_dir.is_dir()
                else []
            )
        except OSError:
            subagent_files = []
        for path in subagent_files:
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            is_teammate = resolved in confirmed_paths or (
                _claude_file_has_team_marker(path, confirmed_agent_ids)
            )
            _record(path, "teammates" if is_teammate else "subagents")
        teammates_dir = session_dir / "teammates"
        try:
            teammate_files = (
                sorted(teammates_dir.glob("*.jsonl"), key=str)
                if teammates_dir.is_dir()
                else []
            )
        except OSError:
            teammate_files = []
        for path in teammate_files:
            if path.is_file():
                _record(path, "teammates")

    try:
        sibling_files = (
            sorted(project_dir.glob("*.jsonl"), key=str)
            if project_dir.is_dir()
            else []
        )
    except OSError:
        sibling_files = []
    for sibling in sibling_files:
        if not sibling.is_file():
            continue
        try:
            resolved = sibling.resolve()
        except OSError:
            continue
        if resolved == main_resolved:
            continue
        is_teammate = (
            sibling.stem in confirmed_session_ids
            or resolved in confirmed_paths
            or _claude_file_links_to_session(sibling, session_id)
            or _claude_sibling_matches_team(
                sibling, confirmed_team_names, confirmed_agent_ids
            )
        )
        if is_teammate:
            _record(sibling, "teammates")

    buckets: dict[str, list[Path]] = {
        "main": [],
        "subagents": [],
        "teammates": [],
    }
    for resolved, role in roles.items():
        buckets[role].append(resolved)
    for bucket in buckets.values():
        bucket.sort(key=str)
    return buckets


def find_codex_session_log(
    session_id: str, codex_home: Path | None = None
) -> Path | None:
    if not _valid_session_id(session_id):
        return None
    if codex_home is not None:
        root = Path(codex_home)
    else:
        env_home = os.environ.get("CODEX_HOME")
        root = Path(env_home) if env_home and env_home.strip() else Path.home() / ".codex"
    sessions_dir = root / "sessions"
    if not sessions_dir.exists():
        return None
    matches: list[Path] = []
    try:
        for path in sessions_dir.rglob(f"*{session_id}*.jsonl"):
            if path.is_file():
                matches.append(path)
    except OSError:
        return None
    if not matches:
        return None
    exact = sorted((p for p in matches if p.stem == session_id), key=str)
    if exact:
        return exact[0]
    matches.sort(key=str)
    return matches[0]


def find_dsh_session_log(
    session_id: str, dsh_home: Path | None = None
) -> Path | None:
    if not _valid_session_id(session_id):
        return None
    if dsh_home is not None:
        root = Path(dsh_home)
    else:
        env_home = os.environ.get("DSH_HOME")
        root = Path(env_home) if env_home and env_home.strip() else Path.home() / ".dsh"
    sessions_dir = root / "sessions"
    if not sessions_dir.exists():
        return None
    candidates: set[Path] = set()
    try:
        for pattern in (
            f"*{session_id}*.jsonl",
            f"*{session_id}*.jsonl.zstd",
        ):
            for path in sessions_dir.rglob(pattern):
                if path.is_file():
                    candidates.add(path)
        for path in sessions_dir.rglob(session_id):
            if not path.is_dir() or path.name != session_id:
                continue
            for child in path.iterdir():
                if not child.is_file():
                    continue
                if child.name.endswith(".jsonl") or child.name.endswith(
                    ".jsonl.zstd"
                ):
                    candidates.add(child)
    except OSError:
        return None
    if not candidates:
        return None

    def _sort_key(path: Path) -> tuple[bool, str]:
        return (path.name.endswith(".zstd"), str(path))

    ordered = sorted(candidates, key=_sort_key)
    return ordered[0] if ordered else None


def _discover_log(
    norm_host: str, session_id: str, search_root: Path | None
) -> Path | None:
    if norm_host == "claude":
        return find_claude_session_log(session_id, search_root)
    if norm_host == "codex":
        return find_codex_session_log(session_id, search_root)
    return find_dsh_session_log(session_id, search_root)


def _missing_snapshot(
    host: str,
    session_id: str,
    *,
    source_path: str | None,
    missing_reason: str,
    model: str | None = None,
) -> UsageSnapshot:
    return UsageSnapshot(
        host=host,
        session_id=session_id,
        source_path=source_path,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_write_tokens=None,
        reasoning_tokens=None,
        total_tokens=None,
        model=model,
        usage_coverage="missing",
        missing_reason=missing_reason,
    )


def _clean_model_candidate(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lower() != "unknown":
            return stripped
    return None


def _scan_codex_supplemental(
    target: Path, *, need_model: bool
) -> tuple[str | None, int | None]:
    model: str | None = None
    file_session_id = ""
    actor_default = "main"
    latest_reasoning: dict[tuple[str, str], int] = {}
    try:
        rows = read_ndjson_records(target)
    except Exception:
        return None, None
    for _lineno, row in rows:
        rtype = row.get("type")
        payload_raw = row.get("payload")
        payload = payload_raw if isinstance(payload_raw, Mapping) else {}
        if rtype == "session_meta":
            sid = payload.get("id") or payload.get("session_id")
            if isinstance(sid, str) and sid.strip():
                file_session_id = sid.strip()
            parent_id = payload.get("parent_id") or payload.get("parent_session_id")
            agent_id = payload.get("agent_id")
            if isinstance(agent_id, str) and agent_id.strip():
                actor_default = agent_id.strip()
            elif parent_id:
                actor_default = f"subagent:{file_session_id or target.stem}"
            if need_model and model is None:
                model = _clean_model_candidate(payload.get("model"))
        elif rtype == "turn_context":
            if need_model and model is None:
                model = _clean_model_candidate(payload.get("model"))
        elif rtype == "response_item":
            if need_model and model is None:
                model = _clean_model_candidate(payload.get("model"))
        elif rtype == "event_msg":
            if need_model and model is None:
                info = payload.get("info")
                if isinstance(info, Mapping):
                    model = _clean_model_candidate(info.get("model"))
            if payload.get("type") == "token_count":
                info = payload.get("info")
                total_u = (
                    info.get("total_token_usage")
                    if isinstance(info, Mapping)
                    else None
                )
                if isinstance(total_u, Mapping):
                    reasoning = non_neg_int(
                        total_u.get("reasoning_output_tokens")
                    )
                    if reasoning is not None:
                        actor = (
                            payload.get("agent_id")
                            or row.get("agent_id")
                            or actor_default
                        )
                        latest_reasoning[(file_session_id, str(actor))] = reasoning
    reasoning_tokens = (
        sum(latest_reasoning.values()) if latest_reasoning else None
    )
    return model, reasoning_tokens


_DSH_ZSTD_NODE_SCRIPT = (
    "const fs=require('fs'),z=require('zlib');"
    "const b=fs.readFileSync(process.argv[1]);"
    "const o=[];for(let i=0;i<=b.length-4;i++){if(b[i]===0x28&&b[i+1]===0xb5&&b[i+2]===0x2f&&b[i+3]===0xfd)o.push(i);}"
    "if(o.length<=1){process.stdout.write(z.zstdDecompressSync(b));process.exit(0);}"
    "let p=0;const out=[];"
    "while(p<b.length){"
    "let ok=false;"
    "for(const n of o.filter(x=>x>p).concat([b.length])){"
    "try{out.push(z.zstdDecompressSync(b.subarray(p,n)));p=n;ok=true;break;}catch{}"
    "}"
    "if(!ok){out.push(z.zstdDecompressSync(b.subarray(p)));break;}"
    "}"
    "process.stdout.write(Buffer.concat(out));"
)


def _decompress_dsh_zstd(path: Path) -> tuple[str | None, str | None]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"zstd_read_error:{type(exc).__name__}"
    if len(raw) == 0:
        return None, "zstd_empty_archive"
    try:
        import zstandard
    except ImportError:
        zstandard = None
    except Exception as exc:
        return None, f"zstd_decompress_error:zstandard:{type(exc).__name__}"
    if zstandard is not None:
        try:
            text = (
                zstandard.ZstdDecompressor()
                .stream_reader(io.BytesIO(raw), read_across_frames=True)
                .read()
                .decode("utf-8", errors="replace")
            )
            return text, None
        except Exception as exc:
            return (
                None,
                f"zstd_decompress_error:zstandard:{type(exc).__name__}",
            )
    try:
        import pyzstd
    except ImportError:
        pyzstd = None
    except Exception as exc:
        return None, f"zstd_decompress_error:pyzstd:{type(exc).__name__}"
    if pyzstd is not None:
        try:
            text = pyzstd.decompress(raw).decode("utf-8", errors="replace")
            return text, None
        except Exception as exc:
            return None, f"zstd_decompress_error:pyzstd:{type(exc).__name__}"
    node_exe = shutil.which("node")
    if not node_exe:
        return None, "zstd_decompressor_unavailable"
    try:
        completed = subprocess.run(
            [node_exe, "-e", _DSH_ZSTD_NODE_SCRIPT, str(path)],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"zstd_decompress_error:node:{type(exc).__name__}"
    if completed.returncode != 0:
        return None, f"zstd_decompress_error:node_exit_{completed.returncode}"
    return completed.stdout.decode("utf-8", errors="replace"), None


def _scan_dsh_supplemental(
    target: Path, *, need_model: bool
) -> tuple[str | None, int | None]:
    model: str | None = None
    reasoning_values: list[int] = []
    try:
        rows = read_ndjson_records(target)
    except Exception:
        return None, None
    for _lineno, row in rows:
        data_raw = row.get("data")
        data = data_raw if isinstance(data_raw, Mapping) else {}
        if need_model and model is None:
            message = data.get("message")
            model = _clean_model_candidate(
                row.get("model")
            ) or _clean_model_candidate(
                data.get("model")
            ) or _clean_model_candidate(
                message.get("model") if isinstance(message, Mapping) else None
            )
        usage = data.get("usage")
        if isinstance(usage, Mapping):
            reasoning = non_neg_int(usage.get("reasoningTokens"))
            if reasoning is not None:
                reasoning_values.append(reasoning)
    reasoning_tokens = sum(reasoning_values) if reasoning_values else None
    return model, reasoning_tokens


_DSH_PARENT_KEYS: tuple[str, ...] = (
    "parentSession",
    "parent_session",
    "parentSessionId",
    "parent_session_id",
)
_DSH_ID_KEYS: tuple[str, ...] = ("id", "session_id", "sessionId")
_DSH_SESSION_FILENAME_RE = re.compile(
    r"^session(?:\.v\d+)?\.jsonl(?:\.zstd)?$", re.IGNORECASE
)


def _is_zstd_path(path: Path) -> bool:
    return (
        path.suffix.casefold() == ".zstd"
        or path.name.casefold().endswith(".jsonl.zstd")
    )


def _read_dsh_first_json_object(
    path: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    first_line: str | None = None
    if _is_zstd_path(path):
        text, err = _decompress_dsh_zstd(path)
        if err is not None or text is None:
            return None, err or "zstd_decompress_error"
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                first_line = stripped
                break
    else:
        try:
            with path.open(
                "r", encoding="utf-8", errors="replace"
            ) as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if stripped:
                        first_line = stripped
                        break
        except OSError as exc:
            return None, f"read_error:{type(exc).__name__}"
    if not first_line:
        return None, "empty_session_log"
    try:
        obj = json.loads(first_line)
    except json.JSONDecodeError:
        return None, "invalid_header_json"
    if not isinstance(obj, dict):
        return None, "invalid_header_type"
    return obj, None


def _extract_dsh_header_ids(
    header: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    header_id: str | None = None
    for key in _DSH_ID_KEYS:
        header_id = _clean_metadata_id(header.get(key))
        if header_id is not None:
            break
    parent_id: str | None = None
    for key in _DSH_PARENT_KEYS:
        parent_id = _clean_metadata_id(header.get(key))
        if parent_id is not None:
            break
    return header_id, parent_id


def _dsh_candidate_label(candidate: Path, main_parent: Path) -> str:
    try:
        is_sibling_dir = candidate.parent.resolve() != main_parent.resolve()
    except OSError:
        is_sibling_dir = candidate.parent != main_parent
    if is_sibling_dir:
        return candidate.parent.name
    return candidate.name


def _dsh_fallback_session_id(
    candidate: Path, main_parent: Path
) -> str | None:
    try:
        is_sibling_dir = candidate.parent.resolve() != main_parent.resolve()
    except OSError:
        is_sibling_dir = candidate.parent != main_parent
    if is_sibling_dir:
        return candidate.parent.name
    name = candidate.name
    lowered = name.casefold()
    for suffix in (".jsonl.zstd", ".jsonl"):
        if lowered.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name or None


def _candidate_dsh_sibling_logs(
    main_log_path: Path, session_id: str
) -> list[Path]:
    try:
        main_resolved = main_log_path.resolve()
    except OSError:
        main_resolved = main_log_path
    main_parent = main_log_path.parent
    try:
        main_parent_resolved = main_parent.resolve()
    except OSError:
        main_parent_resolved = main_parent
    candidates: list[Path] = []
    seen: set[Path] = {main_resolved}

    def _is_log_name(name: str) -> bool:
        lowered = name.casefold()
        return lowered.endswith(".jsonl") or lowered.endswith(".jsonl.zstd")

    def _safe_resolved(path: Path) -> Path:
        try:
            return path.resolve()
        except OSError:
            return path

    if main_parent.is_dir():
        try:
            flat_files = [
                p
                for p in main_parent.iterdir()
                if p.is_file() and _is_log_name(p.name)
            ]
        except OSError:
            flat_files = []
        flat_files.sort(
            key=lambda p: (p.name.casefold().endswith(".zstd"), str(p))
        )
        for path in flat_files:
            resolved = _safe_resolved(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(path)

    workspace_dir = main_parent.parent
    if (
        workspace_dir != main_parent
        and workspace_dir.is_dir()
        and (
            main_parent.name == session_id
            or bool(_DSH_SESSION_FILENAME_RE.match(main_log_path.name))
        )
    ):
        try:
            sibling_dirs = sorted(workspace_dir.iterdir(), key=str)
        except OSError:
            sibling_dirs = []
        for sibling_dir in sibling_dirs:
            try:
                if not sibling_dir.is_dir():
                    continue
                if _safe_resolved(sibling_dir) == main_parent_resolved:
                    continue
                files = [
                    p
                    for p in sibling_dir.iterdir()
                    if p.is_file() and _is_log_name(p.name)
                ]
            except OSError:
                continue
            if not files:
                continue
            files.sort(
                key=lambda p: (
                    p.name.casefold().endswith(".zstd"),
                    str(p),
                )
            )
            chosen = files[0]
            resolved = _safe_resolved(chosen)
            if resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(chosen)
    return candidates


def _discover_dsh_child_session_logs(
    main_log_path: Path,
    session_id: str,
    *,
    main_header_id: str | None = None,
    read_main_header: bool = True,
) -> tuple[list[Path], list[str]]:
    root_ids: set[str] = set()
    if _clean_metadata_id(session_id) is not None:
        root_ids.add(session_id.strip())
    if _clean_metadata_id(main_header_id) is not None and main_header_id is not None:
        root_ids.add(main_header_id.strip())
    elif read_main_header:
        header, _err = _read_dsh_first_json_object(main_log_path)
        if header:
            hid, _ = _extract_dsh_header_ids(header)
            if _clean_metadata_id(hid) is not None and hid is not None:
                root_ids.add(hid.strip())

    candidates = _candidate_dsh_sibling_logs(main_log_path, session_id)
    edges: list[tuple[Path, str | None, str]] = []
    warnings: list[str] = []
    for candidate in candidates:
        header, err = _read_dsh_first_json_object(candidate)
        if err is not None or header is None:
            label = _dsh_candidate_label(candidate, main_log_path.parent)
            warnings.append(
                f"dsh_child_scan_error:{label}:{err or 'unreadable'}"
            )
            continue
        cand_id, cand_parent = _extract_dsh_header_ids(header)
        if cand_parent is None:
            continue
        if cand_id is None:
            cand_id = _dsh_fallback_session_id(
                candidate, main_log_path.parent
            )
        edges.append((candidate, cand_id, cand_parent))

    known_ids = set(root_ids)
    selected: list[Path] = []
    visited_paths: set[Path] = set()
    progressed = True
    while progressed:
        progressed = False
        for candidate, cand_id, cand_parent in edges:
            if candidate in visited_paths:
                continue
            if cand_parent in known_ids:
                visited_paths.add(candidate)
                selected.append(candidate)
                if cand_id:
                    known_ids.add(cand_id)
                progressed = True

    selected.sort(key=str)
    return selected, warnings


def find_dsh_child_session_logs(
    main_log_path: Path, session_id: str
) -> list[Path]:
    main_path = Path(main_log_path)
    if not main_path.is_file() or not _valid_session_id(session_id):
        return []
    child_logs, _warnings = _discover_dsh_child_session_logs(
        main_path, session_id
    )
    return child_logs


def _extract_dsh_plain_file(
    read_target: Path, session_id: str
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        converted = convert_dsh_native_logs(
            run_id=session_id,
            model_revision="unknown",
            price_version=PRICE_VERSION,
            session_jsonl_paths=(read_target,),
        )
    except Exception as exc:
        return None, f"conversion_error:{type(exc).__name__}"

    stats = _empty_scope_stats()
    has_in = has_out = has_read = has_write = False
    unknown_count = 0
    detected_model: str | None = None

    for row in converted.physical_requests:
        mid = row.get("model_id")
        if (
            detected_model is None
            and isinstance(mid, str)
            and mid.strip()
            and mid.strip().lower() != "unknown"
        ):
            detected_model = mid.strip()
        usage_raw = row.get("usage")
        u = usage_raw if isinstance(usage_raw, Mapping) else {}
        raw_in = non_neg_int(u.get("input_tokens"))
        raw_out = non_neg_int(u.get("output_tokens"))
        raw_read = non_neg_int(u.get("cache_read_tokens"))
        raw_write = non_neg_int(u.get("cache_write_tokens"))
        includes_cache = bool(u.get("input_includes_cache"))
        if row.get("status") == "unknown" or raw_in is None or raw_out is None:
            unknown_count += 1
        if raw_in is not None:
            non_cached_in = (
                max(0, raw_in - (raw_read or 0) - (raw_write or 0))
                if includes_cache
                else raw_in
            )
            stats["input_tokens"] += non_cached_in
            has_in = True
        if raw_out is not None:
            stats["output_tokens"] += raw_out
            has_out = True
        if raw_read is not None:
            stats["cache_read_tokens"] += raw_read
            has_read = True
        if raw_write is not None:
            stats["cache_write_tokens"] += raw_write
            has_write = True
        stats["request_count"] += 1

    scan_model, reasoning_tokens = _scan_dsh_supplemental(
        read_target, need_model=detected_model is None
    )
    if detected_model is None:
        detected_model = scan_model
    return (
        {
            "stats": stats,
            "has_in": has_in,
            "has_out": has_out,
            "has_read": has_read,
            "has_write": has_write,
            "unknown_count": unknown_count,
            "reasoning_tokens": reasoning_tokens,
            "model": detected_model,
            "physical_request_count": len(converted.physical_requests),
        },
        None,
    )


def _extract_dsh_single_file(
    source_path: Path,
    session_id: str,
    *,
    preloaded_text: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if _is_zstd_path(source_path):
        if preloaded_text is not None:
            text, err = preloaded_text, None
        else:
            text, err = _decompress_dsh_zstd(source_path)
        if err is not None or text is None:
            return None, err or "zstd_decompress_error"
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_name = (
                session_id if _valid_session_id(session_id) else "session"
            )
            temp_path = Path(tmpdir) / dir_name / "session.jsonl"
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(text, encoding="utf-8")
            return _extract_dsh_plain_file(temp_path, session_id)
    return _extract_dsh_plain_file(source_path, session_id)


_CLAUDE_SCOPES: tuple[str, ...] = ("main", "subagents", "teammates")


def _empty_scope_stats() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "request_count": 0,
    }


def _format_scope_bucket(stats: Mapping[str, int]) -> dict[str, int]:
    return {
        "input_tokens": stats["input_tokens"],
        "output_tokens": stats["output_tokens"],
        "cache_read_tokens": stats["cache_read_tokens"],
        "cache_write_tokens": stats["cache_write_tokens"],
        "total_tokens": (
            stats["input_tokens"]
            + stats["output_tokens"]
            + stats["cache_read_tokens"]
            + stats["cache_write_tokens"]
        ),
        "request_count": stats["request_count"],
    }


def _extract_claude_session_usage(
    session_id: str,
    *,
    log_path: Path | None,
    search_root: Path | None,
) -> UsageSnapshot:
    logs = find_claude_session_logs(
        session_id, search_root, main_log_path=log_path
    )
    if not logs["main"]:
        return _missing_snapshot(
            "claude",
            session_id,
            source_path=str(log_path) if log_path is not None else None,
            missing_reason="log_not_found",
        )
    scope_stats = {scope: _empty_scope_stats() for scope in _CLAUDE_SCOPES}
    has_in = has_out = has_read = has_write = False
    unknown_count = 0
    deduped_request_count = 0
    file_errors: list[str] = []
    detected_model: str | None = None
    prior_seen_ids: set[str] = set()

    files_by_scope: dict[str, list[Path]] = {
        "main": list(logs["main"]),
        "subagents": sorted(logs["subagents"], key=str),
        "teammates": sorted(logs["teammates"], key=str),
    }
    for scope in _CLAUDE_SCOPES:
        for path in files_by_scope[scope]:
            try:
                converted = convert_claude_native_logs(
                    run_id=session_id,
                    model_revision="unknown",
                    price_version=PRICE_VERSION,
                    session_jsonl_paths=(path,),
                )
            except Exception as exc:
                file_errors.append(
                    f"{scope}_conversion_error:{type(exc).__name__}"
                )
                continue
            alias_warnings: list[str] = []
            alias_by_req_id = _claude_request_alias_map(path, alias_warnings)
            if alias_warnings:
                file_errors.append(f"{scope}_corrupt_log:{path.name}")
            file_seen_ids: set[str] = set()
            stats = scope_stats[scope]
            for row in converted.physical_requests:
                raw_req_id = row.get("provider_request_id")
                if (
                    isinstance(raw_req_id, str)
                    and raw_req_id.strip()
                    and not raw_req_id.strip().startswith("line-")
                ):
                    req_id = raw_req_id.strip()
                    keys = set(alias_by_req_id.get(req_id) or {req_id})
                    keys.add(req_id)
                    if keys & prior_seen_ids:
                        deduped_request_count += 1
                        continue
                    file_seen_ids.update(keys)
                mid = row.get("model_id")
                if (
                    detected_model is None
                    and isinstance(mid, str)
                    and mid.strip()
                    and mid.strip().lower() != "unknown"
                ):
                    detected_model = mid.strip()
                usage_raw = row.get("usage")
                u = usage_raw if isinstance(usage_raw, Mapping) else {}
                raw_in = non_neg_int(u.get("input_tokens"))
                raw_out = non_neg_int(u.get("output_tokens"))
                raw_read = non_neg_int(u.get("cache_read_tokens"))
                raw_write = non_neg_int(u.get("cache_write_tokens"))
                includes_cache = bool(u.get("input_includes_cache"))
                if (
                    row.get("status") == "unknown"
                    or raw_in is None
                    or raw_out is None
                ):
                    unknown_count += 1
                if raw_in is not None:
                    non_cached_in = (
                        max(0, raw_in - (raw_read or 0) - (raw_write or 0))
                        if includes_cache
                        else raw_in
                    )
                    stats["input_tokens"] += non_cached_in
                    has_in = True
                if raw_out is not None:
                    stats["output_tokens"] += raw_out
                    has_out = True
                if raw_read is not None:
                    stats["cache_read_tokens"] += raw_read
                    has_read = True
                if raw_write is not None:
                    stats["cache_write_tokens"] += raw_write
                    has_write = True
                stats["request_count"] += 1
            prior_seen_ids.update(file_seen_ids)

    scope_breakdown: dict[str, Any] = {}
    for scope in _CLAUDE_SCOPES:
        stats = scope_stats[scope]
        scope_breakdown[scope] = {
            "input_tokens": stats["input_tokens"],
            "output_tokens": stats["output_tokens"],
            "cache_read_tokens": stats["cache_read_tokens"],
            "cache_write_tokens": stats["cache_write_tokens"],
            "total_tokens": (
                stats["input_tokens"]
                + stats["output_tokens"]
                + stats["cache_read_tokens"]
                + stats["cache_write_tokens"]
            ),
            "request_count": stats["request_count"],
        }
    scope_breakdown["subagent_file_count"] = len(logs["subagents"])
    scope_breakdown["teammate_file_count"] = len(logs["teammates"])
    scope_breakdown["deduped_request_count"] = deduped_request_count

    in_sum = sum(stats["input_tokens"] for stats in scope_stats.values())
    out_sum = sum(stats["output_tokens"] for stats in scope_stats.values())
    read_sum = sum(
        stats["cache_read_tokens"] for stats in scope_stats.values()
    )
    write_sum = sum(
        stats["cache_write_tokens"] for stats in scope_stats.values()
    )
    request_count = sum(
        stats["request_count"] for stats in scope_stats.values()
    )
    source_path = str(logs["main"][0])

    if request_count == 0 or (not has_in and not has_out):
        reasons: list[str] = [
            "no_usage_records" if request_count == 0 else "all_requests_unknown"
        ]
        reasons.extend(file_errors)
        return UsageSnapshot(
            host="claude",
            session_id=session_id,
            source_path=source_path,
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            model=detected_model,
            usage_coverage="missing",
            missing_reason=";".join(reasons),
            scope_breakdown=scope_breakdown,
        )

    input_tokens = in_sum if has_in else None
    output_tokens = out_sum if has_out else None
    cache_read_tokens = read_sum if has_read else None
    cache_write_tokens = write_sum if has_write else None
    total_tokens = (
        input_tokens
        + output_tokens
        + (cache_read_tokens or 0)
        + (cache_write_tokens or 0)
        if (input_tokens is not None and output_tokens is not None)
        else None
    )

    if (
        unknown_count > 0
        or file_errors
        or input_tokens is None
        or output_tokens is None
    ):
        partial_reasons: list[str] = []
        if unknown_count > 0:
            partial_reasons.append(f"partial_unknown_requests:{unknown_count}")
        partial_reasons.extend(file_errors)
        if input_tokens is None or output_tokens is None:
            partial_reasons.append("incomplete_token_fields")
        coverage: Literal["full", "partial", "missing"] = "partial"
        missing_reason: str | None = ";".join(partial_reasons)
    else:
        coverage = "full"
        missing_reason = None

    return UsageSnapshot(
        host="claude",
        session_id=session_id,
        source_path=source_path,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=None,
        total_tokens=total_tokens,
        model=detected_model,
        usage_coverage=coverage,
        missing_reason=missing_reason,
        scope_breakdown=scope_breakdown,
    )


def _extract_codex_or_dsh_usage(
    norm_host: str,
    session_id: str,
    source_target: Path,
    read_target: Path,
) -> UsageSnapshot:
    try:
        if norm_host == "codex":
            converted = convert_codex_native_logs(
                run_id=session_id,
                model_revision="unknown",
                price_version=PRICE_VERSION,
                rollout_jsonl_paths=(read_target,),
            )
        else:
            converted = convert_dsh_native_logs(
                run_id=session_id,
                model_revision="unknown",
                price_version=PRICE_VERSION,
                session_jsonl_paths=(read_target,),
            )
    except Exception as exc:
        return _missing_snapshot(
            norm_host,
            session_id,
            source_path=str(source_target),
            missing_reason=f"conversion_error:{type(exc).__name__}",
        )

    in_sum = out_sum = read_sum = write_sum = 0
    has_in = has_out = has_read = has_write = False
    unknown_count = 0
    detected_model: str | None = None

    for row in converted.physical_requests:
        mid = row.get("model_id")
        if (
            detected_model is None
            and isinstance(mid, str)
            and mid.strip()
            and mid.strip().lower() != "unknown"
        ):
            detected_model = mid.strip()
        usage_raw = row.get("usage")
        u = usage_raw if isinstance(usage_raw, Mapping) else {}
        raw_in = non_neg_int(u.get("input_tokens"))
        raw_out = non_neg_int(u.get("output_tokens"))
        raw_read = non_neg_int(u.get("cache_read_tokens"))
        raw_write = non_neg_int(u.get("cache_write_tokens"))
        includes_cache = bool(u.get("input_includes_cache"))
        if row.get("status") == "unknown" or raw_in is None or raw_out is None:
            unknown_count += 1
        if raw_in is not None:
            non_cached_in = (
                max(0, raw_in - (raw_read or 0) - (raw_write or 0))
                if includes_cache
                else raw_in
            )
            in_sum += non_cached_in
            has_in = True
        if raw_out is not None:
            out_sum += raw_out
            has_out = True
        if raw_read is not None:
            read_sum += raw_read
            has_read = True
        if raw_write is not None:
            write_sum += raw_write
            has_write = True

    reasoning_tokens: int | None = None
    if norm_host == "codex":
        scan_model, reasoning_tokens = _scan_codex_supplemental(
            read_target, need_model=detected_model is None
        )
        if detected_model is None:
            detected_model = scan_model
    else:
        scan_model, reasoning_tokens = _scan_dsh_supplemental(
            read_target, need_model=detected_model is None
        )
        if detected_model is None:
            detected_model = scan_model

    if not converted.physical_requests:
        return _missing_snapshot(
            norm_host,
            session_id,
            source_path=str(source_target),
            missing_reason="no_usage_records",
            model=detected_model,
        )
    if not has_in and not has_out:
        return _missing_snapshot(
            norm_host,
            session_id,
            source_path=str(source_target),
            missing_reason="all_requests_unknown",
            model=detected_model,
        )

    input_tokens = in_sum if has_in else None
    output_tokens = out_sum if has_out else None
    cache_read_tokens = read_sum if has_read else None
    cache_write_tokens = write_sum if has_write else None
    total_tokens = (
        input_tokens
        + output_tokens
        + (cache_read_tokens or 0)
        + (cache_write_tokens or 0)
        if (input_tokens is not None and output_tokens is not None)
        else None
    )

    if unknown_count > 0:
        coverage: Literal["full", "partial", "missing"] = "partial"
        missing_reason: str | None = f"partial_unknown_requests:{unknown_count}"
    elif input_tokens is None or output_tokens is None:
        coverage = "partial"
        missing_reason = "incomplete_token_fields"
    else:
        coverage = "full"
        missing_reason = None

    return UsageSnapshot(
        host=norm_host,
        session_id=session_id,
        source_path=str(source_target),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        model=detected_model,
        usage_coverage=coverage,
        missing_reason=missing_reason,
    )


def _extract_dsh_session_usage(
    session_id: str, target: Path
) -> UsageSnapshot:
    if _is_zstd_path(target):
        main_text, err = _decompress_dsh_zstd(target)
        if err is not None or main_text is None:
            return _missing_snapshot(
                "dsh",
                session_id,
                source_path=str(target),
                missing_reason=err or "zstd_decompress_error",
            )
        main_header_id: str | None = None
        for raw_line in main_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                header_obj = json.loads(stripped)
            except json.JSONDecodeError:
                header_obj = None
            if isinstance(header_obj, dict):
                main_header_id, _ = _extract_dsh_header_ids(header_obj)
            break
    else:
        main_text = None
        main_header_id = None

    child_logs, scan_warnings = _discover_dsh_child_session_logs(
        target,
        session_id,
        main_header_id=main_header_id,
        read_main_header=main_text is None,
    )

    main_res, main_err = _extract_dsh_single_file(
        target, session_id, preloaded_text=main_text
    )
    if main_err is not None or main_res is None:
        if not child_logs:
            return _missing_snapshot(
                "dsh",
                session_id,
                source_path=str(target),
                missing_reason=main_err or "conversion_error",
            )
        file_errors = [f"main_{main_err or 'conversion_error'}"]
        main_stats = _empty_scope_stats()
    else:
        file_errors = []
        main_stats = main_res["stats"]
    file_errors.extend(scan_warnings)

    sub_stats = _empty_scope_stats()
    if main_res is not None:
        has_in = main_res["has_in"]
        has_out = main_res["has_out"]
        has_read = main_res["has_read"]
        has_write = main_res["has_write"]
        unknown_count = main_res["unknown_count"]
        reasoning_sum = main_res["reasoning_tokens"]
        has_reasoning = reasoning_sum is not None
        if reasoning_sum is None:
            reasoning_sum = 0
        detected_model = main_res["model"]
    else:
        has_in = has_out = has_read = has_write = False
        unknown_count = 0
        reasoning_sum = 0
        has_reasoning = False
        detected_model = None

    for child_path in child_logs:
        child_res, child_err = _extract_dsh_single_file(
            child_path, session_id
        )
        if child_err is not None or child_res is None:
            label = _dsh_candidate_label(child_path, target.parent)
            file_errors.append(
                f"subagents_error:{label}:{child_err or 'conversion_error'}"
            )
            continue
        child_stats = child_res["stats"]
        for field in (
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "request_count",
        ):
            sub_stats[field] += child_stats[field]
        has_in = has_in or child_res["has_in"]
        has_out = has_out or child_res["has_out"]
        has_read = has_read or child_res["has_read"]
        has_write = has_write or child_res["has_write"]
        unknown_count += child_res["unknown_count"]
        if child_res["reasoning_tokens"] is not None:
            reasoning_sum += child_res["reasoning_tokens"]
            has_reasoning = True
        if detected_model is None and child_res["model"] is not None:
            detected_model = child_res["model"]

    if not child_logs:
        scope_breakdown: dict[str, Any] | None = None
    else:
        scope_breakdown = {
            "main": _format_scope_bucket(main_stats),
            "subagents": _format_scope_bucket(sub_stats),
            "teammates": _format_scope_bucket(_empty_scope_stats()),
            "subagent_file_count": len(child_logs),
            "teammate_file_count": 0,
            "deduped_request_count": 0,
        }

    in_sum = main_stats["input_tokens"] + sub_stats["input_tokens"]
    out_sum = main_stats["output_tokens"] + sub_stats["output_tokens"]
    read_sum = main_stats["cache_read_tokens"] + sub_stats["cache_read_tokens"]
    write_sum = (
        main_stats["cache_write_tokens"] + sub_stats["cache_write_tokens"]
    )
    total_requests = main_stats["request_count"] + sub_stats["request_count"]

    if total_requests == 0:
        return UsageSnapshot(
            host="dsh",
            session_id=session_id,
            source_path=str(target),
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            model=detected_model,
            usage_coverage="missing",
            missing_reason=";".join(["no_usage_records", *file_errors]),
            scope_breakdown=scope_breakdown,
        )
    if not has_in and not has_out:
        return UsageSnapshot(
            host="dsh",
            session_id=session_id,
            source_path=str(target),
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            model=detected_model,
            usage_coverage="missing",
            missing_reason=";".join(["all_requests_unknown", *file_errors]),
            scope_breakdown=scope_breakdown,
        )

    input_tokens = in_sum if has_in else None
    output_tokens = out_sum if has_out else None
    cache_read_tokens = read_sum if has_read else None
    cache_write_tokens = write_sum if has_write else None
    reasoning_tokens = reasoning_sum if has_reasoning else None
    total_tokens = (
        input_tokens
        + output_tokens
        + (cache_read_tokens or 0)
        + (cache_write_tokens or 0)
        if (input_tokens is not None and output_tokens is not None)
        else None
    )

    partial_reasons: list[str] = []
    if unknown_count > 0:
        partial_reasons.append(f"partial_unknown_requests:{unknown_count}")
    partial_reasons.extend(file_errors)
    if input_tokens is None or output_tokens is None:
        partial_reasons.append("incomplete_token_fields")
    if partial_reasons:
        coverage: Literal["full", "partial", "missing"] = "partial"
        missing_reason: str | None = ";".join(partial_reasons)
    else:
        coverage = "full"
        missing_reason = None

    return UsageSnapshot(
        host="dsh",
        session_id=session_id,
        source_path=str(target),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        model=detected_model,
        usage_coverage=coverage,
        missing_reason=missing_reason,
        scope_breakdown=scope_breakdown,
    )


def _from_host_usage(snapshot: HostUsageSnapshot) -> UsageSnapshot:
    has_counts = (
        snapshot.measurement_kind != "unavailable"
        and snapshot.metadata.get("native_usage_records") != 0
    )
    missing_reason = None
    if not has_counts:
        missing_reason = "no_usage_records" if snapshot.source_path else "log_not_found"
    return UsageSnapshot(
        host=snapshot.host,
        session_id=snapshot.conversation_id,
        source_path=snapshot.source_path,
        input_tokens=snapshot.input_tokens if has_counts else None,
        output_tokens=snapshot.output_tokens if has_counts else None,
        cache_read_tokens=snapshot.cache_read_tokens if has_counts else None,
        cache_write_tokens=snapshot.cache_write_tokens if has_counts else None,
        reasoning_tokens=snapshot.reasoning_tokens if has_counts else None,
        total_tokens=(
            snapshot.input_tokens + snapshot.output_tokens
            + snapshot.cache_read_tokens + snapshot.cache_write_tokens
            if has_counts else None
        ),
        model=snapshot.model_id,
        usage_coverage=snapshot.usage_coverage,
        missing_reason=missing_reason,
        per_model_usage={model: dict(counts) for model, counts in snapshot.per_model_usage.items()},
        measurement_kind=snapshot.measurement_kind,
        pricing_confidence=snapshot.pricing_confidence,
        estimation_method=snapshot.metadata.get("estimation_method"),
    )


def extract_session_usage(
    host: str,
    session_id: str,
    *,
    log_path: Path | str | None = None,
    search_root: Path | str | None = None,
) -> UsageSnapshot:
    """Extract session counters. For Antigravity and Cursor, search_root is the home directory."""
    norm_host = host.strip().lower() if isinstance(host, str) else ""
    if norm_host not in PRODUCT_HOSTS:
        raise ValueError(f"Unsupported host: {host!r}")
    if norm_host in {"antigravity", "cursor"}:
        reader = AntigravityUsageReader() if norm_host == "antigravity" else CursorUsageReader()
        return _from_host_usage(reader.extract_usage(
            conversation_id=session_id,
            transcript_path=str(Path(log_path).expanduser()) if log_path is not None else None,
            home=Path(search_root).expanduser() if search_root is not None else None,
        ))
    target = (
        Path(log_path)
        if log_path is not None
        else _discover_log(norm_host, session_id, search_root)
    )
    if target is None or not target.is_file():
        return _missing_snapshot(
            norm_host,
            session_id,
            source_path=str(target) if target is not None else None,
            missing_reason="log_not_found",
        )
    if norm_host == "claude":
        return _extract_claude_session_usage(
            session_id, log_path=target, search_root=search_root
        )
    if norm_host == "dsh":
        return _extract_dsh_session_usage(session_id, target)
    return _extract_codex_or_dsh_usage(norm_host, session_id, target, target)


def diff_usage(
    current: UsageSnapshot,
    baseline: UsageSnapshot | Mapping[str, Any] | None,
) -> UsageSnapshot:
    if baseline is None:
        return current

    def _get_base(key: str) -> Any:
        if isinstance(baseline, UsageSnapshot):
            return getattr(baseline, key)
        return baseline.get(key)

    base_kind = _get_base("measurement_kind")
    if {base_kind, current.measurement_kind} == {"measured", "estimated"}:
        return current

    deltas: dict[str, int | None] = {}
    for field in (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    ):
        cur = getattr(current, field)
        if cur is None:
            deltas[field] = None
            continue
        base = non_neg_int(_get_base(field))
        deltas[field] = max(0, cur - base) if base is not None else cur

    d_in = deltas["input_tokens"]
    d_out = deltas["output_tokens"]
    total_tokens = (
        d_in
        + d_out
        + (deltas["cache_read_tokens"] or 0)
        + (deltas["cache_write_tokens"] or 0)
        if (d_in is not None and d_out is not None)
        else None
    )

    base_scope = _get_base("scope_breakdown")
    if current.scope_breakdown is None:
        scope_breakdown = None
    elif isinstance(base_scope, Mapping):
        scope_breakdown = _diff_scope_breakdown(
            current.scope_breakdown, base_scope
        )
    else:
        scope_breakdown = _copy_scope_breakdown(current.scope_breakdown)

    per_model_usage = current.per_model_usage
    base_models = _get_base("per_model_usage")
    if per_model_usage is not None and isinstance(base_models, Mapping):
        per_model_usage = {}
        for model, counts in current.per_model_usage.items():
            base_counts = base_models.get(model)
            if not isinstance(base_counts, Mapping):
                base_counts = {}
            model_delta = {
                key: max(0, count - (non_neg_int(base_counts.get(key)) or 0))
                for key, count in counts.items()
            }
            if any(model_delta.values()):
                per_model_usage[model] = model_delta

    return replace(
        current,
        input_tokens=d_in,
        output_tokens=d_out,
        cache_read_tokens=deltas["cache_read_tokens"],
        cache_write_tokens=deltas["cache_write_tokens"],
        reasoning_tokens=deltas["reasoning_tokens"],
        total_tokens=total_tokens,
        scope_breakdown=scope_breakdown,
        per_model_usage=per_model_usage,
    )


def _copy_scope_breakdown(
    breakdown: Mapping[str, Any]
) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, value in breakdown.items():
        copied[key] = dict(value) if isinstance(value, Mapping) else value
    return copied


def _diff_scope_breakdown(
    current_scope: Mapping[str, Any],
    baseline_scope: Mapping[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scope in _CLAUDE_SCOPES:
        cur_raw = current_scope.get(scope)
        cur = cur_raw if isinstance(cur_raw, Mapping) else {}
        base_raw = baseline_scope.get(scope)
        base = base_raw if isinstance(base_raw, Mapping) else {}
        counts: dict[str, int] = {}
        for field in (
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "request_count",
        ):
            cur_val = non_neg_int(cur.get(field)) or 0
            base_val = non_neg_int(base.get(field)) or 0
            counts[field] = max(0, cur_val - base_val)
        result[scope] = {
            "input_tokens": counts["input_tokens"],
            "output_tokens": counts["output_tokens"],
            "cache_read_tokens": counts["cache_read_tokens"],
            "cache_write_tokens": counts["cache_write_tokens"],
            "total_tokens": (
                counts["input_tokens"]
                + counts["output_tokens"]
                + counts["cache_read_tokens"]
                + counts["cache_write_tokens"]
            ),
            "request_count": counts["request_count"],
        }
    for key in (
        "subagent_file_count",
        "teammate_file_count",
        "deduped_request_count",
    ):
        if key in current_scope:
            result[key] = current_scope[key]
    return result


def _validate_token_count(value: Any, name: str) -> None:
    if value is None:
        return
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")


def estimate_cost_usd(
    model: str | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    pricing_version: str = PRICE_VERSION,
) -> tuple[float | None, str]:
    for name, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("cache_read_tokens", cache_read_tokens),
        ("cache_write_tokens", cache_write_tokens),
    ):
        _validate_token_count(value, name)
    if (
        model is None
        or not isinstance(model, str)
        or not model.strip()
        or input_tokens is None
        or output_tokens is None
    ):
        return (None, pricing_version)
    price = _lookup_model_price(model, pricing_version)
    if price is None:
        return (None, pricing_version)
    cost = (
        input_tokens * price.input_per_1m
        + output_tokens * price.output_per_1m
        + (cache_read_tokens or 0) * price.cache_read_per_1m
        + (cache_write_tokens or 0) * price.cache_write_per_1m
    ) / 1_000_000.0
    return (round(cost, 8), price.price_version)


__all__ = [
    "CostEstimate",
    "DEFAULT_PRICING_TABLE",
    "DEFAULT_USD_TO_CNY",
    "LITELLM_PRICING_URL",
    "PRICE_VERSION",
    "PRICING_CACHE_FILENAME",
    "UsageSnapshot",
    "diff_usage",
    "estimate_cost_dual",
    "estimate_cost_usd",
    "extract_session_usage",
    "find_claude_session_log",
    "find_claude_session_logs",
    "find_codex_session_log",
    "find_dsh_child_session_logs",
    "find_dsh_session_log",
    "get_usd_to_cny_rate",
    "maybe_refresh_litellm_pricing_async",
    "pricing_cache_path",
    "refresh_litellm_pricing_cache",
    "resolve_model_price",
    "usd_to_cny",
]
