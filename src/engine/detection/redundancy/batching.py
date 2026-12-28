from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, TypeVar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IntentBatchConfig:
    enabled: bool = True
    max_items: int = 16
    max_payload_chars: int = 24_000
    checklist_max_items: int = 8
    session_concurrency: int = 2
    global_concurrency: int = 4


@dataclass(frozen=True)
class IntentMappingCase:
    candidate_id: str
    action_summary: str
    intent_prefix_hash: str
    checklist_fingerprint: str
    order: int
    candidate_kind: str = ""


def _read_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    logger.warning("invalid boolean configuration; name=%s", name)
    return default


def _read_positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("invalid integer configuration; name=%s", name)
        return default
    if value < 1:
        logger.warning("configuration must be positive; name=%s", name)
        return default
    return value


def load_intent_batch_config(
    env: Mapping[str, str] | None = None,
) -> IntentBatchConfig:
    values = os.environ if env is None else env
    enabled = _read_bool(values, "REDUNDANCY_LLM_BATCH_ENABLED", True)
    max_items = _read_positive_int(values, "REDUNDANCY_LLM_BATCH_SIZE", 16)
    checklist_max_items = _read_positive_int(
        values, "REDUNDANCY_LLM_CHECKLIST_BATCH_SIZE", 8
    )
    batch_enabled_raw = values.get("REDUNDANCY_LLM_BATCH_ENABLED")
    explicitly_disabled = batch_enabled_raw is not None and (
        batch_enabled_raw.strip().lower() in {"0", "false", "no", "off"}
    )
    if explicitly_disabled:
        max_items = 1
        checklist_max_items = 1
    return IntentBatchConfig(
        enabled=enabled,
        max_items=max_items,
        max_payload_chars=_read_positive_int(
            values, "REDUNDANCY_LLM_BATCH_MAX_PAYLOAD_CHARS", 24_000
        ),
        checklist_max_items=checklist_max_items,
        session_concurrency=_read_positive_int(
            values, "REDUNDANCY_LLM_SESSION_CONCURRENCY", 2
        ),
        global_concurrency=_read_positive_int(
            values, "REDUNDANCY_LLM_GLOBAL_CONCURRENCY", 4
        ),
    )


T = TypeVar("T")


def _split_by_limits(
    items: Sequence[T],
    *,
    max_items: int,
    max_payload_chars: int,
    size_of: Callable[[T], int],
) -> list[list[T]]:
    batches: list[list[T]] = []
    current: list[T] = []
    current_chars = 0
    for item in items:
        item_chars = size_of(item)
        would_overflow = current and (
            len(current) >= max_items
            or current_chars + item_chars > max_payload_chars
        )
        if would_overflow:
            batches.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += item_chars
    if current:
        batches.append(current)
    return batches


def split_mapping_cases(
    cases: Iterable[IntentMappingCase],
    config: IntentBatchConfig,
) -> list[list[IntentMappingCase]]:
    ordered = sorted(cases, key=lambda case: case.order)
    if any(case.candidate_kind == "permission_wait" for case in ordered):
        raise ValueError("permission_wait candidates must not reach semantic batching")

    grouped: dict[tuple[str, str], list[IntentMappingCase]] = {}
    for case in ordered:
        key = (case.intent_prefix_hash, case.checklist_fingerprint)
        grouped.setdefault(key, []).append(case)

    batches: list[list[IntentMappingCase]] = []
    for group in grouped.values():
        batches.extend(
            _split_by_limits(
                group,
                max_items=config.max_items,
                max_payload_chars=config.max_payload_chars,
                size_of=lambda case: len(case.action_summary),
            )
        )
    return batches
