"""Authoritative three-schedule billing aggregation for RQ4 runs.

The module is pure read-only: it never mutates caller rows or run directories.
Physical attempts are normalized through
:func:`src.engine.modeling.metrics.rq4_accounting.normalize_usage` and priced
exclusively through strict exact ``(model_id, price_version)`` lookups in the
three frozen pricing tables (``v1``, ``v2_ds_public_peak`` and
``v2_ds_public_offpeak``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.engine.modeling.metrics.rq4_accounting import (
    ModelPrice,
    NormalizedUsage,
    PricingTable,
    RawUsageRecord,
    UsageRole,
    normalize_usage,
)

__all__ = [
    "compute_authoritative_billing_rows",
    "compute_authoritative_run_billing",
    "load_authoritative_pricing",
]

_PRICING_FILES: tuple[tuple[str, str, str], ...] = (
    ("pricing_v1", "pricing_v1.json", "v1"),
    ("ds_peak", "pricing_v2_ds_public_peak.json", "v2_ds_public_peak"),
    ("ds_offpeak", "pricing_v2_ds_public_offpeak.json", "v2_ds_public_offpeak"),
)
_SCENARIO_PRICE_VERSIONS: tuple[tuple[str, str], ...] = tuple(
    (scenario, version) for scenario, _filename, version in _PRICING_FILES
)

_USAGE_COLUMNS: tuple[str, ...] = (
    "non_cached_input_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "output_tokens",
)

_SEMANTIC_ROLES: frozenset[UsageRole] = frozenset(
    {UsageRole.TOOL_INTENT, UsageRole.TOOL_F6}
)
_AUX_ROLES: frozenset[UsageRole] = frozenset(
    {
        UsageRole.BASELINE_SUPERVISOR,
        UsageRole.BASELINE_COACT,
        UsageRole.BASELINE_MWL,
        UsageRole.BASELINE_GRAPHECTORY,
    }
)


# ---------------------------------------------------------------------------
# Pricing table loading
# ---------------------------------------------------------------------------


def _numeric_price(
    entry: Mapping[str, Any],
    field_name: str,
    *,
    filename: str,
    model_id: str,
    default: float | None = None,
) -> float:
    if field_name not in entry or entry.get(field_name) is None:
        if default is not None:
            return default
        raise ValueError(f"pricing entry missing {field_name}: {filename}:{model_id}")
    value = entry[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"pricing entry {field_name} is not numeric: {filename}:{model_id}"
        )
    return float(value)


def load_authoritative_pricing(pricing_dir: Path) -> dict[str, PricingTable]:
    """Load the three frozen pricing JSON files into strict lookup tables."""
    base_dir = Path(pricing_dir)
    tables: dict[str, PricingTable] = {}
    for scenario, filename, expected_version in _PRICING_FILES:
        path = base_dir / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"pricing file is not a JSON object: {filename}")
        declared_version = data.get("price_version")
        if declared_version is not None and declared_version != expected_version:
            raise ValueError(
                f"pricing file {filename} declares price_version "
                f"{declared_version!r}, expected {expected_version!r}"
            )
        models = data.get("models")
        if not isinstance(models, Mapping) or not models:
            raise ValueError(f"pricing file has no models mapping: {filename}")
        prices: list[ModelPrice] = []
        for model_id, entry in models.items():
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError(f"pricing file has invalid model id: {filename}")
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"pricing entry is not an object: {filename}:{model_id}"
                )
            entry_version = entry.get("price_version")
            if entry_version is not None and entry_version != expected_version:
                raise ValueError(
                    f"pricing entry {filename}:{model_id} declares price_version "
                    f"{entry_version!r}, expected {expected_version!r}"
                )
            prices.append(
                ModelPrice(
                    model_id=model_id,
                    input_per_1m=_numeric_price(
                        entry, "input_per_1m", filename=filename, model_id=model_id
                    ),
                    output_per_1m=_numeric_price(
                        entry, "output_per_1m", filename=filename, model_id=model_id
                    ),
                    cache_read_per_1m=_numeric_price(
                        entry,
                        "cache_read_per_1m",
                        filename=filename,
                        model_id=model_id,
                    ),
                    cache_write_per_1m=_numeric_price(
                        entry,
                        "cache_write_per_1m",
                        filename=filename,
                        model_id=model_id,
                        default=0.0,
                    ),
                    price_version=expected_version,
                )
            )
        tables[scenario] = PricingTable(prices)
    return tables


# ---------------------------------------------------------------------------
# Attempt identity and row parsing
# ---------------------------------------------------------------------------


def _proxy_suffix(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    prefix = "proxy:"
    if text.startswith(prefix) and len(text) > len(prefix):
        return text[len(prefix) :]
    return None


def _structured_attempt_key(parts: Sequence[Any]) -> tuple[str | None, str | None]:
    if len(parts) != 4:
        return None, "attempt_id_shape"
    run_id, actor_id, request_id, attempt_no = parts
    if not (
        isinstance(run_id, str)
        and run_id
        and isinstance(actor_id, str)
        and actor_id
        and isinstance(request_id, str)
        and request_id
    ):
        return None, "attempt_id_component"
    if type(attempt_no) is not int or attempt_no < 1:
        return None, "attempt_no_invalid"
    proxy_suffix = _proxy_suffix(request_id)
    if proxy_suffix is not None:
        return proxy_suffix, None
    return (
        json.dumps(
            [run_id, actor_id, request_id, attempt_no],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        None,
    )


def _attempt_identity(row: Mapping[str, Any]) -> tuple[str | None, str | None]:
    provider_id = row.get("provider_request_id")
    proxy_provider = _proxy_suffix(provider_id)
    raw_attempt = row.get("attempt_id")

    if isinstance(raw_attempt, (list, tuple)):
        key, error = _structured_attempt_key(list(raw_attempt))
        if error is not None:
            return None, error
        return (proxy_provider or key), None

    if isinstance(raw_attempt, str):
        text = raw_attempt.strip()
        if text:
            if text.startswith("["):
                try:
                    parsed = json.loads(text)
                except ValueError:
                    return None, "attempt_id_not_json"
                if not isinstance(parsed, list):
                    return None, "attempt_id_not_json"
                key, error = _structured_attempt_key(parsed)
                if error is not None:
                    return None, error
                return (proxy_provider or key), None
            if proxy_provider is not None:
                return proxy_provider, None
            proxy_text = _proxy_suffix(text)
            return (proxy_text if proxy_text is not None else text), None
        # Empty attempt_id falls through to other stable identifiers.
    elif raw_attempt is not None:
        return None, "attempt_id_invalid"

    if proxy_provider is not None:
        return proxy_provider, None
    if isinstance(provider_id, str) and provider_id.strip():
        return provider_id.strip(), None
    request_id = row.get("request_id")
    if isinstance(request_id, str) and request_id.strip():
        proxy_request = _proxy_suffix(request_id)
        return (
            proxy_request if proxy_request is not None else request_id.strip()
        ), None
    return None, "missing_attempt_identity"


def _bool_flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    return bool(value)


def _raw_usage_cache_value(
    raw_usage: Mapping[str, Any], kind: str
) -> tuple[bool, Any]:
    if kind == "read":
        for key in (
            "prompt_cache_hit_tokens",
            "cache_read_input_tokens",
            "cache_read_tokens",
        ):
            if key in raw_usage:
                return True, raw_usage.get(key)
        for parent in ("prompt_tokens_details", "input_tokens_details"):
            nested = raw_usage.get(parent)
            if isinstance(nested, Mapping) and "cached_tokens" in nested:
                return True, nested.get("cached_tokens")
        return False, None
    for key in (
        "cache_creation_input_tokens",
        "cache_write_input_tokens",
        "cache_write_tokens",
    ):
        if key in raw_usage:
            return True, raw_usage.get(key)
    return False, None


def _record_status(raw_status: str) -> str:
    if raw_status in {"", "ok", "completed", "success"}:
        return "ok"
    if raw_status == "timeout":
        return "timeout"
    if raw_status in {"error", "failed", "cancelled"}:
        return "error"
    return "unknown"


def _missing_usage_reason(record: RawUsageRecord) -> str:
    missing: list[str] = []
    if record.input_tokens is None:
        missing.append("input")
    if record.output_tokens is None:
        missing.append("output")
    cache_missing = (
        record.cache_read_tokens is None and record.read_applicable
    ) or (record.cache_write_tokens is None and record.write_applicable)
    if cache_missing:
        missing.append("cache")
    if not missing:
        missing.append("usage")
    return "missing_" + "_".join(missing)


@dataclass(frozen=True)
class _ParsedRow:
    ledger: str
    index: int
    identity: str
    role_raw: Any
    role: UsageRole | None
    model_id: str | None
    revision: int
    pending: bool
    status: str
    usage_outcome: str
    usage_reason: str | None
    normalized: NormalizedUsage | None
    usage_signature: tuple[Any, ...]


def _parse_row(
    row: Mapping[str, Any],
    *,
    ledger: str,
    index: int,
    identity: str,
    issues: list[str],
) -> _ParsedRow | None:
    raw_lifecycle = row.get("lifecycle")
    if raw_lifecycle is None or (
        isinstance(raw_lifecycle, str) and not raw_lifecycle.strip()
    ):
        lifecycle: str | None = None
    elif isinstance(raw_lifecycle, str):
        lifecycle = raw_lifecycle.strip().lower()
        if lifecycle not in {"pending", "terminal"}:
            issues.append(
                f"unknown_lifecycle:{ledger}:row {index + 1}:{raw_lifecycle!r}"
            )
            return None
    else:
        issues.append(
            f"invalid_lifecycle:{ledger}:row {index + 1}:{raw_lifecycle!r}"
        )
        return None

    raw_revision = row.get("revision")
    revision_value: int | None
    if raw_revision is None:
        revision_value = None
    elif isinstance(raw_revision, bool):
        issues.append(
            f"invalid_revision:{ledger}:row {index + 1}:{raw_revision!r}"
        )
        return None
    elif type(raw_revision) is int:
        if raw_revision < 0:
            issues.append(
                f"invalid_revision:{ledger}:row {index + 1}:{raw_revision!r}"
            )
            return None
        revision_value = raw_revision
    elif isinstance(raw_revision, str) and raw_revision.strip().isdigit():
        revision_value = int(raw_revision.strip())
    else:
        issues.append(
            f"invalid_revision:{ledger}:row {index + 1}:{raw_revision!r}"
        )
        return None

    raw_status_value = row.get("status")
    if raw_status_value is None:
        raw_status = ""
    elif isinstance(raw_status_value, str):
        raw_status = raw_status_value.strip().lower()
    else:
        raw_status = str(raw_status_value).strip().lower()

    pending = (
        lifecycle == "pending"
        or revision_value == 0
        or raw_status == "pending"
    )
    if pending:
        revision = revision_value if revision_value is not None else 0
    else:
        revision = revision_value if revision_value is not None else 1

    raw_role = row.get("usage_role")
    if raw_role is None or (
        isinstance(raw_role, str) and not raw_role.strip()
    ):
        raw_role = row.get("role")
    role: UsageRole | None = None
    if isinstance(raw_role, UsageRole):
        role = raw_role
    elif isinstance(raw_role, str):
        text = raw_role.strip()
        if text:
            try:
                role = UsageRole(text)
            except ValueError:
                role = None

    model_id: str | None = None
    for key in (
        "model_id",
        "model_revision",
        "model",
        "resolved_model_id",
        "configured_model_id",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            model_id = value.strip()
            break

    raw_usage_obj = row.get("raw_usage")
    raw_usage = raw_usage_obj if isinstance(raw_usage_obj, Mapping) else None

    usage_block_obj = row.get("usage")
    if isinstance(usage_block_obj, Mapping):
        usage_block = usage_block_obj
        input_tokens = usage_block.get("input_tokens")
        output_tokens = usage_block.get("output_tokens")
        cache_read_tokens = usage_block.get("cache_read_tokens")
        cache_write_tokens = usage_block.get("cache_write_tokens")
        input_includes_cache = _bool_flag(
            usage_block.get("input_includes_cache"),
            _bool_flag(row.get("input_includes_cache"), False),
        )
        read_applicable = _bool_flag(
            usage_block.get("read_applicable"),
            _bool_flag(row.get("read_applicable"), True),
        )
        write_applicable = _bool_flag(
            usage_block.get("write_applicable"),
            _bool_flag(row.get("write_applicable"), True),
        )
    else:
        input_includes_cache = _bool_flag(
            row.get("input_includes_cache"), False
        )
        read_applicable = _bool_flag(row.get("read_applicable"), True)
        write_applicable = _bool_flag(row.get("write_applicable"), True)
        if input_includes_cache:
            if "prompt_tokens" in row:
                input_tokens = row.get("prompt_tokens")
            else:
                input_tokens = row.get("input_tokens")
        else:
            if "cache_miss_tokens" in row:
                input_tokens = row.get("cache_miss_tokens")
            elif "non_cached_input_tokens" in row:
                input_tokens = row.get("non_cached_input_tokens")
            elif "uncached_input_tokens" in row:
                input_tokens = row.get("uncached_input_tokens")
            else:
                input_tokens = row.get("input_tokens")
        if "completion_tokens" in row:
            output_tokens = row.get("completion_tokens")
        else:
            output_tokens = row.get("output_tokens")
        cache_read_tokens = row.get("cache_read_tokens")
        cache_write_tokens = row.get("cache_write_tokens")

    if raw_usage is not None:
        if cache_read_tokens is None:
            found, value = _raw_usage_cache_value(raw_usage, "read")
            if found:
                cache_read_tokens = value
        if cache_write_tokens is None:
            found, value = _raw_usage_cache_value(raw_usage, "write")
            if found:
                cache_write_tokens = value

    billing_unavailable = row.get("billing_available") is False
    raw_tuple = (
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        input_includes_cache,
        read_applicable,
        write_applicable,
    )
    usage_outcome = "unknown"
    usage_reason: str | None = None
    normalized: NormalizedUsage | None = None

    if billing_unavailable:
        usage_reason = "billing_unavailable"
    else:
        record = RawUsageRecord(
            role=role if role is not None else UsageRole.MAIN_AGENT,
            model_id=model_id or "",
            attempt_id=identity,
            status=_record_status(raw_status),  # type: ignore[arg-type]
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            input_includes_cache=input_includes_cache,
            read_applicable=read_applicable,
            write_applicable=write_applicable,
        )
        try:
            normalized_candidate = normalize_usage(record)
        except (ValueError, TypeError) as exc:
            usage_outcome = "invalid"
            usage_reason = str(exc) or "invalid_usage"
        else:
            if normalized_candidate.usage_known:
                usage_outcome = "known"
                normalized = normalized_candidate
            else:
                usage_outcome = "unknown"
                usage_reason = _missing_usage_reason(record)

    if billing_unavailable:
        usage_signature: tuple[Any, ...] = ("unavailable",)
    elif usage_outcome == "known" and normalized is not None:
        usage_signature = (
            "known",
            normalized.non_cached_input_tokens,
            normalized.cache_read_tokens,
            normalized.cache_write_tokens,
            normalized.output_tokens,
        )
    elif usage_outcome == "unknown":
        usage_signature = ("unknown", usage_reason, raw_tuple)
    else:
        usage_signature = ("invalid", usage_reason, raw_tuple)

    return _ParsedRow(
        ledger=ledger,
        index=index,
        identity=identity,
        role_raw=raw_role,
        role=role,
        model_id=model_id,
        revision=revision,
        pending=pending,
        status=raw_status,
        usage_outcome=usage_outcome,
        usage_reason=usage_reason,
        normalized=normalized,
        usage_signature=usage_signature,
    )


def _role_label(row: _ParsedRow) -> str:
    if row.role is not None:
        return row.role.value
    if row.role_raw is None:
        return "<missing>"
    return f"<invalid:{row.role_raw!r}>"


def _content_signature(row: _ParsedRow) -> tuple[Any, ...]:
    return (_role_label(row), row.model_id or "", row.usage_signature)


def _bucket_for_role(role: UsageRole) -> str | None:
    if role.is_host_task_role:
        return "M"
    if role in _SEMANTIC_ROLES:
        return "semantic"
    if role in _AUX_ROLES:
        return "aux"
    return None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _empty_stats() -> dict[str, int]:
    return {
        "attempt_count": 0,
        "known_usage_attempt_count": 0,
        "unknown_usage_attempt_count": 0,
        "non_cached_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def _record_known_usage(stats: dict[str, int], usage: NormalizedUsage) -> None:
    stats["attempt_count"] += 1
    stats["known_usage_attempt_count"] += 1
    stats["non_cached_input_tokens"] += usage.non_cached_input_tokens
    stats["cache_read_tokens"] += usage.cache_read_tokens
    stats["cache_write_tokens"] += usage.cache_write_tokens
    stats["output_tokens"] += usage.output_tokens
    stats["total_tokens"] += usage.total_tokens


def _record_unknown_usage(stats: dict[str, int]) -> None:
    stats["attempt_count"] += 1
    stats["unknown_usage_attempt_count"] += 1


@dataclass
class _AttemptGroup:
    identity: str
    physical: list[_ParsedRow] = field(default_factory=list)
    proxy: list[_ParsedRow] = field(default_factory=list)


@dataclass(frozen=True)
class _PricedAttempt:
    identity: str
    model_id: str | None
    bucket: str
    usage: NormalizedUsage | None


def compute_authoritative_billing_rows(
    *,
    physical_rows: Sequence[Mapping[str, Any]],
    proxy_rows: Sequence[Mapping[str, Any]],
    pricing_tables: Mapping[str, PricingTable],
    host: str,
    require_gateway: bool,
) -> dict[str, Any]:
    """Aggregate physical/proxy billing rows under all three frozen schedules."""
    return _compute_billing(
        physical_rows=physical_rows,
        proxy_rows=proxy_rows,
        pricing_tables=pricing_tables,
        host=host,
        require_gateway=require_gateway,
        extra_issues=(),
        file_incomplete=False,
    )


def _compute_billing(
    *,
    physical_rows: Sequence[Mapping[str, Any]],
    proxy_rows: Sequence[Mapping[str, Any]],
    pricing_tables: Mapping[str, PricingTable],
    host: str,
    require_gateway: bool,
    extra_issues: Sequence[str],
    file_incomplete: bool,
) -> dict[str, Any]:
    issues: list[str] = list(extra_issues)
    billing_complete = not file_incomplete
    usage_complete = not file_incomplete
    role_attribution_complete = True
    host_text = host.strip() if isinstance(host, str) else str(host or "").strip()
    host_label = host_text or "unknown"

    raw_row_count = len(physical_rows) + len(proxy_rows)
    if raw_row_count == 0:
        issues.append("no_billing_rows")
        billing_complete = False
        usage_complete = False

    parsed_rows: list[_ParsedRow] = []
    blocked_ids: dict[str, int] = {}
    for ledger, rows in (("physical", physical_rows), ("proxy", proxy_rows)):
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                issues.append(f"invalid_row:{ledger}:row {index + 1}:not_mapping")
                billing_complete = False
                usage_complete = False
                continue
            raw_status_value = row.get("status")
            if isinstance(raw_status_value, str):
                raw_status = raw_status_value.strip().lower()
            elif raw_status_value is None:
                raw_status = ""
            else:
                raw_status = str(raw_status_value).strip().lower()
            identity, identity_error = _attempt_identity(row)
            if identity_error == "missing_attempt_identity" or identity is None:
                if identity_error == "missing_attempt_identity":
                    issues.append(
                        f"missing_attempt_identity:{ledger}:row {index + 1}"
                    )
                else:
                    issues.append(
                        f"invalid_attempt_identity:{ledger}:row {index + 1}:"
                        f"{identity_error or 'invalid'}"
                    )
                billing_complete = False
                usage_complete = False
                continue
            if raw_status == "blocked_provider":
                blocked_ids[identity] = blocked_ids.get(identity, 0) + 1
                continue
            parsed = _parse_row(
                row,
                ledger=ledger,
                index=index,
                identity=identity,
                issues=issues,
            )
            if parsed is None:
                billing_complete = False
                usage_complete = False
                continue
            parsed_rows.append(parsed)

    proxy_host_rows_present = any(
        row.ledger == "proxy"
        and row.role is not None
        and row.role.is_host_task_role
        for row in parsed_rows
    )
    gateway_mode = bool(require_gateway) or proxy_host_rows_present
    billing_source = "gateway_proxy" if gateway_mode else "native_physical"
    if require_gateway and not proxy_host_rows_present and len(proxy_rows) == 0:
        issues.append(f"gateway_required_missing_proxy_rows:{host_label}")
        role_attribution_complete = False
        billing_complete = False

    groups: dict[str, _AttemptGroup] = {}
    group_order: list[str] = []
    for row in parsed_rows:
        group = groups.get(row.identity)
        if group is None:
            group = _AttemptGroup(identity=row.identity)
            groups[row.identity] = group
            group_order.append(row.identity)
        if row.ledger == "proxy":
            group.proxy.append(row)
        else:
            group.physical.append(row)

    physical_attempt_count = 0
    known_usage_attempt_count = 0
    unknown_usage_attempt_count = 0
    open_pending_count = 0
    duplicate_count = 0
    conflicts: list[dict[str, Any]] = []
    bucket_stats: dict[str, dict[str, int]] = {
        "M": _empty_stats(),
        "semantic": _empty_stats(),
        "aux": _empty_stats(),
    }
    role_stats: dict[str, dict[str, int]] = {}
    usage_totals: dict[str, int] = {column: 0 for column in _USAGE_COLUMNS}
    priced_attempts: list[_PricedAttempt] = []

    for identity in group_order:
        group = groups[identity]
        physical_attempt_count += 1

        if gateway_mode and group.physical and not group.proxy:
            host_roles = sorted(
                {
                    row.role.value
                    for row in group.physical
                    if row.role is not None and row.role.is_host_task_role
                }
            )
            if host_roles:
                issues.append(
                    f"uncovered_native_host_usage:{identity}:"
                    f"{','.join(host_roles)}"
                )
                role_attribution_complete = False
                billing_complete = False

        rows_all = [*group.physical, *group.proxy]
        pending_rows = [row for row in rows_all if row.pending]
        terminal_rows = [row for row in rows_all if not row.pending]

        if not terminal_rows:
            if pending_rows:
                open_pending_count += 1
                billing_complete = False
                usage_complete = False
                issues.append(f"open_pending_attempt:{identity}")
            continue

        max_revision = max(row.revision for row in terminal_rows)
        top_rows = [
            row for row in terminal_rows if row.revision == max_revision
        ]
        first_signature = _content_signature(top_rows[0])
        if any(
            _content_signature(row) != first_signature
            for row in top_rows[1:]
        ):
            conflicts.append(
                {
                    "attempt_id": identity,
                    "revision": max_revision,
                    "ledgers": sorted({row.ledger for row in top_rows}),
                    "roles": sorted({_role_label(row) for row in top_rows}),
                    "model_ids": sorted({row.model_id or "" for row in top_rows}),
                    "usage_outcomes": sorted(
                        {row.usage_outcome for row in top_rows}
                    ),
                    "reason": "same_revision_conflict",
                }
            )
            billing_complete = False
            usage_complete = False
            unknown_usage_attempt_count += 1
            issues.append(f"conflict:{identity}:revision={max_revision}")
            continue

        duplicate_count += len(top_rows) - 1
        preferred_ledger = "proxy" if gateway_mode else "physical"
        preferred_rows = [
            row for row in top_rows if row.ledger == preferred_ledger
        ]
        representative = (
            preferred_rows[0] if preferred_rows else top_rows[0]
        )

        if representative.role is None:
            label = (
                "<missing>"
                if representative.role_raw is None
                else str(representative.role_raw)
            )
            issues.append(f"unattributed_role:{identity}:{label}")
            role_attribution_complete = False
            billing_complete = False
            usage_complete = False
            unknown_usage_attempt_count += 1
            continue

        bucket = _bucket_for_role(representative.role)
        if bucket is None:
            issues.append(
                f"unattributed_role:{identity}:{representative.role.value}"
            )
            role_attribution_complete = False
            billing_complete = False
            usage_complete = False
            unknown_usage_attempt_count += 1
            continue

        role_bucket_stats = role_stats.setdefault(
            representative.role.value, _empty_stats()
        )
        bucket_entry = bucket_stats[bucket]
        if (
            representative.usage_outcome == "known"
            and representative.normalized is not None
        ):
            known_usage_attempt_count += 1
            _record_known_usage(role_bucket_stats, representative.normalized)
            _record_known_usage(bucket_entry, representative.normalized)
            for column in _USAGE_COLUMNS:
                usage_totals[column] += getattr(
                    representative.normalized, column
                )
            priced_attempts.append(
                _PricedAttempt(
                    identity=identity,
                    model_id=representative.model_id,
                    bucket=bucket,
                    usage=representative.normalized,
                )
            )
        else:
            unknown_usage_attempt_count += 1
            usage_complete = False
            _record_unknown_usage(role_bucket_stats)
            _record_unknown_usage(bucket_entry)
            issues.append(
                f"unknown_usage:{identity}:"
                f"{representative.usage_reason or 'unknown'}"
            )
            priced_attempts.append(
                _PricedAttempt(
                    identity=identity,
                    model_id=representative.model_id,
                    bucket=bucket,
                    usage=None,
                )
            )

    if not usage_complete or not role_attribution_complete or file_incomplete:
        billing_complete = False

    usage = {
        "non_cached_input_tokens": usage_totals["non_cached_input_tokens"],
        "cache_read_tokens": usage_totals["cache_read_tokens"],
        "cache_write_tokens": usage_totals["cache_write_tokens"],
        "output_tokens": usage_totals["output_tokens"],
        "total_tokens": sum(
            usage_totals[column] for column in _USAGE_COLUMNS
        ),
    }

    by_role: dict[str, dict[str, Any]] = {}
    for role in UsageRole:
        stats = role_stats.get(role.value)
        if stats is not None:
            by_role[role.value] = stats

    costs: dict[str, dict[str, Any]] = {}
    probe_usage = NormalizedUsage()
    for scenario_key, price_version in _SCENARIO_PRICE_VERSIONS:
        table = (
            pricing_tables.get(scenario_key)
            if isinstance(pricing_tables, Mapping)
            else None
        )
        bucket_costs = {"M": 0.0, "semantic": 0.0, "aux": 0.0}
        known_cost = 0.0
        scenario_pricing_complete = True
        if table is None:
            scenario_pricing_complete = False
            issues.append(f"missing_pricing_table:{scenario_key}")
        else:
            for attempt in priced_attempts:
                model_id = attempt.model_id or ""
                price_probe = table.cost_usd(
                    probe_usage,
                    model_id,
                    price_version=price_version,
                    strict=True,
                )
                if price_probe is None:
                    scenario_pricing_complete = False
                    issues.append(
                        f"unpriced_attempt:{scenario_key}:{attempt.identity}:"
                        f"{model_id or '<missing>'}"
                    )
                    continue
                if attempt.usage is None:
                    continue
                cost = table.cost_usd(
                    attempt.usage,
                    model_id,
                    price_version=price_version,
                    strict=True,
                )
                if cost is None:
                    scenario_pricing_complete = False
                    issues.append(
                        f"unpriced_attempt:{scenario_key}:{attempt.identity}:"
                        f"{model_id or '<missing>'}"
                    )
                    continue
                known_cost += cost
                if attempt.bucket in bucket_costs:
                    bucket_costs[attempt.bucket] += cost
        total_cost = (
            known_cost
            if (billing_complete and scenario_pricing_complete)
            else None
        )
        costs[scenario_key] = {
            "price_version": price_version,
            "known_cost_usd": known_cost,
            "total_cost_usd": total_cost,
            "main_cost_usd": bucket_costs["M"],
            "semantic_cost_usd": bucket_costs["semantic"],
            "external_aux_cost_usd": bucket_costs["aux"],
            "pricing_complete": scenario_pricing_complete,
        }

    conflicts.sort(
        key=lambda item: (
            str(item["attempt_id"]),
            int(item["revision"]),
            str(item["reason"]),
        )
    )

    return {
        "billing_complete": bool(billing_complete),
        "usage_complete": bool(usage_complete),
        "role_attribution_complete": bool(role_attribution_complete),
        "billing_source": billing_source,
        "physical_attempt_count": physical_attempt_count,
        "known_usage_attempt_count": known_usage_attempt_count,
        "unknown_usage_attempt_count": unknown_usage_attempt_count,
        "open_pending_count": open_pending_count,
        "duplicate_count": duplicate_count,
        "blocked_provider_count": len(blocked_ids),
        "conflicts": conflicts,
        "issues": issues,
        "by_role": by_role,
        "main_bucket_M": bucket_stats["M"],
        "semantic_bucket": bucket_stats["semantic"],
        "aux_bucket_X": bucket_stats["aux"],
        "usage": usage,
        "costs": costs,
    }


# ---------------------------------------------------------------------------
# Run-directory entry point
# ---------------------------------------------------------------------------


def _read_jsonl_rows(
    path: Path,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    incomplete = False
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(f"unreadable_jsonl:{path.name}:{type(exc).__name__}")
        return rows, issues, True
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            issues.append(f"invalid_json_row:{path.name}:line={lineno}")
            incomplete = True
            continue
        if not isinstance(parsed, dict):
            issues.append(f"non_object_json_row:{path.name}:line={lineno}")
            incomplete = True
            continue
        rows.append(parsed)
    return rows, issues, incomplete


def compute_authoritative_run_billing(
    run_dir: Path,
    *,
    pricing_dir: Path,
    require_gateway: bool = False,
) -> dict[str, Any]:
    """Read one run's telemetry ledgers and compute authoritative billing."""
    run_path = Path(run_dir)
    telemetry_dir = run_path / "telemetry"
    extra_issues: list[str] = []
    file_incomplete = False

    metadata_path = telemetry_dir / "run_metadata.json"
    host = ""
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            extra_issues.append(
                f"invalid_run_metadata:{metadata_path.name}:{type(exc).__name__}"
            )
            file_incomplete = True
        else:
            if isinstance(metadata, Mapping):
                host_value = metadata.get("host")
                if isinstance(host_value, str):
                    host = host_value
            else:
                extra_issues.append(
                    f"invalid_run_metadata:{metadata_path.name}:not_object"
                )
                file_incomplete = True
    else:
        for candidate in ("claude", "codex", "opencode", "dsh"):
            if run_path.name == candidate or run_path.name.startswith(
                candidate + "_"
            ):
                host = candidate
                break

    physical_path = telemetry_dir / "physical_requests.jsonl"
    proxy_path = telemetry_dir / "proxy_physical_requests.jsonl"

    if physical_path.is_file():
        physical_rows, physical_issues, physical_incomplete = _read_jsonl_rows(
            physical_path
        )
        extra_issues.extend(physical_issues)
        file_incomplete = file_incomplete or physical_incomplete
    else:
        physical_rows = []

    if proxy_path.is_file():
        proxy_rows, proxy_issues, proxy_incomplete = _read_jsonl_rows(proxy_path)
        extra_issues.extend(proxy_issues)
        file_incomplete = file_incomplete or proxy_incomplete
    else:
        proxy_rows = []

    pricing_tables = load_authoritative_pricing(pricing_dir)
    return _compute_billing(
        physical_rows=physical_rows,
        proxy_rows=proxy_rows,
        pricing_tables=pricing_tables,
        host=host,
        require_gateway=require_gateway,
        extra_issues=extra_issues,
        file_incomplete=file_incomplete,
    )
