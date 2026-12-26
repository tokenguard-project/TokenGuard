"""Intent request/answer accounting helpers for the whole-benchmark runner."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

VOLATILE_ROW_KEYS = {"batch", "part", "cohort", "chars", "order", "cutoff", "label_y", "label_type"}
NO_CASE_STATUSES = {"no_case", "open_authorization", "no_change"}
CANNOT_DECIDE_VERDICTS = {"CANNOT_DECIDE", "CANNOTDECIDE", "CANNOT-DECIDE"}


def _canonical(value):
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def canonical_request_hash(row: dict, *, full: bool = False) -> str:
    """Stable SHA256 of a request row after JSON normalization.

    ``full=True`` includes every field.  The default semantic hash excludes
    scheduling/provenance annotations but keeps the request payload plus model,
    system prompt and semantic configuration fields when present.
    """
    if full:
        payload = row
    else:
        payload = {key: value for key, value in row.items() if key not in VOLATILE_ROW_KEYS}
    blob = json.dumps(_canonical(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compare_request_rows(old_rows: list[dict], new_rows: list[dict]) -> list[dict]:
    old = {row.get("unit"): row for row in old_rows}
    new = {row.get("unit"): row for row in new_rows}
    rows = []
    for unit in sorted(set(old) | set(new)):
        left, right = old.get(unit), new.get(unit)
        if left is None:
            comparison = "new_only"
        elif right is None:
            comparison = "old_only"
        else:
            same_semantic = canonical_request_hash(left) == canonical_request_hash(right)
            same_full = canonical_request_hash(left, full=True) == canonical_request_hash(right, full=True)
            comparison = "same" if same_semantic and same_full else "different"
        rows.append({
            "uid": unit,
            "comparison": comparison,
            "old_hash": canonical_request_hash(left, full=True) if left else "",
            "new_hash": canonical_request_hash(right, full=True) if right else "",
            "old_semantic_hash": canonical_request_hash(left) if left else "",
            "new_semantic_hash": canonical_request_hash(right) if right else "",
            "old_model": str((left or {}).get("model") or ""),
            "new_model": str((right or {}).get("model") or ""),
            "old_system": str((left or {}).get("system") or ""),
            "new_system": str((right or {}).get("system") or ""),
        })
    return rows


def classify_intent_result(row: dict | None) -> str:
    if row is None:
        return "missing_answer"
    if row.get("error"):
        return "parse_failed"
    verdict = row.get("verdict")
    if verdict == "REDUNDANT":
        return "answered_hit_soft" if row.get("kind") == "intent_violation:v1" else "answered_hit_hard"
    if verdict == "NOT_REDUNDANT":
        return "answered_no_hit"
    return "parse_failed"


def _norm_verdict(row: dict) -> str:
    return str(row.get("verdict") or "").strip().upper().replace("-", "_")


def _usable_answer(row: dict) -> bool:
    if row.get("skipped") or row.get("error"):
        return False
    return _norm_verdict(row) in {"REDUNDANT", "NOT_REDUNDANT"} | CANNOT_DECIDE_VERDICTS


def package_intent_results(send_rows: list[dict], result_rows: list[dict],
                           label_rows: list[dict] | None = None,
                           source: str = "") -> tuple[list[dict], dict]:
    """Build a unit-level intent completion list for the scorer.

    Every sent unit gets exactly one row.  Retries are only reused when all
    successful receipts agree; conflicting receipts stay ``cannot_decide``
    rather than silently picking one.  ``no_case``/``open_authorization``/
    ``no_change`` rows come from the request-build ledger, not from a missing
    answer.
    """
    labels = {}
    for row in label_rows or []:
        uid = str(row.get("uid") or "")
        if uid:
            labels[uid] = (str(row.get("trace_id") or row.get("trace") or ""),
                           str(row.get("segment") or ""))
    grouped = defaultdict(list)
    for index, row in enumerate(result_rows):
        grouped[str(row.get("unit") or "")].append((index, row))
    rows = []
    counts = Counter()
    for send in send_rows:
        unit = str(send.get("unit") or "")
        trace, segment = labels.get(unit, ("", ""))
        trace = str(send.get("trace") or send.get("trace_id") or trace)
        segment = str(send.get("segment") or segment)
        declared = str(send.get("status") or "").strip()
        reason = str(send.get("reason") or "")
        hits = 0
        retries = 0
        if declared.lower() in NO_CASE_STATUSES:
            status = declared
        else:
            receipts = grouped.get(unit, [])
            retries = max(0, len(receipts) - 1)
            usable = [row for _index, row in receipts if _usable_answer(row)]
            verdicts = {_norm_verdict(row) for row in usable}
            if len(verdicts) > 1:
                status, reason = "cannot_decide", "conflicting_retries"
            elif verdicts & CANNOT_DECIDE_VERDICTS:
                status = "cannot_decide"
            elif "REDUNDANT" in verdicts:
                status, hits = "done", 1
            elif "NOT_REDUNDANT" in verdicts:
                status = "done"
            elif any(row.get("error") for _index, row in receipts):
                status = "parse_failed"
            elif any(row.get("skipped") for _index, row in receipts):
                status = "not_run"
            elif receipts:
                status = "verdict_none"
            else:
                status = "missing_answer"
        rows.append({"trace_id": trace, "segment": segment, "unit": unit,
                     "status": status, "hits": str(hits), "source": source,
                     "reason": reason, "retries": str(retries)})
        counts[status] += 1
    summary = {"total": len(rows), "done": counts.get("done", 0),
               "no_case": sum(counts.get(key, 0) for key in NO_CASE_STATUSES),
               "missing_answer": counts.get("missing_answer", 0),
               "parse_failed": counts.get("parse_failed", 0),
               "cannot_decide": counts.get("cannot_decide", 0),
               "not_run": counts.get("not_run", 0),
               "verdict_none": counts.get("verdict_none", 0),
               "status_counts": dict(counts)}
    return rows, summary
