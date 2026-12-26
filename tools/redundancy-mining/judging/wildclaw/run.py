#!/usr/bin/env python3
"""Bounded, resumable judge runner for the WildClaw phase-two discovery jobs.

One channel adapter (DeepSeek-compatible chat completions, no ``tools``),
protocol-frozen job ids, request-on-disk before the call, raw responses kept,
ledger rows only marked ``valid`` after schema and verbatim-quote checks, and
a cumulative call/time budget that survives restarts. Transport failures are
retried a bounded number of times; a semantic "no candidates" answer is a
valid result and is never retried "until something is found".

CLI:
    run.py --data D --out O --config C --mode discover [--limit-tasks N] [--resume]
    run.py --data D --out O --config C --jobs FILE [--resume] [--dry-run]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence  # noqa: E402

PROTOCOL_PATH = Path(__file__).with_name("protocol.md")
PINNED_HANDOFF_SHA256 = "bada50a6bf248fb02cabfa376959344cfd56a2bd494dc3c60a8219863d377988"
BILLING_NOTE = "远端调用不保证恰好一次：超时或重试的请求可能已被计费"
JOB_KINDS = ("discover", "compare", "challenge", "prefix")

DEFAULT_CONFIG = {
    "channel": "deepseek-chat-completions",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "api_key_env": "DEEPSEEK_API_KEY",
    "temperature": 0,
    "max_tokens": 65536,
    "context_limit_tokens": 1_000_000,
    "chars_per_token": 2.5,
    "timeout_s": 600,
    "transport_attempts": 3,
    "repair_attempts": 1,
    "max_calls": 200,
    "max_hours": 10,
    "backoff_s": 2.0,
    "expected_handoff_sha256": PINNED_HANDOFF_SHA256,
}

ABSTRACT_CLASSES = {"A", "B", "C", "D", "E", "F", "unmapped"}
VERDICTS_COMPARE = {"old_variant", "new_candidate", "unresolved"}
VERDICTS_CHALLENGE = {"retain", "narrow", "reject", "insufficient"}
COULD_BE_NECESSARY = {"yes", "no", "unknown"}
SUFFICIENT_EVIDENCE = {"yes", "no", "unknown"}


class RunError(Exception):
    """Batch-level misuse (e.g. re-running an existing batch without --resume)."""


class TransportFailure(Exception):
    def __init__(self, kind: str, status: int | None = None, detail: str = ""):
        super().__init__(f"{kind} {status or ''}: {detail}"[:500])
        self.kind = kind
        self.status = status
        self.detail = detail


class InvokeError(Exception):
    def __init__(self, records: list[dict]):
        super().__init__(f"transport failed after {len(records)} attempts")
        self.records = records


def load_config(path: str | None) -> dict:
    config = dict(DEFAULT_CONFIG)
    if path:
        config.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return config


def model_config_hash(config: dict) -> str:
    keys = ("channel", "base_url", "model", "temperature", "max_tokens", "context_limit_tokens")
    return evidence.content_sha256({k: config.get(k) for k in keys})


def job_id_for(kind: str, input_hash: str, protocol_hash: str, config: dict) -> str:
    digest = hashlib.sha256("|".join((kind, input_hash, protocol_hash, model_config_hash(config))).encode("utf-8"))
    return digest.hexdigest()[:16]


# --- transport ---------------------------------------------------------------------------


def http_transport(body: dict, config: dict) -> dict:
    key = os.environ.get(config.get("api_key_env", "DEEPSEEK_API_KEY"), "")
    if not key:
        raise TransportFailure("config", detail=f"missing {config.get('api_key_env', 'DEEPSEEK_API_KEY')} in environment")
    request = urllib.request.Request(
        config["base_url"].rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=float(config.get("timeout_s", 600))) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if "sk-" in detail:  # never persist a key lookalike from an error body
            detail = detail.replace(detail[detail.index("sk-"):].split('"', 1)[0], "sk-***")
        raise TransportFailure("http", status=exc.code, detail=detail) from exc
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
        raise TransportFailure("network", detail=f"{type(exc).__name__}: {exc}") from exc


def invoke(body: dict, config: dict, transport=None) -> dict:
    """One logical call: bounded transport retries (429/5xx/timeout/network);
    other 4xx raise immediately. Never claims the remote saw exactly one."""
    transport = transport or http_transport
    attempts = max(1, int(config.get("transport_attempts", 3)))
    delay = float(config.get("backoff_s", 2.0))
    records: list[dict] = []
    for attempt in range(1, attempts + 1):
        started = time.time()
        try:
            raw = transport(body, config)
        except TransportFailure as exc:
            records.append({"attempt": attempt, "status": "transport_failure", "kind": exc.kind,
                            "http_status": exc.status, "detail": exc.detail[:400],
                            "latency_ms": int((time.time() - started) * 1000)})
            retryable = exc.kind in ("timeout", "network") or (
                exc.kind == "http" and (exc.status == 429 or (exc.status is not None and exc.status >= 500)))
            if not retryable:
                raise InvokeError(records) from exc
        else:
            finish = (raw.get("choices") or [{}])[0].get("finish_reason")
            if finish == "length":  # output budget exhausted (e.g. reasoning): unusable, retry, never repair
                records.append({"attempt": attempt, "status": "truncated", "kind": "truncated",
                                "finish_reason": finish, "latency_ms": int((time.time() - started) * 1000)})
            else:
                content = raw["choices"][0]["message"]["content"]
                return {"content": content, "model_identity": raw.get("model"), "usage": raw.get("usage") or {},
                        "raw": raw, "attempts": attempt, "latency_ms": int((time.time() - started) * 1000),
                        "failures": records}
        if attempt < attempts:
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
    raise InvokeError(records)


# --- job construction ----------------------------------------------------------------------


def _run_for(data, run_id: str, config: dict) -> dict:
    return evidence.load_run(data, run_id,
                             expected_handoff_sha256=config.get("expected_handoff_sha256"))


def _messages(protocol: dict, kind: str, **fields) -> list[dict]:
    return [{"role": "system", "content": protocol["templates"]["system"]},
            {"role": "user", "content": evidence.build_prompt(kind, protocol, **fields)}]


def build_job(spec: dict, data, config: dict, protocol: dict) -> dict:
    kind = spec.get("kind")
    if kind not in JOB_KINDS:
        raise RunError(f"unknown job kind {kind!r}")
    body = {"model": config["model"], "temperature": config["temperature"], "max_tokens": config["max_tokens"],
            "response_format": {"type": "json_object"}}
    job = {"kind": kind, "run_id": spec.get("run_id"), "task_id": spec.get("task_id"),
           "group_id": spec.get("group_id"), "cutoff_sequence": spec.get("cutoff_sequence")}
    if kind == "discover":
        run = _run_for(data, spec["run_id"], config)
        request = evidence.make_text_request(run)
        job["task_id"] = request["task_id"]
        messages = _messages(protocol, "discover", RUN_ID=request["run_id"], TASK_ID=request["task_id"] or "",
                             AGENT_MODEL=request["agent_model"] or "", EVENT_COUNT=str(request["event_count"]),
                             IMAGE_COUNT=str(request["image_count"]), TASK_CONSTRAINTS=request["task_constraints"],
                             EVENTS=request["events_text"])
        input_hash = evidence.request_hash(request)
        context = {"run_id": request["run_id"], "events": run["events"], "cutoff_sequence": None}
    elif kind == "prefix":
        run = _run_for(data, spec["run_id"], config)
        cutoff = int(spec["cutoff_sequence"])
        request = evidence.make_text_request(run, cutoff=cutoff)
        criteria = spec["input"]["TYPE_CRITERIA"]
        messages = _messages(protocol, "prefix", RUN_ID=request["run_id"], TASK_ID=request["task_id"] or "",
                             AGENT_MODEL=request["agent_model"] or "", CUTOFF_SEQUENCE=str(cutoff),
                             TASK_CONSTRAINTS=request["task_constraints"], EVENTS=request["events_text"],
                             TYPE_CRITERIA=criteria)
        input_hash = evidence.content_sha256({"request_hash": evidence.request_hash(request), "type_id": spec.get("type_id"),
                                              "TYPE_CRITERIA": criteria})
        context = {"run_id": request["run_id"], "events": run["events"], "cutoff_sequence": cutoff,
                   "type_id": spec.get("type_id")}
    elif kind == "compare":
        fields = spec["input"]
        messages = _messages(protocol, "compare", CANDIDATES=fields["CANDIDATES"], TAXONOMY=fields["TAXONOMY"],
                             DUPLICATE_HINTS=fields.get("DUPLICATE_HINTS", "（无）"))
        input_hash = evidence.content_sha256({k: fields.get(k) for k in ("CANDIDATES", "TAXONOMY", "DUPLICATE_HINTS")})
        context = {"candidate_ids": list(fields.get("candidate_ids", []))}
    else:  # challenge
        fields = spec["input"]
        pool = []
        pool_events: dict[str, list] = {}
        for run_id in fields.get("pool_run_ids", []):
            run = _run_for(data, run_id, config)
            request = evidence.make_text_request(run)
            pool.append(f"## 搜索池运行 {run_id}（task_id={request['task_id']}）\n\n"
                        f"### 用户约束\n{request['task_constraints']}\n\n### 轨迹\n{request['events_text']}")
            pool_events[run_id] = run["events"]
        messages = _messages(protocol, "challenge", MECHANISM=fields["MECHANISM"], INSTANCES=fields["INSTANCES"],
                             SEARCH_POOL="\n\n".join(pool))
        input_hash = evidence.content_sha256({"MECHANISM": fields["MECHANISM"], "INSTANCES": fields["INSTANCES"],
                                              "pool_run_ids": fields.get("pool_run_ids", [])})
        context = {"group_id": spec.get("group_id"), "candidate_ids": list(fields.get("candidate_ids", [])),
                   "pool_run_ids": list(fields.get("pool_run_ids", [])), "pool_events": pool_events}
    body["messages"] = messages
    prompt_chars = len(messages[0]["content"]) + len(messages[1]["content"])
    job.update({"job_id": job_id_for(kind, input_hash, protocol["hash"], config),
                "input_hash": input_hash, "messages": messages, "body": body,
                "prompt_chars": prompt_chars,
                "estimated_tokens": evidence.estimate_tokens(prompt_text(messages), config.get("chars_per_token", 2.5)),
                "context": context})
    return job


def prompt_text(messages: list[dict]) -> str:
    return "".join(m["content"] for m in messages)


def build_discover_specs(data, limit_tasks: int | None = None) -> list[dict]:
    handoff = evidence.load_handoff(data)
    rows = [r for r in handoff["content"]["runs"]
            if r.get("run_id") in set(handoff["content"]["allowlist"]) and r.get("status") == "exported"]
    rows.sort(key=lambda r: (r.get("task_id") or "", r.get("model") or ""))
    if limit_tasks is not None:
        tasks = sorted({r["task_id"] for r in rows})[:limit_tasks]
        rows = [r for r in rows if r["task_id"] in set(tasks)]
    return [{"kind": "discover", "run_id": r["run_id"], "task_id": r["task_id"], "model": r["model"]} for r in rows]


def read_job_specs(path) -> list[dict]:
    specs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            specs.append(json.loads(line))
    return specs


# --- response validation ---------------------------------------------------------------------


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def validate_response(kind: str, obj, context: dict) -> list[str]:
    """Schema + evidence checks per job kind. Normalises ``obj`` in place
    (candidate ids, quote offsets) and returns the error list."""
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    if kind == "discover":
        return _validate_discover(obj, context)
    if kind == "compare":
        return _validate_compare(obj, context)
    if kind == "challenge":
        return _validate_challenge(obj, context)
    return _validate_prefix(obj, context)


def _validate_discover(obj, context):
    events = context["events"]
    errors = []
    if obj.get("run_id") != context["run_id"]:
        errors.append(f"run_id {obj.get('run_id')!r} != requested {context['run_id']!r}")
    candidates = obj.get("candidates")
    if not isinstance(candidates, list):
        errors.append("candidates must be a list")
        return errors
    if not candidates and not _is_nonempty_str(obj.get("no_candidate_reason")):
        errors.append("no_candidate_reason must be a non-empty string when candidates is empty")
    local_ids = set()
    for card in candidates:
        if not isinstance(card, dict):
            errors.append("candidate is not an object")
            continue
        local = card.get("local_id")
        if not _is_nonempty_str(local) or local in local_ids:
            errors.append(f"candidate local_id {local!r} must be a non-empty unique string")
            continue
        local_ids.add(local)
        errors.extend(evidence.validate_candidate(card, events, context.get("cutoff_sequence")))
        for event_id in card.get("context_event_ids") or []:
            if event_id not in evidence.index_events(events):
                errors.append(f"context_event_ids entry {event_id!r} not in run")
        if not isinstance(card.get("visual_dependency"), bool):
            errors.append("visual_dependency must be a boolean")
    for card in candidates:
        if isinstance(card, dict) and _is_nonempty_str(card.get("local_id")):
            card["run_id"] = context["run_id"]
            card["candidate_id"] = f"{context.get('job_id', 'job')}-{card['local_id']}"
    return errors


def _validate_compare(obj, context):
    errors = []
    candidate_ids = set(context.get("candidate_ids", []))
    groups = obj.get("groups")
    if not isinstance(groups, list) or not groups:
        errors.append("groups must be a non-empty list")
        groups = []
    seen = set()
    for group in groups:
        if not isinstance(group, dict):
            errors.append("group is not an object")
            continue
        if not _is_nonempty_str(group.get("group_id")) or not _is_nonempty_str(group.get("mechanism")):
            errors.append(f"group {group.get('group_id')!r} needs non-empty group_id and mechanism")
        if not _is_nonempty_str(group.get("reasoning")):
            errors.append(f"group {group.get('group_id')!r} needs a non-empty reasoning grounded in candidate text")
        members = group.get("member_candidate_ids")
        if not isinstance(members, list) or not members:
            errors.append(f"group {group.get('group_id')!r} needs non-empty member_candidate_ids")
            members = []
        for member in members:
            if member not in candidate_ids:
                errors.append(f"unknown candidate id {member!r}")
            if member in seen:
                errors.append(f"candidate {member!r} appears in more than one group")
            seen.add(member)
        for dup in group.get("duplicates_merged") or []:
            if dup not in candidate_ids:
                errors.append(f"duplicates_merged entry {dup!r} is not a known candidate id")
        if group.get("abstract_class") not in ABSTRACT_CLASSES:
            errors.append(f"group {group.get('group_id')!r}: abstract_class must be one of {sorted(ABSTRACT_CLASSES)}")
        if not _is_nonempty_str(group.get("old_type_match")):
            errors.append(f"group {group.get('group_id')!r}: old_type_match must be a string (id or 'unresolved')")
        if group.get("verdict") not in VERDICTS_COMPARE:
            errors.append(f"group {group.get('group_id')!r}: verdict must be one of {sorted(VERDICTS_COMPARE)}")
        if group.get("verdict") == "new_candidate" and not _is_nonempty_str(group.get("difference_from_old")):
            errors.append(f"group {group.get('group_id')!r}: new_candidate needs a non-empty difference_from_old")
        if not isinstance(group.get("new_runtime_mechanism"), bool):
            errors.append(f"group {group.get('group_id')!r}: new_runtime_mechanism must be a boolean")
    unassigned = obj.get("unassigned_candidate_ids")
    if not isinstance(unassigned, list):
        errors.append("unassigned_candidate_ids must be a list")
        unassigned = []
    for member in unassigned:
        if member not in candidate_ids:
            errors.append(f"unknown unassigned candidate id {member!r}")
        if member in seen:
            errors.append(f"candidate {member!r} appears both in a group and in unassigned_candidate_ids")
        seen.add(member)
    missing = candidate_ids - seen
    if missing:
        errors.append(f"candidates never assigned: {sorted(missing)}")
    return errors


def _validate_challenge(obj, context):
    pool_events = context.get("pool_events") or {}
    pool = set(context.get("pool_run_ids", []))
    events_by_id = {}
    for run_events in pool_events.values():
        events_by_id.update(evidence.index_events(run_events))
    errors = []
    if context.get("group_id") is not None and obj.get("group_id") != context["group_id"]:
        errors.append(f"group_id {obj.get('group_id')!r} != requested {context['group_id']!r}")
    review = obj.get("necessity_review")
    if not isinstance(review, list) or not review:
        errors.append("necessity_review must be a non-empty list")
        review = []
    for item in review:
        if not isinstance(item, dict):
            errors.append("necessity_review item is not an object")
            continue
        if item.get("candidate_id") not in set(context.get("candidate_ids", [])):
            errors.append(f"necessity_review candidate_id {item.get('candidate_id')!r} unknown")
        if item.get("could_be_necessary") not in COULD_BE_NECESSARY:
            errors.append(f"could_be_necessary must be one of {sorted(COULD_BE_NECESSARY)}")
        if not _is_nonempty_str(item.get("reason")):
            errors.append("necessity_review needs a non-empty reason grounded in the text")
        for quote in item.get("evidence") or []:
            errors.extend(evidence.validate_quote(quote, events_by_id))
    negatives = obj.get("real_negatives")
    if not isinstance(negatives, list):
        errors.append("real_negatives must be a list")
        negatives = []
    for negative in negatives:
        if not isinstance(negative, dict):
            errors.append("real_negatives item is not an object")
            continue
        if negative.get("run_id") not in pool:
            errors.append(f"real_negative run_id {negative.get('run_id')!r} is outside the search pool")
        event_ids = negative.get("event_ids")
        if not isinstance(event_ids, list) or not event_ids:
            errors.append("real_negatives need non-empty event_ids")
        own_ids = {e["event_id"] for e in pool_events.get(negative.get("run_id"), [])}
        for event_id in event_ids or []:
            if event_id not in own_ids:
                errors.append(f"real_negative event {event_id!r} does not belong to run {negative.get('run_id')!r} in the pool")
        for key in ("why_similar", "why_necessary", "failure_condition"):
            if not _is_nonempty_str(negative.get(key)):
                errors.append(f"real_negatives need a non-empty {key}")
        evidence_items = negative.get("evidence")
        if not isinstance(evidence_items, list) or not evidence_items:
            errors.append("real_negatives need at least one verbatim quote")
        else:
            for quote in evidence_items:
                errors.extend(evidence.validate_quote(quote, events_by_id))
    missing_flag = obj.get("real_negative_missing")
    if not isinstance(missing_flag, bool):
        errors.append("real_negative_missing must be a boolean")
    boundary = obj.get("constructed_boundary_cases")
    if not isinstance(boundary, list):
        errors.append("constructed_boundary_cases must be a list")
    if not negatives and missing_flag is True:
        if not boundary:
            errors.append("real_negative_missing=true requires at least one constructed_boundary_case")
    elif not negatives:
        errors.append("empty real_negatives requires real_negative_missing=true")
    for key in ("alternative_infeasible", "evidence_gaps"):
        if not isinstance(obj.get(key), list):
            errors.append(f"{key} must be a list")
    if obj.get("verdict") not in VERDICTS_CHALLENGE:
        errors.append(f"verdict must be one of {sorted(VERDICTS_CHALLENGE)}")
    if obj.get("verdict") == "narrow" and not _is_nonempty_str(obj.get("narrowed_rule")):
        errors.append("verdict=narrow requires a non-empty narrowed_rule")
    return errors


def _validate_prefix(obj, context):
    errors = []
    cutoff = context.get("cutoff_sequence")
    if obj.get("run_id") != context.get("run_id"):
        errors.append(f"run_id {obj.get('run_id')!r} != requested {context.get('run_id')!r}")
    if obj.get("cutoff_sequence") != cutoff:
        errors.append(f"cutoff_sequence {obj.get('cutoff_sequence')!r} != requested {cutoff!r}")
    if obj.get("sufficient_evidence") not in SUFFICIENT_EVIDENCE:
        errors.append(f"sufficient_evidence must be one of {sorted(SUFFICIENT_EVIDENCE)}")
    for key in ("what_is_established", "what_is_missing", "remaining_avoidable_actions", "reasoning"):
        if not _is_nonempty_str(obj.get(key)):
            errors.append(f"{key} must be a non-empty string")
    events = context.get("events")
    if events is not None:
        for quote in obj.get("evidence") or []:
            errors.extend(evidence.validate_quote(quote, evidence.index_events(events), cutoff))
    if obj.get("sufficient_evidence") == "yes" and not obj.get("evidence"):
        errors.append("sufficient_evidence=yes requires at least one quote")
    return errors


def _repair_only_changed(original, repaired, errors: list[str]) -> None:
    """A repair may fix format and quotes; it may not add candidates or negatives."""
    if not isinstance(original, dict) or not isinstance(repaired, dict):
        return
    old_ids = {c.get("local_id") for c in original.get("candidates") or [] if isinstance(c, dict)}
    new_ids = {c.get("local_id") for c in repaired.get("candidates") or [] if isinstance(c, dict)}
    added = new_ids - old_ids
    if added:
        errors.append(f"repair introduced new candidates: {sorted(added)}")
    if not old_ids and new_ids:
        errors.append("repair turned an empty candidate list into a non-empty one")
    if isinstance(original.get("real_negatives"), list) and isinstance(repaired.get("real_negatives"), list) \
            and not original["real_negatives"] and repaired["real_negatives"]:
        errors.append("repair introduced real_negatives that were not in the original response")


# --- execution ---------------------------------------------------------------------------------


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _append_ledger(out: Path, row: dict) -> None:
    row.setdefault("ts", _now())
    row.setdefault("billing_note", BILLING_NOTE)
    with open(out / "ledger.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_budget(out: Path) -> dict:
    path = Path(out) / "budget.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"calls": 0, "elapsed_s": 0.0, "started_at": _now()}


def save_budget(out: Path, budget: dict) -> None:
    budget["updated_at"] = _now()
    (Path(out) / "budget.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def budget_remaining(config: dict, budget: dict) -> bool:
    return budget["calls"] < int(config["max_calls"]) and budget["elapsed_s"] < float(config["max_hours"]) * 3600.0


def run_job(job: dict, config: dict, protocol: dict, out: Path, transport=None, budget: dict | None = None) -> dict:
    out = Path(out)
    job_dir = out / "jobs" / job["job_id"]
    if (job_dir / "card.json").exists():
        return {"job_id": job["job_id"], "status": "skipped"}
    job_dir.mkdir(parents=True, exist_ok=True)
    base = {"job_id": job["job_id"], "kind": job["kind"], "run_id": job.get("run_id"),
            "group_id": job.get("group_id"), "protocol_hash": protocol["hash"]}
    budget = budget if budget is not None else load_budget(out)

    prompt = prompt_text(job["messages"])
    try:
        estimated = evidence.check_context(prompt, config)
    except evidence.ContextOverflow as exc:
        _append_ledger(out, dict(base, status="context_overflow", attempts=0,
                                 estimated_tokens=exc.estimated_tokens, error=str(exc)))
        return {"job_id": job["job_id"], "status": "context_overflow"}
    if not budget_remaining(config, budget):
        _append_ledger(out, dict(base, status="budget_exhausted", attempts=0, estimated_tokens=estimated))
        return {"job_id": job["job_id"], "status": "budget_exhausted"}

    request_path = job_dir / "request.json"
    request_path.write_text(json.dumps(dict(base, input_hash=job["input_hash"], body=job["body"],
                                            prompt_chars=job["prompt_chars"], estimated_tokens=estimated,
                                            created_at=_now()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    phases = [("initial", job["body"], job["context"])]
    original_obj = None
    response_index = 0
    while phases:
        phase, body, context = phases.pop(0)
        context = dict(context, job_id=job["job_id"])
        try:
            call = invoke(body, config, transport)
        except InvokeError as exc:
            budget["calls"] += len(exc.records)
            save_budget(out, budget)
            for record in exc.records:
                response_index += 1
                (job_dir / f"failure-{response_index}.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            truncated = bool(exc.records) and all(r.get("kind") == "truncated" for r in exc.records)
            status = "truncated" if truncated else "transport_error"
            _append_ledger(out, dict(base, phase=phase, status=status, attempts=len(exc.records),
                                     http_failures=exc.records, estimated_tokens=estimated,
                                     error=f"{len(exc.records)} attempts failed ({status})"))
            return {"job_id": job["job_id"], "status": status}

        budget["calls"] += call["attempts"]
        budget["elapsed_s"] += call["latency_ms"] / 1000.0
        save_budget(out, budget)
        for record in call.get("failures") or []:
            response_index += 1
            (job_dir / f"failure-{response_index}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        response_index += 1
        (job_dir / f"response-{response_index}.json").write_text(
            json.dumps(call["raw"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        try:
            parsed = json.loads(call["content"])
        except ValueError:
            parsed = None
            parse_errors = ["response content is not a JSON object"]
        else:
            parse_errors = []
        if parsed is not None:
            errors = validate_response(job["kind"], parsed, context)
            normalized = parsed
        else:
            errors, normalized = parse_errors, {}
        if not errors and phase == "repair":
            _repair_only_changed(original_obj, normalized, errors)

        row = dict(base, phase=phase, attempts=call["attempts"], model_identity=call["model_identity"],
                   usage=call["usage"], latency_ms=call["latency_ms"], estimated_tokens=estimated,
                   request_hash=evidence.content_sha256(body))
        if errors:
            row.update(status="invalid", errors=errors[:20])
            _append_ledger(out, row)
            if phase == "initial" and int(config.get("repair_attempts", 1)) > 0:
                original_obj = parsed
                repair_messages = _messages(protocol, "repair",
                                            ORIGINAL_REQUEST=job["body"]["messages"][1]["content"],
                                            INVALID_RESPONSE=call["content"],
                                            VALIDATION_ERRORS="\n".join(f"- {e}" for e in errors[:20]))
                phases.append(("repair", dict(job["body"], messages=repair_messages),
                               dict(job["context"], original_local_ids=[
                                   c.get("local_id") for c in (parsed or {}).get("candidates") or []
                                   if isinstance(c, dict)])))
                continue
            return {"job_id": job["job_id"], "status": "invalid", "errors": errors}

        row.update(status="valid", errors=[])
        _append_ledger(out, row)
        card = {"job_id": job["job_id"], "kind": job["kind"], "run_id": job.get("run_id"),
                "task_id": job.get("task_id"), "group_id": job.get("group_id"),
                "cutoff_sequence": job.get("cutoff_sequence"), "status": "valid", "response": normalized,
                "audit": {"protocol_hash": protocol["hash"], "input_hash": job["input_hash"],
                          "request_hash": evidence.content_sha256(body), "model_identity": call["model_identity"],
                          "usage": call["usage"], "attempts": call["attempts"], "latency_ms": call["latency_ms"],
                          "prompt_chars": job["prompt_chars"], "estimated_tokens": estimated,
                          "model_config_hash": model_config_hash(config), "phase": phase}}
        (job_dir / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"job_id": job["job_id"], "status": "valid"}
    return {"job_id": job["job_id"], "status": "invalid"}


def run_jobs(specs: list[dict], data, out, config: dict, protocol: dict, transport=None,
             resume: bool = False) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ledger.jsonl").exists() and not resume:
        raise RunError(f"{out} already holds a batch; pass --resume to continue it")
    budget = load_budget(out)
    results, counts, remaining = [], {}, []
    exhausted = False
    for spec in specs:
        if exhausted:
            remaining.append(spec)
            continue
        job = build_job(spec, data, config, protocol)
        if (out / "jobs" / job["job_id"] / "card.json").exists():
            counts["skipped"] = counts.get("skipped", 0) + 1
            results.append({"job_id": job["job_id"], "run_id": job.get("run_id"), "status": "skipped"})
            continue
        result = run_job(job, config, protocol, out, transport, budget)
        counts[result["status"]] = counts.get(result["status"], 0) + 1
        results.append({"job_id": job["job_id"], "run_id": job.get("run_id"), "status": result["status"]})
        if result["status"] == "budget_exhausted":
            exhausted = True
            remaining.append(spec)
    save_budget(out, budget)
    return {"counts": counts, "results": results, "remaining": remaining,
            "budget": {"calls": budget["calls"], "elapsed_s": round(budget["elapsed_s"], 1)}}


# --- CLI --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="phase-one bundle directory (read-only)")
    parser.add_argument("--out", required=True, help="phase-two output directory")
    parser.add_argument("--config", default=None, help="non-secret config JSON; keys come from the environment")
    parser.add_argument("--mode", choices=["discover"], default=None)
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--jobs", default=None, help="JSONL file with compare/challenge/prefix job specs")
    parser.add_argument("--protocol", default=str(PROTOCOL_PATH))
    parser.add_argument("--resume", action="store_true", help="continue an existing batch, filling gaps only")
    parser.add_argument("--dry-run", action="store_true", help="build requests and check context, call nothing")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(args.config)
    protocol = evidence.load_protocol(args.protocol)
    if args.jobs:
        specs = read_job_specs(args.jobs)
    elif args.mode == "discover":
        specs = build_discover_specs(args.data, args.limit_tasks)
    else:
        parser.error("nothing to do: pass --mode discover or --jobs FILE")
    if args.dry_run:
        rows = [{"spec": spec} | {k: build_job(spec, args.data, config, protocol)[k]
                                  for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
        print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"], "jobs": rows}, ensure_ascii=False, indent=2))
        return 0
    summary = run_jobs(specs, args.data, args.out, config, protocol, resume=args.resume)
    summary["protocol_hash"] = protocol["hash"]
    summary["config"] = {k: v for k, v in config.items() if "key" not in k}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
