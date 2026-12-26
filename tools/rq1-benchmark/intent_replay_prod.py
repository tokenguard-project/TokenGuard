#!/usr/bin/env python3
"""Production-path intent request replay and cache-compatibility audit.

This module connects the current product snapshot (``--code``) to a frozen
index and the two v2 intent lists.  It builds requests with the real
``IntentJudge.build_case`` / ``_build_records_case`` path, renders the exact
messages the provider would send, and compares them with the old
``code-r3`` baseline and the existing DeepSeek answer caches.

It never prints request or trace text.  Request bodies are written only to the
job-local ``requests.jsonl.gz`` artefact; logs and ledgers contain hashes,
counts and relative paths.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import inspect
import json
import os
import sqlite3
import sys
import time
import traceback
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intent_replay as core

SWITCHES = (
    "RQ1_E_FACT_INSTRUCTIONS",
    "RQ1_E_READONLY_SKIP",
    "RQ1_E_TYPED_LATEST",
    "RQ1_E_QUOTE_SOURCE",
    "RQ1_E_NO_EFFECT_GATE",
    "RQ1_E_QUOTE_FORMS",
    "RQ1_E_SELF_LOG",
    "RQ1_E_INFORCE",
    "RQ1_E_SCOPE_WORK",
    "RQ1_E_QUOTE_VERBATIM",
    "RQ1_E_E3_RUN",
    "RQ1_E_VCS_PART",
    "RQ1_E_REPLY_BEYOND",
    "RQ1_M1_REFUSAL_LIFT",
    "RQ1_P_INTENT_SOURCE_GATE",
    "RQ1_P_G3_PREMISE_PROOF",
    "RQ1_P_G5C_SHOWN_CONTENT",
    "RQ1_P_G8_ONE_TOOL_PROTOCOL",
)
MODEL = "deepseek-flash"
SALT = ""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tree_digest(root: Path) -> str:
    items = []
    for path in sorted((root / "src").rglob("*.py")):
        items.append([path.relative_to(root).as_posix(), sha256_file(path)])
    return fingerprint(items)


def iter_rows(path: Path):
    if path.is_dir():
        files = sorted(path.rglob("*.jsonl*"))
    else:
        files = [path]
    for file in files:
        if file.suffix == ".gz":
            stream = gzip.open(file, "rt", encoding="utf-8")
        else:
            stream = file.open(encoding="utf-8")
        with stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_tsv(path: Path, rows, fields_) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields_, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# environment / production imports
# ---------------------------------------------------------------------------


def setup_env(code: Path, workdir: Path, api_key: str = "offline-cache-only") -> None:
    keep = {k: os.environ[k] for k in os.environ
            if k in {"PILOT_CACHE_DB", "PILOT_CALL_LOG", "PILOT_MODEL"}}
    for name in list(os.environ):
        if name.startswith(("RQ1_", "ANALYSIS_", "PILOT_")):
            del os.environ[name]
    workdir.mkdir(parents=True, exist_ok=True)
    env = {
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKEN_TOOL_DATA_DIR": str(workdir),
        "TOKEN_TOOL_DATABASE_URL": "sqlite:///" + (workdir / "t.db").as_posix(),
        "ACTIVE_LLM": "deepseek",
        "ANALYSIS_API_KEY": api_key,
        "ANALYSIS_MODEL": MODEL,
        "ANALYSIS_TIMEOUT_MS": "600000",
        "ANALYSIS_THINKING": "disabled",
        "ANALYSIS_JUDGE_THINKING": "enabled",
        "ANALYSIS_OUTPUT_TOKENS": "2400",
        "ANALYSIS_TRANSIENT_RETRIES": "0",
        "REDUNDANCY_LLM_BATCH_SIZE": "1",
        "REDUNDANCY_LLM_CHECKLIST_BATCH_SIZE": "1",
        "REDUNDANCY_LLM_JUDGE_ENABLED": "true",
    }
    for sw in SWITCHES:
        env[sw] = "1"
    env.update(keep)
    os.environ.update(env)
    code_s = str(code)
    if code_s not in sys.path:
        sys.path.insert(0, code_s)


def parser_info():
    from src.engine.detection.redundancy import intent as I
    from src.engine.mining.causal import analysis_provider as A
    trigger_src = inspect.getsource(A.DeepSeekProvider._validate_trigger_results)
    records_src = inspect.getsource(I.parse_records_answer)
    versions = {
        "checklist": I.INTENT_CHECKLIST_PROMPT_VERSION,
        "records": I.INTENT_RECORDS_PROMPT_VERSION,
        "mapping": I.INTENT_MAPPING_PROMPT_VERSION,
        "confirm": I.INTENT_CONFIRM_PROMPT_VERSION,
        "trigger": I.INTENT_TRIGGER_JUDGE_PROMPT_VERSION,
        "trigger_package": I.INTENT_TRIGGER_JUDGE_PACKAGE_PROMPT_VERSION,
        "trigger_split": I.INTENT_TRIGGER_JUDGE_SPLIT_PROMPT_VERSION,
        "trigger_split_package": I.INTENT_TRIGGER_JUDGE_SPLIT_PACKAGE_PROMPT_VERSION,
        "trigger_def_align": I.INTENT_TRIGGER_JUDGE_DEF_ALIGN_PROMPT_VERSION,
    }
    return {
        "versions": versions,
        "trigger_parser_sha256": sha256_text(trigger_src),
        "records_parser_sha256": sha256_text(records_src),
        "parser_sha256": fingerprint({
            "versions": versions,
            "trigger": sha256_text(trigger_src),
            "records": sha256_text(records_src),
        }),
    }


def config_info(model=MODEL) -> dict:
    return {
        "model": model,
        "thinking_default": os.environ.get("ANALYSIS_THINKING", ""),
        "thinking_judge": os.environ.get("ANALYSIS_JUDGE_THINKING", ""),
        "output_tokens": os.environ.get("ANALYSIS_OUTPUT_TOKENS", ""),
        "transient_retries": os.environ.get("ANALYSIS_TRANSIENT_RETRIES", ""),
        "switches": {k: os.environ.get(k, "") for k in SWITCHES},
        "evidence_package": _switch_enabled("RQ1_E_EVIDENCE_PACKAGE"),
        "def_align": _switch_enabled("RQ1_E_DEF_ALIGN"),
        "ask_routine": _switch_enabled("RQ1_E_ASK_ROUTINE"),
        "split_questions": _switch_enabled("RQ1_E_SPLIT_QUESTIONS"),
    }


def _switch_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def config_digest(cfg: dict) -> str:
    return fingerprint(cfg)


# ---------------------------------------------------------------------------
# graph build (same method as e-new-1128/work/pilot_lib.py)
# ---------------------------------------------------------------------------


def read_at(path, locations):
    with path.open("rb") as stream:
        for offset, size, _line in locations:
            stream.seek(offset)
            yield json.loads(stream.read(size))


def build_graph(trace: str, index: dict):
    from src.engine.modeling.observation.builder import ReplayState
    from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle
    from src.engine.evaluation.units import agent_message_indices, model_message_id
    from src.engine.evaluation.background import complete_background_results, complete_missing_results

    info = index[trace]
    part = Path(info["events_path"]).parent
    pending_fields = {f.name for f in fields(PendingCall)}
    calls = [
        PendingCall(**{k: v for k, v in row.items() if k in pending_fields})
        for row in read_at(part / "call_map.jsonl", info["call_map"])
        if row.get("replayable")
    ]
    event_fields = {f.name for f in fields(ReplayEvent)}
    events = []
    for row in read_at(part / "events.jsonl", info["events"]):
        values = {k: v for k, v in row.items() if k in event_fields}
        values["order_key"] = tuple(values["order_key"])
        if values.get("request_result_ids") is not None:
            values["request_result_ids"] = tuple(values["request_result_ids"])
        events.append(ReplayEvent(**values))
    events.sort(key=lambda e: (e.order_key, e.event_id))
    events = complete_missing_results(complete_background_results(events))
    metadata = next(read_at(part / "trace_index.jsonl", [info["metadata"]]))
    bundle_fields = {f.name for f in fields(TraceBundle)} - {"calls", "events"}
    bundle = TraceBundle(
        **{k: v for k, v in metadata.items() if k in bundle_fields},
        calls=tuple(calls),
        events=tuple(events),
    )
    message_units = {
        event_id: model_message_id(trace, number)
        for event_id, number in agent_message_indices(bundle, strict=False).items()
    }
    state = ReplayState(bundle, message_units=message_units)
    for event in events:
        state.observe(event)
    return state.full_graph()[0]


# ---------------------------------------------------------------------------
# cache-only provider
# ---------------------------------------------------------------------------


def cache_key(model: str, thinking: str | None, max_tokens: int, messages, salt: str = SALT) -> str:
    return hashlib.sha256(canonical({
        "model": model,
        "thinking": thinking or "",
        "max_tokens": int(max_tokens),
        "messages": messages,
        "salt": salt,
    }).encode("utf-8")).hexdigest()


def _open_caches(paths):
    caches = []
    for path in paths or []:
        path = Path(path)
        if path.exists():
            caches.append((path, sqlite3.connect(path, timeout=120)))
    return caches


def _cache_get(caches, key):
    for path, conn in caches:
        try:
            row = conn.execute(
                "SELECT content, error, http_status FROM answers WHERE key=?", (key,)
            ).fetchone()
        except sqlite3.Error:
            row = None
        if row is not None:
            return {"db": path.name, "content": row[0], "error": row[1], "http_status": row[2]}
    return None


def make_provider(cache_paths, model=MODEL, offline=True, judge_extra=0,
                  write_cache: Path | None = None):
    """Return (provider, calls list, caches list).  Offline never opens a socket."""
    from src.engine.mining.causal.analysis_provider import DeepSeekProvider, ProviderCallResult

    caches = _open_caches(cache_paths)
    calls = []
    write_conn = None
    if write_cache is not None:
        Path(write_cache).parent.mkdir(parents=True, exist_ok=True)
        write_conn = sqlite3.connect(write_cache, timeout=120)
        write_conn.execute(
            "CREATE TABLE IF NOT EXISTS answers ("
            "key TEXT PRIMARY KEY, model TEXT, thinking TEXT, max_tokens INTEGER,"
            "content TEXT, error TEXT, http_status INTEGER, created REAL)"
        )
        write_conn.commit()

    class ReplayProvider(DeepSeekProvider):
        def __init__(self):
            super().__init__()
            self._api_key = "offline-cache-only" if offline else self._api_key
            self._model = model

        def _post_once(self, messages, *, max_tokens=500, response_format=None,
                       timeout_seconds=None, thinking=None):
            eff = thinking or getattr(self, "_thinking", None)
            eff_max = int(max_tokens)
            if judge_extra and eff_max >= 18000:
                eff_max += int(judge_extra)
            key = cache_key(self._model, eff, eff_max, messages)
            hit = _cache_get(caches, key)
            meta = {
                "cache_key": key,
                "model": self._model,
                "thinking": eff or "",
                "max_tokens": eff_max,
                "response_format": response_format,
                "messages_sha256": fingerprint(messages),
                "system_sha256": fingerprint([m.get("content") for m in messages if m.get("role") == "system"]),
                "user_sha256": fingerprint([m.get("content") for m in messages if m.get("role") == "user"]),
                "message_count": len(messages),
                "roles": [m.get("role") for m in messages],
                "cache_status": "hit" if hit else "miss",
                "cache_db": hit["db"] if hit else "",
                "cache_error": (hit or {}).get("error"),
                "answer_chars": len((hit or {}).get("content") or "") if hit else 0,
            }
            calls.append(meta)
            if hit and hit["content"] is not None:
                return ProviderCallResult(hit["content"], hit.get("error"), False, hit.get("http_status"))
            if hit and hit.get("error"):
                return ProviderCallResult(None, hit["error"], False, hit.get("http_status"))
            if offline:
                return ProviderCallResult(None, "cache_miss", False)
            result = super()._post_once(
                messages, max_tokens=max_tokens, response_format=response_format,
                timeout_seconds=timeout_seconds,
                **({"thinking": thinking} if thinking is not None else {}),
            )
            if write_conn is not None and result.error_kind in (None, "empty_response", "invalid_response"):
                write_conn.execute(
                    "INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?)",
                    (key, self._model, eff or "", int(max_tokens),
                     result.content, result.error_kind,
                     getattr(result, "http_status", None), time.time()),
                )
                write_conn.commit()
            return result

    return ReplayProvider(), calls, caches


# ---------------------------------------------------------------------------
# no-case classification
# ---------------------------------------------------------------------------


def classify_no_case(judge, chain, candidate, model, provider) -> str:
    from src.engine.detection.redundancy.e_scope import candidate_scope_reason
    from src.engine.detection.redundancy.judge import (
        _action_facts, _session_of, _trigger_for,
    )
    from types import SimpleNamespace

    scope = candidate_scope_reason(candidate, chain)
    if scope:
        return "scope:" + str(scope)
    try:
        refusal = judge.refusal_verdict(chain, candidate)
    except Exception:
        refusal = None
    if refusal is not None:
        return "refusal_hit"
    if not judge._uses_records():
        return "no_records_path"
    session = _session_of(candidate, chain)
    cutoff = chain.target_when_start
    if model.records_open_authorization_as_of(cutoff, session):
        return "open_authorization"
    if model.records_failed_as_of(cutoff, session):
        return "records_failed"
    entries = model.entries_as_of(cutoff, session)
    if not entries:
        return "empty_records"
    value_lookup = getattr(model, "_records_value_as_of", None)
    if callable(value_lookup) and value_lookup(cutoff, session) is None:
        return "records_not_derived"
    facts = _action_facts(candidate, chain)
    node = SimpleNamespace(
        node_id=candidate.node_id,
        kind=facts["node_kind"],
        entity_keys=facts["keys"],
    )
    records = model.records_as_of(cutoff, session)
    trigger, checks, _named = _trigger_for(model, records, facts, cutoff, session, node)
    if not trigger or not checks:
        if facts["kind"] == "reply":
            return "no_change_reply"
        return "no_trigger_no_change"
    return "no_case_other"


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _candidate_from_node(node):
    from src.engine.detection.redundancy.recall import Candidate
    return Candidate(
        node_id=node.node_id,
        resource_cost=0,
        evidence={
            "what": node.what or "",
            "kind": node.kind,
            "entity_keys": dict(node.entity_keys or {}),
        },
        category="goal_inflation",
    )


def _node_map(idx):
    by_key = {}
    for kind in ("tool_execution", "llm_decision"):
        for node in idx.nodes_of_kind(kind):
            keys = node.entity_keys or {}
            for key in (keys.get("call_id"), keys.get("agent_message_unit")):
                if isinstance(key, str) and key:
                    by_key[key] = node
    return by_key


def build_trace(trace: str, index: dict, out: Path, cache_paths, *,
                units_file: Path | None = None, frame: bool = False,
                mode: str = "auto", judge_answers: bool = False,
                workdir: Path | None = None) -> dict:
    workdir = workdir or (out / "scratch")
    setup_env(Path(os.environ["INTENT_CODE"]), workdir)
    from src.engine.detection.redundancy.judge import (
        IntentJudge, StructuralJudge, _call_effect_and_resources, _session_of,
    )
    from src.engine.detection.redundancy.chain import extract_chain
    from src.engine.detection.redundancy.e_scope import candidate_scope_reason
    from src.engine.detection.redundancy.intent import build_intent_model
    from src.engine.modeling.graph.nodes import is_silent_reply
    from src.engine.modeling.graph.queries import GraphIndex
    graph = build_graph(trace, index)
    idx = GraphIndex(graph)
    model = build_intent_model(graph, None, idx=idx)
    provider, calls, caches = make_provider(cache_paths, offline=True)
    judge = IntentJudge(provider, model)
    wanted = []
    if units_file is not None:
        wanted = [u.strip() for u in Path(units_file).read_text(encoding="utf-8-sig").split() if u.strip()]
    units = []
    unit_status = []
    if wanted:
        by_key = _node_map(idx)
        for unit in wanted:
            node = by_key.get(unit)
            if node is None:
                unit_status.append({"unit": unit, "node_id": "", "status": "unit_not_in_graph", "reason": ""})
                continue
            units.append((unit, node, _candidate_from_node(node), None))
    if frame:
        structural_judge = StructuralJudge({})
        nodes = sorted(
            (n for n in idx.nodes_of_kind("tool_execution", "llm_decision") if not is_silent_reply(n)),
            key=lambda n: (n.when_start, n.node_id),
        )
        seen = {u for u, _n, _c, _ch in units}
        for order, node in enumerate(nodes):
            cand = _candidate_from_node(node)
            keys = node.entity_keys or {}
            unit = keys.get("call_id") or keys.get("agent_message_unit") or node.node_id
            if unit in seen:
                continue
            if structural_judge.judge_or_abstain(node.node_id) is not None:
                unit_status.append({"unit": unit, "node_id": node.node_id,
                                    "status": "skipped_structural", "reason": ""})
                continue
            if node.kind == "llm_decision" and not (node.what or "").strip():
                unit_status.append({"unit": unit, "node_id": node.node_id,
                                    "status": "skipped_empty_text", "reason": ""})
                continue
            if candidate_scope_reason(cand) is not None:
                unit_status.append({"unit": unit, "node_id": node.node_id,
                                    "status": "skipped_scope", "reason": str(candidate_scope_reason(cand))})
                continue
            units.append((unit, node, cand, None))
            seen.add(unit)

    items = []
    for order, (unit, node, cand, _chain) in enumerate(units):
        try:
            chain = extract_chain(graph, node.node_id, idx=idx)
        except Exception as exc:
            unit_status.append({"unit": unit, "node_id": node.node_id,
                                "status": "extract_failed", "reason": type(exc).__name__})
            continue
        items.append((order, unit, node, cand, chain))

    judge.prepare_many([(order, chain, cand) for order, _u, _n, cand, chain in items])
    rows = []
    ledger = list(unit_status)
    for order, unit, node, cand, chain in items:
        start_calls = len(calls)
        case = None
        rescue = False
        try:
            case = judge.build_case(chain, cand, order)
            if case is None and mode in {"auto", "rescue"}:
                session = _session_of(cand, chain)
                model.prepare_records([(session, chain.target_when_start)], provider)
                case = judge._build_records_case(chain, cand, order)
                rescue = case is not None
        except Exception as exc:
            ledger.append({"unit": unit, "node_id": node.node_id,
                           "status": "build_error", "reason": type(exc).__name__})
            continue
        if case is None:
            reason = classify_no_case(judge, chain, cand, model, provider)
            status = "no_case"
            if any(c.get("cache_status") == "miss" for c in calls[start_calls:]):
                status = "no_case_cache_miss"
            ledger.append({"unit": unit, "node_id": node.node_id,
                           "status": status, "reason": reason})
            continue
        # Render the exact trigger messages without judging (cache-only).
        call_start = len(calls)
        try:
            provider.judge_triggered_action(case.request)
        except Exception:
            pass
        call_meta = calls[call_start:] or [{}]
        meta = call_meta[-1]
        checks = [str(c) for c in case.checks]
        try:
            effect, _resources = _call_effect_and_resources(node)
        except Exception:
            effect = "unknown"
        own = []
        request_hash = fingerprint(case.request)
        cfg = config_info()
        row = {
            "unit": unit,
            "node_id": node.node_id,
            "node_kind": node.kind,
            "order": order,
            "session": _session_of(cand, chain),
            "cutoff": chain.target_when_start,
            "checks": checks,
            "family": core.family_of(checks),
            "trigger": case.trigger,
            "effect": effect,
            "own_result": own,
            "chars": len(json.dumps(case.request, ensure_ascii=False)),
            "request": case.request,
            "trace": trace,
            "rescue": rescue,
            "request_sha256": request_hash,
            "messages_sha256": meta.get("messages_sha256", ""),
            "system_sha256": meta.get("system_sha256", ""),
            "user_sha256": meta.get("user_sha256", ""),
            "cache_key": meta.get("cache_key", ""),
            "cache_status": meta.get("cache_status", "missing"),
            "cache_db": meta.get("cache_db", ""),
            "max_tokens": meta.get("max_tokens", 0),
            "thinking": meta.get("thinking", ""),
            "roles": ">".join(meta.get("roles") or []),
            "response_format": canonical(meta.get("response_format")),
            "config_sha256": config_digest(cfg),
            "parser_sha256": parser_info()["parser_sha256"],
            "prompt_version": _prompt_version(),
        }
        if judge_answers:
            try:
                verdict = judge.judge_many([case]).get(cand.node_id)
                row["verdict"] = getattr(verdict, "verdict", "")
                row["kind"] = getattr(verdict, "kind", "") or ""
                row["error"] = ""
            except Exception as exc:
                row["verdict"] = ""
                row["kind"] = ""
                row["error"] = type(exc).__name__
        rows.append(row)
        ledger.append({"unit": unit, "node_id": node.node_id,
                       "status": "built", "reason": "rescue" if rescue else ""})

    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / f"{trace}.requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_tsv(out / f"{trace}.unit-ledger.tsv", ledger,
              ["unit", "node_id", "status", "reason"])
    audit_rows = [{
        "unit": r["unit"], "node_id": r["node_id"], "trace": trace,
        "order": r["order"], "session": r["session"], "cutoff": r["cutoff"],
        "checks": ",".join(r["checks"]), "family": r["family"],
        "effect": r["effect"], "chars": r["chars"], "rescue": "1" if r["rescue"] else "0",
        "request_sha256": r["request_sha256"], "messages_sha256": r["messages_sha256"],
        "system_sha256": r["system_sha256"], "user_sha256": r["user_sha256"],
        "cache_key": r["cache_key"], "cache_status": r["cache_status"],
        "cache_db": r["cache_db"], "max_tokens": r["max_tokens"],
        "thinking": r["thinking"], "roles": r.get("roles", ""),
        "response_format": r.get("response_format", ""),
        "config_sha256": r["config_sha256"],
        "parser_sha256": r["parser_sha256"], "prompt_version": r["prompt_version"],
    } for r in rows]
    write_tsv(out / f"{trace}.message-audit.tsv", audit_rows,
              list(audit_rows[0].keys()) if audit_rows else
              ["unit", "node_id", "trace", "order", "session", "cutoff", "checks",
               "family", "effect", "chars", "rescue", "request_sha256",
               "messages_sha256", "system_sha256", "user_sha256", "cache_key",
               "cache_status", "cache_db", "max_tokens", "thinking", "roles",
               "response_format", "config_sha256", "parser_sha256",
               "prompt_version"])
    record_calls = [c for c in calls if c.get("thinking") == "disabled"]
    trigger_calls = [c for c in calls if c.get("thinking") != "disabled"]
    summary = {
        "trace": trace,
        "nodes": len(graph.nodes),
        "candidates": len(units),
        "built": len(rows),
        "rescue": sum(1 for r in rows if r["rescue"]),
        "status_counts": dict(collections.Counter(r["status"] for r in ledger)),
        "reason_counts": dict(collections.Counter(
            r["status"] + ":" + r["reason"] for r in ledger if r["reason"])),
        "cache_hit": sum(1 for r in rows if r["cache_status"] == "hit"),
        "cache_miss": sum(1 for r in rows if r["cache_status"] == "miss"),
        "cache_error": sum(1 for r in rows if r["cache_status"] not in {"hit", "miss"}),
        "record_requests": getattr(model, "checklist_request_count", 0),
        "record_cache_hits": getattr(model, "checklist_cache_hit_count", 0),
        "record_failures": len(getattr(model, "new_checklist_failures", {})),
        "provider_calls": len(calls),
        "record_call_cache_hits": sum(1 for c in record_calls if c.get("cache_status") == "hit"),
        "record_call_cache_misses": sum(1 for c in record_calls if c.get("cache_status") == "miss"),
        "trigger_call_cache_hits": sum(1 for c in trigger_calls if c.get("cache_status") == "hit"),
        "trigger_call_cache_misses": sum(1 for c in trigger_calls if c.get("cache_status") == "miss"),
        "seconds": round(time.time() - _START, 1),
    }
    write_json(out / f"{trace}.build-summary.json", summary)
    return summary


_START = time.time()


def _prompt_version() -> str:
    from src.engine.detection.redundancy import intent as I
    return I.trigger_judge_prompt_version()


# ---------------------------------------------------------------------------
# render (old or new code, old request rows only; no graph)
# ---------------------------------------------------------------------------


def render_requests(code: Path, requests_path: Path, out_path: Path,
                    cache_paths=(), workdir: Path | None = None,
                    judge_extra: int = 0) -> dict:
    setup_env(Path(code), workdir or (out_path.parent / "scratch-render"))
    proxy, calls, caches = make_provider(cache_paths, offline=True, judge_extra=judge_extra)
    rows = []
    for row in iter_rows(requests_path):
        req = row.get("request")
        if not isinstance(req, dict):
            continue
        start = len(calls)
        try:
            proxy.judge_triggered_action(req)
        except Exception:
            pass
        meta = (calls[start:] or [{}])[-1]
        cfg = config_info()
        rows.append({
            "unit": row.get("unit", ""),
            "trace": row.get("trace", ""),
            "checks": ",".join(str(c) for c in (row.get("checks") or [])),
            "family": row.get("family", ""),
            "chars": row.get("chars", 0),
            "request_sha256": fingerprint(req),
            "messages_sha256": meta.get("messages_sha256", ""),
            "system_sha256": meta.get("system_sha256", ""),
            "user_sha256": meta.get("user_sha256", ""),
            "cache_key": meta.get("cache_key", ""),
            "cache_status": meta.get("cache_status", "missing"),
            "cache_db": meta.get("cache_db", ""),
            "max_tokens": meta.get("max_tokens", 0),
            "thinking": meta.get("thinking", ""),
            "roles": ">".join(meta.get("roles") or []),
            "response_format": canonical(meta.get("response_format")),
            "config_sha256": config_digest(cfg),
            "parser_sha256": parser_info()["parser_sha256"],
            "prompt_version": _prompt_version(),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "cache_hit": sum(1 for r in rows if r["cache_status"] == "hit")}


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def _read_audit(path: Path):
    if path.suffix == ".tsv":
        return core.read_tsv(path)
    return list(iter_rows(path))


def compare(old_path: Path, new_path: Path, out_dir: Path,
            ledger_dir: Path | None = None) -> dict:
    old = {r["unit"]: r for r in _read_audit(old_path)}
    new = {r["unit"]: r for r in _read_audit(new_path)}
    ledger = {}
    if ledger_dir is not None:
        for path in sorted(Path(ledger_dir).rglob("*.unit-ledger.tsv")):
            for row in core.read_tsv(path):
                ledger.setdefault(row["unit"], row)
    rows = []
    for unit in sorted(set(old) | set(new)):
        o = old.get(unit, {})
        n = new.get(unit, {})
        reasons = []
        status = "same_all"
        if not o:
            status = "new_extra"
            reasons.append("no_old_request")
        elif not n:
            led = ledger.get(unit)
            if led is not None:
                status = "no_case"
                reasons.append(led.get("status", "") + ":" + led.get("reason", ""))
            else:
                status = "unit_missing"
                reasons.append("no_new_request")
        else:
            for field in ("request_sha256", "messages_sha256", "system_sha256",
                          "user_sha256", "config_sha256", "parser_sha256",
                          "max_tokens", "thinking"):
                if str(o.get(field, "")) != str(n.get(field, "")):
                    reasons.append(field + "_diff")
            if o.get("cache_status") != n.get("cache_status"):
                reasons.append("cache_status_diff")
            if not reasons:
                status = "same_all"
            elif any(x.startswith(("messages", "system", "user")) for x in reasons):
                status = "rejudge_prompt"
            elif "request_sha256_diff" in reasons:
                status = "rebuild_request"
            else:
                status = "rejudge_config"
        rows.append({
            "unit": unit, "trace": o.get("trace") or n.get("trace", ""),
            "old_status": o.get("cache_status", "missing"),
            "new_status": n.get("cache_status", "missing"),
            "ledger_status": (ledger.get(unit) or {}).get("status", ""),
            "ledger_reason": (ledger.get(unit) or {}).get("reason", ""),
            "status": status, "reason": ";".join(reasons),
            "old_request_sha256": o.get("request_sha256", ""),
            "new_request_sha256": n.get("request_sha256", ""),
            "old_messages_sha256": o.get("messages_sha256", ""),
            "new_messages_sha256": n.get("messages_sha256", ""),
            "old_system_sha256": o.get("system_sha256", ""),
            "new_system_sha256": n.get("system_sha256", ""),
            "old_user_sha256": o.get("user_sha256", ""),
            "new_user_sha256": n.get("user_sha256", ""),
            "old_config_sha256": o.get("config_sha256", ""),
            "new_config_sha256": n.get("config_sha256", ""),
            "old_parser_sha256": o.get("parser_sha256", ""),
            "new_parser_sha256": n.get("parser_sha256", ""),
            "old_prompt": o.get("prompt_version", ""),
            "new_prompt": n.get("prompt_version", ""),
            "old_max_tokens": o.get("max_tokens", ""),
            "new_max_tokens": n.get("max_tokens", ""),
            "old_thinking": o.get("thinking", ""),
            "new_thinking": n.get("thinking", ""),
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "request-comparison.tsv", rows, list(rows[0].keys()) if rows else ["unit"])
    stats = {
        "old_rows": len(old), "new_rows": len(new),
        "status_counts": dict(collections.Counter(r["status"] for r in rows)),
        "reason_counts": dict(collections.Counter(
            reason for r in rows for reason in r["reason"].split(";") if reason)),
        "old_cache_hits": sum(1 for r in old.values() if r.get("cache_status") == "hit"),
        "new_cache_hits": sum(1 for r in new.values() if r.get("cache_status") == "hit"),
    }
    write_json(out_dir / "request-comparison-summary.json", stats)
    return stats


# ---------------------------------------------------------------------------
# retry / answers
# ---------------------------------------------------------------------------


def retry_answers(trace: str, index: dict, requests_path: Path, out: Path,
                  cache_paths, units_file: Path | None = None,
                  online: bool = False, workdir: Path | None = None,
                  judge_extra: int = 0, write_cache: Path | None = None) -> dict:
    workdir = workdir or (out / "scratch-retry")
    setup_env(Path(os.environ["INTENT_CODE"]), workdir,
              api_key=os.environ.get("INTENT_API_KEY", "offline-cache-only"))
    from src.engine.detection.redundancy.judge import IntentJudge, _session_of
    from src.engine.detection.redundancy.chain import extract_chain
    from src.engine.detection.redundancy.intent import build_intent_model
    from src.engine.modeling.graph.queries import GraphIndex
    graph = build_graph(trace, index)
    idx = GraphIndex(graph)
    model = build_intent_model(graph, None, idx=idx)
    provider, calls, caches = make_provider(cache_paths, offline=not online,
                                            judge_extra=judge_extra,
                                            write_cache=write_cache)
    judge = IntentJudge(provider, model)
    by_key = _node_map(idx)
    wanted = {}
    for row in iter_rows(requests_path):
        if row.get("trace", trace) != trace:
            continue
        wanted[row.get("unit", "")] = row
    if units_file is not None:
        only = {u.strip() for u in Path(units_file).read_text(encoding="utf-8-sig").split() if u.strip()}
        wanted = {u: r for u, r in wanted.items() if u in only}
    cases = []
    for unit, row in wanted.items():
        node = by_key.get(unit)
        if node is None:
            continue
        try:
            chain = extract_chain(graph, node.node_id, idx=idx)
        except Exception:
            continue
        cand = _candidate_from_node(node)
        try:
            model.prepare_records([(_session_of(cand, chain), chain.target_when_start)], provider)
            case = judge._build_records_case(chain, cand, 0)
        except Exception:
            case = None
        if case is not None:
            cases.append((unit, row, case))
    outcomes = {}
    for unit, row, case in cases:
        start = len(calls)
        try:
            verdict = judge.judge_many([case]).get(case.candidate.node_id)
        except Exception as exc:
            outcomes[unit] = {"verdict": "", "kind": "", "error": type(exc).__name__}
            continue
        meta = calls[start:]
        outcomes[unit] = {
            "verdict": getattr(verdict, "verdict", ""),
            "kind": getattr(verdict, "kind", "") or "",
            "error": "" if getattr(verdict, "verdict", "") else "no_verdict",
            "cache_status": "hit" if any(c.get("cache_status") == "hit" for c in meta) else "miss",
            "messages_sha256": (meta[-1].get("messages_sha256", "") if meta else ""),
            "cache_key": (meta[-1].get("cache_key", "") if meta else ""),
        }
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for unit, row in wanted.items():
        res = outcomes.get(unit, {"verdict": "", "kind": "", "error": "no_case_or_unit"})
        error = res.get("error", "")
        if not error and res.get("verdict") == "CANNOT_DECIDE":
            error = "cache_miss" if res.get("cache_status") != "hit" else "cannot_decide"
        results.append({
            "unit": unit,
            "trace": trace,
            "cohort": "retry",
            "verdict": res.get("verdict", ""),
            "kind": res.get("kind", ""),
            "error": error,
            "cache_status": res.get("cache_status", "missing"),
            "messages_sha256": res.get("messages_sha256", ""),
            "cache_key": res.get("cache_key", ""),
            "request_sha256": row.get("request_sha256", ""),
        })
    with (out / f"{trace}.results.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            if row["cache_status"] == "hit" and row["verdict"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_tsv(out / f"{trace}.retry-ledger.tsv", results,
              ["unit", "trace", "cohort", "verdict", "kind", "error",
               "cache_status", "messages_sha256", "cache_key", "request_sha256"])
    summary = {
        "trace": trace, "units": len(wanted), "cases": len(cases),
        "answered": sum(1 for r in results if r["cache_status"] == "hit" and r["verdict"]),
        "missing": sum(1 for r in results if r["cache_status"] != "hit"),
        "cache_hit": sum(1 for r in results if r["cache_status"] == "hit"),
        "errors": dict(collections.Counter(r["error"] for r in results if r["error"])),
    }
    write_json(out / f"{trace}.retry-summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------


def coverage(labels_path: Path, manifest_path: Path, ledger_dir: Path,
             out_dir: Path) -> dict:
    labels = core.read_tsv(labels_path)
    manifest = core.read_tsv(manifest_path)
    scope = {(r["trace_id"], str(r["segment"])): r.get("in_scope", "1") for r in manifest}
    ledger = {}
    for path in sorted(Path(ledger_dir).rglob("*.unit-ledger.tsv")):
        for row in core.read_tsv(path):
            ledger.setdefault(row["unit"], row)
    rows = []
    for r in labels:
        if r.get("family") != "intent":
            continue
        key = (r["trace_id"], str(r["segment"]))
        if key not in scope:
            continue
        unit = r.get("unit", "")
        led = ledger.get(unit)
        if led is None:
            status, reason = "no_request", "not_in_sample_pool"
        else:
            status = led.get("status", "")
            reason = led.get("reason", "")
        rows.append({
            "uid": r.get("uid", ""), "unit": unit, "trace_id": r.get("trace_id", ""),
            "segment": r.get("segment", ""), "part": r.get("part", ""),
            "harness": r.get("harness", ""), "y": r.get("y", ""),
            "type": r.get("type", ""), "in_scope": scope[key],
            "status": status, "reason": reason,
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / "sample-coverage.tsv", rows, list(rows[0].keys()) if rows else ["uid"])
    stats = {
        "rows": len(rows),
        "by_part": dict(collections.Counter(r["part"] for r in rows)),
        "by_status": dict(collections.Counter(r["status"] for r in rows)),
        "by_status_reason": dict(collections.Counter(r["status"] + ":" + r["reason"] for r in rows)),
    }
    write_json(out_dir / "sample-coverage-summary.json", stats)
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fingerprint")
    p.add_argument("--code", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", nargs="*", default=[])
    p.add_argument("--out", required=True)

    p = sub.add_parser("build")
    p.add_argument("--code", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", nargs="*", default=[])
    p.add_argument("--units")
    p.add_argument("--frame", action="store_true")
    p.add_argument("--mode", choices=("case", "auto", "rescue"), default="auto")
    p.add_argument("--judge", action="store_true")

    p = sub.add_parser("render")
    p.add_argument("--code", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", nargs="*", default=[])
    p.add_argument("--judge-extra", type=int, default=0)

    p = sub.add_parser("compare")
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--ledger")
    p.add_argument("--out", required=True)

    p = sub.add_parser("retry")
    p.add_argument("--code", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", nargs="*", default=[])
    p.add_argument("--units")
    p.add_argument("--online", action="store_true")
    p.add_argument("--judge-extra", type=int, default=0)
    p.add_argument("--write-cache")

    p = sub.add_parser("coverage")
    p.add_argument("--labels", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ledger", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("send-list")
    p.add_argument("--labels", required=True)
    p.add_argument("--requests", nargs="+", required=True)
    p.add_argument("--ad-runs", nargs="*", default=[])
    p.add_argument("--out", required=True)

    p = sub.add_parser("audit")
    p.add_argument("--send-list", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)

    a = ap.parse_args()
    if a.cmd == "fingerprint":
        code = Path(a.code)
        setup_env(code, Path(a.out).parent / "scratch-fingerprint")
        info = {
            "code": str(code),
            "source_digest": tree_digest(code),
            "index_sha256": sha256_file(a.index),
            "labels_sha256": sha256_file(a.labels),
            "manifest_sha256": sha256_file(a.manifest),
            "cache": {Path(p).name: {"sha256": sha256_file(p)} for p in a.cache if Path(p).exists()},
            "config": config_info(),
            "parser": parser_info(),
        }
        info["config_sha256"] = config_digest(info["config"])
        write_json(Path(a.out), info)
        print(json.dumps({"source_digest": info["source_digest"],
                          "index_sha256": info["index_sha256"],
                          "config_sha256": info["config_sha256"],
                          "parser_sha256": info["parser"]["parser_sha256"]}, ensure_ascii=False))
    elif a.cmd == "build":
        os.environ["INTENT_CODE"] = a.code
        idx = json.loads(Path(a.index).read_text(encoding="utf-8"))["index"]
        summary = build_trace(a.trace, idx, Path(a.out), a.cache,
                              units_file=Path(a.units) if a.units else None,
                              frame=a.frame, mode=a.mode, judge_answers=a.judge)
        print(json.dumps(summary, ensure_ascii=False))
    elif a.cmd == "render":
        summary = render_requests(Path(a.code), Path(a.requests), Path(a.out), a.cache,
                                  judge_extra=a.judge_extra)
        print(json.dumps(summary, ensure_ascii=False))
    elif a.cmd == "compare":
        stats = compare(Path(a.old), Path(a.new), Path(a.out),
                        Path(a.ledger) if a.ledger else None)
        print(json.dumps(stats, ensure_ascii=False))
    elif a.cmd == "retry":
        os.environ["INTENT_CODE"] = a.code
        if a.online:
            sys.path.insert(0, r"D:\work\rq1-t2\bench1123")
            import lanes  # noqa: PLC0415
            os.environ["INTENT_API_KEY"] = lanes._ds_key()
        idx = json.loads(Path(a.index).read_text(encoding="utf-8"))["index"]
        summary = retry_answers(a.trace, idx, Path(a.requests), Path(a.out), a.cache,
                                units_file=Path(a.units) if a.units else None,
                                online=a.online, judge_extra=a.judge_extra,
                                write_cache=Path(a.write_cache) if a.write_cache else None)
        print(json.dumps(summary, ensure_ascii=False))
    elif a.cmd == "coverage":
        stats = coverage(Path(a.labels), Path(a.manifest), Path(a.ledger), Path(a.out))
        print(json.dumps(stats, ensure_ascii=False))
    elif a.cmd == "send-list":
        core.compile_send_list(a.labels, [Path(p) for p in a.requests], Path(a.out), a.ad_runs)
    elif a.cmd == "audit":
        core.audit_answers(a.send_list, a.results, a.out)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
