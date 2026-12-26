"""Shared setup for the e-new-1128 E run (copied from pilot-e-1126).

Only the code path and the batch table change; switches, env and request
construction are the pilot's.  The E prompts live in the pilot's code-r3
(the mprompt-1114 final line); final-1127's intent.py is the older v2 prompt,
so final-1127 is used for the eight batches' indexes, labels and structural
replay hits, not for building the intent request.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("RQ1_CODE", Path(__file__).resolve().parents[3])).resolve()
DATA = Path(os.environ.get("RQ1_DATA", Path.cwd())).resolve()
BATCHES = {
    batch: {
        "index": DATA / "indexes" / f"{batch}.json",
        "labels": DATA / "intent" / "labels" / f"{batch}.tsv",
        "run": DATA / "intent" / "runs" / batch,
    }
    for batch in ("pilot", "b1", "b2", "topup", "o3-opencode", "o3-antigravity", "o3-pi", "pi2")
}
CACHED = {}

MPROMPT_SWITCHES = (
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
)
PRODUCT_SWITCHES = (
    "RQ1_M1_REFUSAL_LIFT",
    "RQ1_P_INTENT_SOURCE_GATE",
    "RQ1_P_G3_PREMISE_PROOF",
    "RQ1_P_G5C_SHOWN_CONTENT",
    "RQ1_P_G8_ONE_TOOL_PROTOCOL",
)


def ds_key():
    # The provider checks availability before consulting its response cache.
    # Without a live key, ds_provider allows cache hits only.
    return os.environ.get("DEEPSEEK_API_KEY") or "offline-cache-only"


def setup_env(workdir: Path, cache_db: Path | None = None, call_log: Path | None = None):
    keep = {k: os.environ[k] for k in ("PILOT_RETRY_INVALID", "PILOT_JUDGE_EXTRA", "PILOT_BYPASS_INVALID_CACHE", "PILOT_CACHE_SALT", "PILOT_DUMP_MESSAGES")
            if k in os.environ}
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
        "ANALYSIS_API_KEY": ds_key(),
        "ANALYSIS_API_BASE": "https://api.deepseek.com",
        "ANALYSIS_MODEL": os.environ.get("PILOT_MODEL", "deepseek-flash"),
        "ANALYSIS_TIMEOUT_MS": "600000",
        "ANALYSIS_THINKING": "disabled",
        "ANALYSIS_JUDGE_THINKING": "enabled",
        "ANALYSIS_OUTPUT_TOKENS": "2400",
        "ANALYSIS_TRANSIENT_RETRIES": "8",
        "REDUNDANCY_LLM_BATCH_SIZE": "1",
        "REDUNDANCY_LLM_CHECKLIST_BATCH_SIZE": "1",
        "REDUNDANCY_LLM_JUDGE_ENABLED": "true",
        "PILOT_ANTHROPIC_BASE": "https://api.deepseek.com/anthropic",
        "PILOT_MODEL": "deepseek-flash",
    }
    for sw in (*MPROMPT_SWITCHES, *PRODUCT_SWITCHES):
        env[sw] = "1"
    if cache_db is not None:
        env["PILOT_CACHE_DB"] = str(cache_db)
    if call_log is not None:
        call_log.parent.mkdir(parents=True, exist_ok=True)
        env["PILOT_CALL_LOG"] = str(call_log)
    env.update(keep)
    os.environ.update(env)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(CODE))


def read_at(path, locations):
    with path.open("rb") as stream:
        for offset, size, _line in locations:
            stream.seek(offset)
            yield json.loads(stream.read(size))


def build_graph(trace: str, index: dict):
    from src.engine.modeling.observation.builder import ReplayState
    from src.engine.modeling.observation.records import (
        PendingCall,
        ReplayEvent,
        TraceBundle,
    )
    from src.engine.evaluation.units import agent_message_indices, model_message_id
    from src.engine.evaluation.background import (
        complete_background_results,
        complete_missing_results,
    )

    info = index[trace]
    part = (DATA / info["events_path"]).parent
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


def make_provider():
    from src.engine.mining.causal.analysis_provider import DeepSeekProvider
    import ds_provider

    return ds_provider.install(DeepSeekProvider)()


def build_intent_model(graph):
    from src.engine.detection.redundancy.intent import build_intent_model
    from src.engine.modeling.graph.queries import GraphIndex

    idx = GraphIndex(graph)
    return build_intent_model(graph, None, idx=idx)
