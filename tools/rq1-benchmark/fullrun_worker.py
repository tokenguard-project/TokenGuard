"""Single-graph replay worker for RQ1 v2 whole-benchmark orchestration.

The detector code is imported unchanged from the caller-selected source tree.
This worker only replays the accepted input index, builds the graph once,
computes structural facts once in DETECTOR_ORDER, and writes compact verdict
projections; it never serializes the graph itself.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fullrun_core import index_entry_digest, runner_digest, source_digest  # noqa: E402

WORKER_SCHEMA = "fullrun-worker/v2"
_FAST_MEMO_INSTALLED = False

INEFF_BY_KIND_PREFIX = {
    "reuse_missed": ("A.2", "reuse_missed"),
    "detour": ("F.4", "detour"),
    "overfetch": ("F.1", "overfetch"),
    "oversplit": ("F.2", "oversplit"),
    "subagent_overdispatch": ("F.3", "subagent_overdispatch"),
    "ask_findable": ("F.5", "ask_findable"),
    "unverified_claim": ("F.6", "unverified_claim"),
}


def detector_type(detector: str) -> str | None:
    for _kind, (small_type, name) in INEFF_BY_KIND_PREFIX.items():
        if detector == name:
            return small_type
    return None


def ineff_type_for_kind(kind: str | None):
    prefix = (kind or "").split(":", 1)[0]
    return INEFF_BY_KIND_PREFIX.get(prefix)


def _count(row: dict, name: str, fallback=0) -> int:
    counts = row.get("counts") or {}
    value = counts.get(name)
    if value is None:
        value = row.get(name, fallback)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(fallback)


def completion_row(row: dict, status: str = "done", reason: str = "") -> dict:
    """One parseable completion proof row.

    ``units``/``nodes``/``events`` are node-coverage evidence, not just a hit
    count.  The contract columns let a later merge reject a shard produced from
    a different index, source tree or runner instead of calling it zero-hit.
    """
    contract = row.get("contract") or {}
    verification = row.get("verification") or {}
    segments = row.get("segments") or []
    if isinstance(segments, (list, tuple)):
        segments_text = ",".join(str(value) for value in segments)
    else:
        segments_text = str(segments)
    return {
        "trace_id": row.get("trace", ""),
        "segment": segments_text,
        "index_key": row.get("index_key") or row.get("trace", ""),
        "status": status,
        "units": str(_count(row, "units", len(row.get("units") or []))),
        "node_units": str(_count(row, "node_units", len(row.get("node_units") or []))),
        "hits": str(_count(row, "ineff_hits", len(row.get("ineff_hits") or []))),
        "events": str(_count(row, "events", row.get("events", 0))),
        "nodes": str(_count(row, "nodes", row.get("nodes", 0))),
        "edges": str(_count(row, "edges", row.get("edges", 0))),
        "facts": str(_count(row, "facts", row.get("facts", 0))),
        "ad_units": str(_count(row, "ad_units", len(row.get("old") or {}))),
        "ad_rows": str(_count(row, "ad_rows")),
        "detector_count": str(len(row.get("detectors") or (verification.get("detectors") or []))),
        "verification": "ok" if verification.get("complete") else "missing",
        "index_sha256": contract.get("input_index_sha256", ""),
        "input_sha256": contract.get("index_entry_sha256", ""),
        "source_sha256": contract.get("source_code_sha256", ""),
        "runner_sha256": contract.get("runner_sha256", ""),
        "reason": reason,
    }


def classify_result(row: dict, expected_contract: dict | None = None,
                    entry_digests: dict | None = None) -> tuple[str, str]:
    """Classify one shard projection without ever turning a gap into a zero hit."""
    forced = row.get("missing_status") or row.get("forced_status")
    if forced:
        return str(forced), str(row.get("reason") or forced)
    if row.get("out_of_scope"):
        return "out_of_scope", str(row.get("reason") or "trace not in execution plan")
    if not row.get("ok"):
        return "failed", str(row.get("reason") or row.get("error_type") or "runner_error")
    verification = row.get("verification") or {}
    strict = bool(row.get("counts") or row.get("contract") or row.get("schema_version"))
    if strict and not (verification.get("cli_completion") and verification.get("graph_once")
                       and not verification.get("skip_facts")):
        return "invalid_completion", "verification_flags_missing"
    if strict:
        if not (row.get("detectors") or verification.get("detectors")):
            return "invalid_completion", "detector_order_missing"
        nodes = _count(row, "nodes", row.get("nodes", 0))
        events = _count(row, "events", row.get("events", 0))
        node_units = _count(row, "node_units", len(row.get("node_units") or []))
        if min(nodes, events, node_units) <= 0:
            return "invalid_completion", "no_node_coverage"
    contract = row.get("contract") or {}
    if expected_contract:
        pairs = (
            ("input_index_sha256", "stale_index", "input_index_sha256_mismatch"),
            ("source_code_sha256", "stale_source", "source_code_sha256_mismatch"),
            ("runner_sha256", "stale_runner", "runner_sha256_mismatch"),
        )
        for field, status, reason in pairs:
            expected = expected_contract.get(field)
            if expected and contract.get(field) != expected:
                return status, reason
        if entry_digests is not None:
            expected_entry = entry_digests.get(row.get("trace", ""))
            if expected_entry and contract.get("index_entry_sha256") != expected_entry:
                return "stale_input", "index_entry_sha256_mismatch"
        if not contract:
            return "stale_contract", "contract_missing"
    return "done", ""


def merge_trace_results(shards: list[dict], expected_contract: dict | None = None,
                        entry_digests: dict | None = None):
    hits, complete = [], []
    for row in sorted(shards, key=lambda item: item.get("trace", "")):
        status, reason = classify_result(row, expected_contract, entry_digests)
        complete.append(completion_row(row, status, reason))
        if status == "done":
            hits.extend(row.get("ineff_hits") or [])
    hits.sort(key=lambda hit: (hit.get("trace", ""), hit.get("unit", ""),
                               hit.get("type", ""), hit.get("detector", "")))
    return hits, complete


def duplicate_unit_traces(hits: list[dict]) -> list[dict]:
    """Report a unit appearing in more than one trace; never merge the traces."""
    seen: dict[str, set[str]] = {}
    for hit in hits:
        unit = str(hit.get("unit") or "")
        trace = str(hit.get("trace") or "")
        if unit:
            seen.setdefault(unit, set()).add(trace)
    return [{"unit": unit, "traces": ",".join(sorted(traces)), "trace_count": str(len(traces))}
            for unit, traces in sorted(seen.items()) if len(traces) > 1]


def attributed_unit(view, node, trace: str) -> str:
    """Project a low-efficiency graph hit onto the label unit namespace.

    Tool hits keep their call unit.  Reply hits, however, are labelled by the
    original message event id; ``View.unit`` deliberately returns the internal
    coalesced ``model:<trace>:mNNNN`` message identity, which is not the unit
    written in labels.v2.
    """
    keys = node.entity_keys or {}
    base = (view.unit(node) or keys.get("call_id") or keys.get("agent_message_unit") or "")
    base = str(base) if base else ""
    kind = getattr(node, "kind", "")
    if base and (kind in ("tool_execution", "tool_result") or not base.startswith("model:")):
        return base
    prompt_id = str(keys.get("prompt_id") or "")
    if prompt_id and kind not in ("tool_execution", "tool_result"):
        return prompt_id
    tail = str(getattr(node, "node_id", "")).rsplit(":", 1)[-1]
    if trace and tail.startswith(f"{trace}-e"):
        return tail
    return base or tail or str(getattr(node, "node_id", ""))


def install_exact_memoization() -> None:
    """Install the validated pure replay-local caches from dump_trace_fast.

    Every cache key captures the full input of the cached result; the option is
    opt-in so the unaccelerated worker remains the independent control.
    """
    global _FAST_MEMO_INSTALLED
    if _FAST_MEMO_INSTALLED:
        return
    from src.engine.detection.redundancy import ineff_candidates as ic
    from src.engine.detection.redundancy import ineff_facts as fl
    from src.engine.modeling.graph.facts import GraphFacts

    original_state = GraphFacts._state

    def state_memo(self, call_id, before):
        cutoff = math.inf if before is None else before
        history_all = self._results.get(call_id, ())
        history = [(position, event) for position, event in history_all if position < cutoff]
        completion = self._completions.get(call_id)
        completion_included = completion is not None and completion[0] < cutoff
        ending = self._endings.get(call_id)
        ending_included = ending is not None and ending[0] < cutoff
        key = (call_id, len(history), history[-1][0] if history else None,
               ending_included, completion_included)
        cache = getattr(self, "_state_memo_exact", None)
        if cache is None:
            cache = {}
            self._state_memo_exact = cache
        if key in cache:
            return cache[key]
        result = original_state(self, call_id, before)
        cache[key] = result
        return result

    GraphFacts._state = state_memo

    original_check_kind = fl._check_kind
    check_cache = {}

    def check_kind_memo(view, node, changed_paths):
        key = (node.node_id, tuple(changed_paths or ()))
        if key not in check_cache:
            check_cache[key] = original_check_kind(view, node, changed_paths)
        return check_cache[key]

    fl._check_kind = check_kind_memo

    original_stage_groups = ic._stage_groups
    stage_cache = {}

    def stage_groups_memo(command):
        key = command or ""
        if key not in stage_cache:
            stage_cache[key] = [(list(stage), piped) for stage, piped in original_stage_groups(command)]
        return [(list(stage), piped) for stage, piped in stage_cache[key]]

    ic._stage_groups = stage_groups_memo

    original_command_effect = fl.command_effect
    effect_cache = {}

    def command_effect_memo(command):
        key = command or ""
        if key not in effect_cache:
            effect_cache[key] = original_command_effect(command)
        return effect_cache[key]

    fl.command_effect = command_effect_memo
    _FAST_MEMO_INSTALLED = True


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_at(path: Path, locations):
    with path.open("rb") as stream:
        for offset, size, _line in locations:
            stream.seek(offset)
            yield json.loads(stream.read(size))


def deny_network(*args, **kwargs):
    raise RuntimeError("offline graph replay forbids network")


def load_index(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["index"]


def build_graph(trace: str, index_entry: dict):
    from dataclasses import fields
    from src.engine.evaluation.background import complete_background_results, complete_missing_results
    from src.engine.evaluation.units import agent_message_indices, model_message_id
    from src.engine.modeling.observation.builder import ReplayState
    from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle
    from src.engine.detection.redundancy import ineff_facts as fl

    part = Path(index_entry["events_path"]).parent
    pending_fields = {field.name for field in fields(PendingCall)}
    raw_rows = list(read_at(part / "call_map.jsonl", index_entry["call_map"]))
    calls = [PendingCall(**{key: value for key, value in row.items() if key in pending_fields})
             for row in raw_rows if row.get("replayable")]
    event_fields = {field.name for field in fields(ReplayEvent)}
    events = []
    for row in read_at(part / "events.jsonl", index_entry["events"]):
        values = {key: value for key, value in row.items() if key in event_fields}
        values["order_key"] = tuple(values["order_key"])
        if values.get("request_result_ids") is not None:
            values["request_result_ids"] = tuple(values["request_result_ids"])
        events.append(ReplayEvent(**values))
    events.sort(key=lambda event: (event.order_key, event.event_id))
    events = complete_missing_results(complete_background_results(events))
    metadata = next(read_at(part / "trace_index.jsonl", [index_entry["metadata"]]))
    bundle_fields = {field.name for field in fields(TraceBundle)} - {"calls", "events"}
    bundle = TraceBundle(**{key: value for key, value in metadata.items() if key in bundle_fields},
                         calls=tuple(calls), events=tuple(events))
    message_units = {event_id: model_message_id(trace, number)
                     for event_id, number in agent_message_indices(bundle, strict=False).items()}
    state = ReplayState(bundle, message_units=message_units)
    for event in events:
        state.observe(event)
    graph = state.full_graph()[0]
    fl.attach_raw_call_facts(graph, raw_rows)
    return graph, events, message_units


def run_trace(trace: str, index_path: str | Path, out: str | Path, *,
              segments=None, index_sha256: str | None = None,
              source_sha256: str | None = None, fast_memo: bool = False) -> dict:
    """Replay one index key and write one compressed projection JSON."""
    started = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": WORKER_SCHEMA, "trace": trace, "index_key": trace, "ok": False}
    try:
        socket.create_connection = deny_network
        socket.socket.connect = deny_network
        socket.socket.connect_ex = deny_network
        index_bytes = Path(index_path).read_bytes()
        index = json.loads(index_bytes)["index"]
        if trace not in index:
            raise KeyError("trace key absent from accepted input index")
        entry = index[trace]
        from src.engine.detection.redundancy import ineff_facts as fl
        from src.engine.detection.redundancy.structural_facts import DETECTOR_ORDER, compute_structural_facts
        from src.engine.modeling.graph.queries import GraphIndex

        if fast_memo:
            install_exact_memoization()
        graph, events, message_units = build_graph(trace, entry)
        built = time.time()
        idx = GraphIndex(graph)
        facts = compute_structural_facts(graph, detectors=list(DETECTOR_ORDER), idx=idx)
        detected = time.time()
        units = set(message_units.values())
        for node in graph.nodes.values():
            call = node.entity_keys.get("call_id")
            if node.kind == "tool_execution" and call:
                units.add(call)
        view = fl.View(graph)
        node_units = set()
        for node in graph.nodes.values():
            unit = attributed_unit(view, node, trace)
            if unit:
                node_units.add(unit)
        ad, ineff_hits, detail = {}, [], []
        # A-D compatibility: reproduce run_structure.py exactly.  Each A-D
        # detector is evaluated separately on the same graph so secondary
        # candidates and detector names survive; the collapsed all-detector
        # table is reserved for low-efficiency priority selection only.
        ad_detector_names = [name for name in DETECTOR_ORDER if detector_type(name) is None]
        for detector in ad_detector_names:
            for node_id, verdict in compute_structural_facts(graph, detectors=[detector], idx=idx).items():
                node = graph.nodes.get(node_id)
                if node is None:
                    continue
                unit = (view.unit(node) or node.entity_keys.get("call_id")
                        or node.entity_keys.get("agent_message_unit") or node_id)
                ad.setdefault(unit, []).append([detector, node_id, verdict.kind, verdict.category,
                                                (verdict.rationale or "")[:400]])
        for rows in ad.values():
            rows.sort()
        for node_id, verdict in sorted(facts.items()):
            node = graph.nodes.get(node_id)
            if node is None:
                continue
            low = ineff_type_for_kind(verdict.kind)
            if not low:
                continue
            unit = attributed_unit(view, node, trace)
            small_type, low_detector = low
            ineff_hits.append({"unit": unit, "type": small_type, "detector": low_detector,
                               "trace": trace, "harness": getattr(view, "harness", "")})
            detail.append({"unit": unit, "node_id": node_id, "kind": verdict.kind,
                           "type": small_type, "detector": low_detector,
                           "rationale": (verdict.rationale or "")[:500]})
        ineff_hits.sort(key=lambda row: (row["unit"], row["type"], row["detector"]))
        contract = {
            "input_index_sha256": index_sha256 or hashlib.sha256(index_bytes).hexdigest(),
            "index_entry_sha256": index_entry_digest(entry),
            "source_code_sha256": source_sha256 or "",
            "runner_sha256": runner_digest(Path(__file__), Path(__file__).with_name("fullrun.py")),
        }
        counts = {
            "units": len(units), "node_units": len(node_units), "ineff_hits": len(ineff_hits),
            "events": len(events), "nodes": len(graph.nodes), "edges": len(graph.edges),
            "facts": len(facts), "ad_units": len(ad), "ad_rows": sum(len(rows) for rows in ad.values()),
        }
        result.update({
            "ok": True, "status": "done", "units": sorted(units),
            "node_units": sorted(node_units), "old": ad, "ineff_hits": ineff_hits,
            "ineff_detail": detail, "nodes": len(graph.nodes), "edges": len(graph.edges),
            "events": len(events), "build_seconds": round(built - started, 1),
            "detect_seconds": round(detected - built, 1), "detectors": list(DETECTOR_ORDER),
            "facts": len(facts), "segments": list(segments or []), "contract": contract,
            "counts": counts, "fast_memo": bool(fast_memo),
            "verification": {"cli_completion": True, "graph_once": True, "skip_facts": False,
                             "detector_count": len(DETECTOR_ORDER),
                             "node_coverage": bool(node_units),
                             "fast_memo": bool(fast_memo), "complete": True},
        })
    except Exception:
        result["error"] = traceback.format_exc(limit=8)
        result["error_type"] = type(sys.exc_info()[1]).__name__
        result["verification"] = {"cli_completion": False, "graph_once": False,
                                  "skip_facts": False, "complete": False}
    result["elapsed_seconds"] = round(time.time() - started, 1)
    target = out / f"{trace}.json.gz"
    tmp = out / f"{trace}.json.gz.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(target)
    plain = {key: result.get(key) for key in
             ("schema_version", "trace", "index_key", "ok", "status", "units", "node_units", "old",
              "nodes", "edges", "events", "facts", "detectors", "segments", "contract", "counts",
              "verification", "fast_memo", "error_type") if key in result}
    (out / f"{trace}.json").write_text(json.dumps(plain, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--code", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--segments", default="")
    parser.add_argument("--index-sha", default="")
    parser.add_argument("--source-sha", default="")
    parser.add_argument("--fast-memo", action="store_true")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(args.code).resolve()))
    segments = [value for value in args.segments.split(",") if value]
    source_sha = args.source_sha or source_digest(args.code)
    result = run_trace(args.trace, args.index, args.out, segments=segments,
                       index_sha256=args.index_sha or None, source_sha256=source_sha,
                       fast_memo=args.fast_memo)
    print(json.dumps({"trace": args.trace, "ok": result.get("ok"), "events": result.get("events", 0),
                      "facts": result.get("facts", 0), "node_units": result.get("counts", {}).get("node_units", 0),
                      "fast_memo": bool(args.fast_memo), "elapsed": result.get("elapsed_seconds", 0)},
                     ensure_ascii=False), flush=True)
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
