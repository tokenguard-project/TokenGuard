r"""One-shot structural check of every supplement trace for one source tree, alg-1114.

Same construction as acct/oneshot_all.py (final graph, each detector on its own), with the
two event-completion steps the product CLI replay applies first (evaluation/cli.py:
``complete_missing_results(complete_background_results(events))``), so the final graph
matches what the cli post pass judges.  No network, no model.

    python run_structure.py --code <export with src/> --out <new dir> [--workers 2] [--traces list.txt]
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(os.environ.get("RQ1_DATA", Path.cwd())).resolve()
INDEX = Path(os.environ.get("ONESHOT_INDEX", DATA / "indexes/ppt.json")).resolve()
os.environ["RQ1_DATA"] = str(DATA)
os.environ["ONESHOT_INDEX"] = str(INDEX)
PYTHON = Path(sys.executable)
# final-1127: A-D replay only.  The seven low-efficiency detectors live in the
# same DETECTOR_ORDER and are scored separately, so they must not enter this
# units table (their verdicts are not A-D labels).
_INEFF_DETECTORS = {
    "reuse_missed", "detour", "overfetch", "oversplit",
    "subagent_overdispatch", "ask_findable", "unverified_claim",
}
_AD_DETECTORS = [name for name in ("repetition_read", "verification_gap", "blind_retry",
                                   "zero_info_undo", "zero_info_repeat", "idle_loop",
                                   "d1_lines", "web_repeat", "contract_violation",
                                   "repeated_replace_anchor", "replace_mismatch",
                                   "noop_write", "poll_repeat", "search_seen", "reply_repeat",
                                   "subagent_task_repeat", "create_existing", "write_read_back",
                                   "known_premise", "reply_conditions",
                                   "wrapper_configuration_retry", "rejected_shell_syntax",
                                   "duplicate_function")]


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(root):
    rows = [(p.relative_to(root).as_posix(), file_digest(p)) for p in sorted((root / "src").rglob("*.py"))]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def free_gb():
    if os.name != "nt":
        if Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
        return float("inf")
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ("total", "avail", "totalpage", "availpage", "totalvirt", "availvirt", "extended")]
    value = Memory()
    value.length = ctypes.sizeof(value)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value))
    return value.avail / 1024**3


def deny_network(*args, **kwargs):
    raise RuntimeError("offline graph check forbids network")


def read_at(path, locations):
    with path.open("rb") as stream:
        for offset, size, _line in locations:
            stream.seek(offset)
            yield json.loads(stream.read(size))


def child(trace, code, out, digest):
    socket.create_connection = deny_network
    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    from dataclasses import fields
    from src.engine.modeling.observation.builder import ReplayState
    from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle
    from src.engine.detection.redundancy.structural_facts import compute_structural_facts, DETECTOR_ORDER
    from src.engine.evaluation.units import agent_message_indices, model_message_id
    from src.engine.evaluation.background import complete_background_results, complete_missing_results
    index = json.loads(INDEX.read_text(encoding="utf-8"))["index"][trace]
    part = (DATA / index["events_path"]).parent
    pending_fields = {field.name for field in fields(PendingCall)}
    calls = [PendingCall(**{key: value for key, value in row.items() if key in pending_fields})
             for row in read_at(part / "call_map.jsonl", index["call_map"]) if row.get("replayable")]
    event_fields = {field.name for field in fields(ReplayEvent)}
    events = []
    for row in read_at(part / "events.jsonl", index["events"]):
        values = {key: value for key, value in row.items() if key in event_fields}
        values["order_key"] = tuple(values["order_key"])
        if values.get("request_result_ids") is not None:
            values["request_result_ids"] = tuple(values["request_result_ids"])
        events.append(ReplayEvent(**values))
    events.sort(key=lambda event: (event.order_key, event.event_id))
    # The product cli replays these two completion steps before observing (cli.py:979).
    events = complete_missing_results(complete_background_results(events))
    metadata = next(read_at(part / "trace_index.jsonl", [index["metadata"]]))
    bundle_fields = {field.name for field in fields(TraceBundle)} - {"calls", "events"}
    bundle = TraceBundle(**{key: value for key, value in metadata.items() if key in bundle_fields},
                         calls=tuple(calls), events=tuple(events))
    message_units = {event_id: model_message_id(trace, number)
                     for event_id, number in agent_message_indices(bundle, strict=False).items()}
    started = time.time()
    state = ReplayState(bundle, message_units=message_units)
    for event in events:
        state.observe(event)
    graph = state.full_graph()[0]
    built = time.time()
    units = set(message_units.values())
    for node in graph.nodes.values():
        call = node.entity_keys.get("call_id")
        if node.kind == "tool_execution" and call:
            units.add(call)
    old = {}
    for detector in DETECTOR_ORDER:
        if detector in _INEFF_DETECTORS:
            continue
        for node_id, verdict in compute_structural_facts(graph, detectors=[detector]).items():
            node = graph.nodes[node_id]
            unit = (node.entity_keys.get("call_id") if node.kind in ("tool_execution", "tool_result")
                    else node.entity_keys.get("agent_message_unit"))
            old.setdefault(unit or node_id, []).append(
                [detector, node_id, verdict.kind, verdict.category, (verdict.rationale or "")[:400]])
    payload = {"trace": trace, "units": sorted(units), "old": old, "nodes": len(graph.nodes), "edges": len(graph.edges),
               "events": len(events), "build_seconds": round(built - started, 1),
               "detect_seconds": round(time.time() - built, 1),
               "detectors": [name for name in DETECTOR_ORDER if name not in _INEFF_DETECTORS],
               "verification": {"source": digest, "part": part.name, "cli_completion": True}}
    target = out / f"{trace}.json"
    target.with_suffix(".tmp").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    target.with_suffix(".tmp").replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--child")
    parser.add_argument("--digest")
    args = parser.parse_args()
    code, out = args.code.resolve(), args.out.resolve()
    if args.child:
        child(args.child, code, out, args.digest)
        return
    out.mkdir(parents=True, exist_ok=True)
    digest = source_digest(code)
    manifest = {"code": str(code), "source": digest, "index": file_digest(INDEX), "runner": file_digest(Path(__file__))}
    manifest_path = out / "run-manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("code, index or runner changed; use a new output directory")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    index = json.loads(INDEX.read_text(encoding="utf-8"))["index"]
    traces = sorted(index, key=lambda t: -len(index[t]["events"]))
    if args.traces:
        wanted = set(args.traces.read_text(encoding="utf-8-sig").split())
        traces = [t for t in traces if t in wanted]
    del index

    def done(trace):
        try:
            return json.loads((out / f"{trace}.json").read_text(encoding="utf-8"))["verification"]["source"] == digest
        except (OSError, ValueError, KeyError):
            return False

    todo = [t for t in traces if not done(t)]
    print(time.strftime("%H:%M:%S"), "traces", len(traces), "todo", len(todo), "source", digest[:12], flush=True)
    env = os.environ.copy()
    scratch = out / "scratch"
    scratch.mkdir(exist_ok=True)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(code), TOKEN_TOOL_DATA_DIR=str(scratch),
               TOKEN_TOOL_DATABASE_URL="sqlite:///" + (scratch / "check.db").as_posix())
    failed = []

    def run(trace):
        while free_gb() < 4:
            time.sleep(20)
        result = subprocess.run([str(PYTHON), "-X", "utf8", str(Path(__file__)), "--child", trace, "--code", str(code),
                                 "--out", str(out), "--digest", digest], env=env, cwd=code,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            failed.append(trace)
            (out / f"{trace}.err").write_text(result.stderr[-4000:], encoding="utf-8")
        print(time.strftime("%H:%M:%S"), "ok" if not result.returncode else "FAILED", trace, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))
    if source_digest(code) != digest:
        raise SystemExit("source changed during the run")
    missing = [t for t in traces if not done(t)]
    print(time.strftime("%H:%M:%S"), "finished; failed", len(failed), "missing", len(missing), flush=True)
    (out / ("run.done" if not missing else "run.incomplete")).write_text(
        json.dumps({"traces": len(traces), "missing": missing}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
