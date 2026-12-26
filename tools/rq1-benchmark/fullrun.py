"""Orchestrate the RQ1 v2 whole-benchmark replay.

This CLI never guesses legacy input paths.  Expensive replay starts only from
an accepted inputs-accepted/v1 file whose release hashes and segment accounting
validate successfully.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fullrun_core import (index_entry_digest, read_tsv, runner_digest, sha256_file, source_digest,
                          summarize_completion, validate_inputs_accepted)
from fullrun_intent import compare_request_rows, package_intent_results
from fullrun_worker import (classify_result, duplicate_unit_traces, merge_trace_results)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_tsv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["index"]


def _range_bytes(locations) -> int:
    total = 0
    for location in locations or []:
        if isinstance(location, (list, tuple)) and len(location) >= 2:
            total += int(location[1])
    return total


def entry_bytes(entry: dict) -> int:
    """Uncompressed input bytes for size-aware scheduling of large traces."""
    metadata = entry.get("metadata") or []
    if (isinstance(metadata, (list, tuple)) and len(metadata) >= 2
            and all(isinstance(value, int) for value in metadata[:2])):
        metadata_bytes = int(metadata[1])
    else:
        metadata_bytes = _range_bytes(metadata)
    return _range_bytes(entry.get("events")) + _range_bytes(entry.get("call_map")) + metadata_bytes


def build_execution_plan(accepted_report: dict) -> dict:
    index = load_index(accepted_report["input_index"])
    grouped = {}
    for row in accepted_report.get("ready_segments", []):
        key = row.get("index_key") or row.get("trace_id")
        item = grouped.setdefault(key, {"index_key": key, "trace_ids": set(), "segments": []})
        item["trace_ids"].add(row.get("trace_id", ""))
        item["segments"].append(row.get("segment", ""))
    rows = []
    for key, item in grouped.items():
        entry = index.get(key) or {}
        events = len(entry.get("events") or [])
        rows.append({
            "index_key": key,
            "trace_id": ",".join(sorted(item["trace_ids"])),
            "segments": ",".join(sorted(item["segments"])),
            "segment_rows": str(len(item["segments"])),
            "events": str(events),
            "bytes": str(entry_bytes(entry)),
            "status": "ready" if key in index else "missing_index_key",
        })
    rows.sort(key=lambda row: (-int(row["events"]), row["index_key"]))
    blocked = accepted_report.get("blocked_segments", [])
    return {"run_rows": rows, "blocked_rows": blocked,
            "totals": {"unique_traces": len(rows), "ready_segments": len(accepted_report.get("ready_segments", [])),
                       "blocked_segments": len(blocked)}}


def cmd_preflight(args) -> int:
    report = validate_inputs_accepted(args.inputs, args.release)
    write_json(Path(args.out) / "preflight.json", report)
    rows = report["ready_segments"] + report["blocked_segments"]
    write_tsv(Path(args.out) / "input-coverage.tsv", rows,
              ["trace_id", "segment", "index_key", "status", "reason"])
    print(json.dumps({"ok": report["ok"], "can_run": report["can_run"], "coverage": report["coverage"]}, ensure_ascii=False))
    return 0


def cmd_plan(args) -> int:
    report = validate_inputs_accepted(args.inputs, args.release)
    plan = build_execution_plan(report)
    out = Path(args.out)
    write_json(out / "execution-plan.json", plan)
    write_tsv(out / "run-plan.tsv", plan["run_rows"],
              ["index_key", "trace_id", "segments", "segment_rows", "events", "bytes", "status"])
    write_tsv(out / "trace-segments.tsv", plan["run_rows"],
              ["index_key", "trace_id", "segments", "events", "bytes"])
    write_tsv(out / "blocked-inputs.tsv", plan["blocked_rows"], ["trace_id", "segment", "status", "reason"])
    write_json(out / "preflight.json", report)
    print(json.dumps(plan["totals"], ensure_ascii=False))
    return 0


def read_projection(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _load_plan_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("run_rows") or [])
    return read_tsv(path)


def _expected_keys(args) -> list[str]:
    rows = []
    if getattr(args, "plan", ""):
        rows = _load_plan_rows(args.plan)
    elif getattr(args, "traces", ""):
        rows = [{"index_key": line.strip()} for line in
                Path(args.traces).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    keys = []
    for row in rows:
        key = str(row.get("index_key") or row.get("trace_id") or "").strip()
        if key and key not in keys:
            keys.append(key)
    return keys


def _contract_args(args, keys: list[str]) -> tuple[dict, dict]:
    """Return (expected contract, per-entry digests) for a merge."""
    contract = {}
    entries = {}
    if getattr(args, "index", ""):
        index_data = json.loads(Path(args.index).read_text(encoding="utf-8"))
        index = index_data.get("index") or {}
        contract["input_index_sha256"] = sha256_file(args.index)
        for key in keys:
            if key in index:
                entries[key] = index_entry_digest(index[key])
    source_sha = getattr(args, "source_sha", "")
    if not source_sha and getattr(args, "source", ""):
        source_sha = source_digest(args.source)
    if source_sha:
        contract["source_code_sha256"] = source_sha
    runner_sha = getattr(args, "runner_sha", "")
    if not runner_sha:
        runner_sha = runner_digest(Path(__file__).with_name("fullrun_worker.py"),
                                   Path(__file__).with_name("fullrun.py"))
    contract["runner_sha256"] = runner_sha
    return contract, entries


def cmd_merge_graph(args) -> int:
    shard_dir = Path(args.shards)
    out = Path(args.out)
    expected_keys = _expected_keys(args)
    expected = set(expected_keys)
    gzip_paths = {path.name[:-8]: path for path in sorted(shard_dir.glob("*.json.gz"))}
    plain_paths = {path.name[:-5]: path for path in sorted(shard_dir.glob("*.json"))
                   if not path.name.endswith(".json.gz")}
    tmp_paths = {path.name[:-12]: path for path in sorted(shard_dir.glob("*.json.gz.tmp"))}
    file_keys = set(gzip_paths) | set(plain_paths) | set(tmp_paths)
    scope_known = bool(expected_keys)
    if not expected_keys:
        expected_keys = sorted(file_keys)
    expected = set(expected_keys)
    all_keys = list(expected_keys) + sorted(file_keys - expected)
    contract, entries = _contract_args(args, all_keys)

    shards = []
    for key in expected_keys:
        if key in gzip_paths:
            try:
                row = read_projection(gzip_paths[key])
            except Exception as exc:
                row = {"trace": key, "ok": False, "forced_status": "corrupt_gzip",
                       "reason": f"corrupt_gzip:{type(exc).__name__}"}
            else:
                if row.get("trace") != key:
                    row["forced_status"] = "trace_mismatch"
                    row["reason"] = "shard_trace_differs_from_plan_key"
            shards.append(row)
        elif key in tmp_paths:
            shards.append({"trace": key, "ok": False, "forced_status": "interrupted_write",
                           "reason": "partial_gzip_tmp"})
        elif key in plain_paths:
            shards.append({"trace": key, "ok": False, "forced_status": "plain_only",
                           "reason": "ad_json_without_gzip"})
        else:
            shards.append({"trace": key, "ok": False, "forced_status": "not_run",
                           "reason": "no_shard"})
    for key in sorted((set(gzip_paths) | set(plain_paths) | set(tmp_paths)) - expected):
        shards.append({"trace": key, "ok": False, "out_of_scope": True,
                       "reason": "trace_not_in_plan"})

    hits, complete = merge_trace_results(shards, expected_contract=contract or None,
                                         entry_digests=entries or None)
    source_by_key = {key: str(plain_paths.get(key) or gzip_paths.get(key) or "")
                     for key in all_keys}
    for row in complete:
        row["source"] = source_by_key.get(row["trace_id"], "")

    unit_rows = []
    hit_counts = {}
    for hit in hits:
        hit_counts[(hit.get("trace"), hit.get("unit"))] = hit_counts.get((hit.get("trace"), hit.get("unit")), 0) + 1
    for row in shards:
        status, _reason = classify_result(row, contract or None, entries or None)
        if status != "done":
            continue
        trace = row.get("trace", "")
        units = set(row.get("node_units") or ()) | set(row.get("units") or ())
        source = source_by_key.get(trace, "")
        for unit in sorted(units):
            unit_rows.append({"trace_id": trace, "segment": "", "unit": unit,
                              "status": "done", "hits": str(hit_counts.get((trace, unit), 0)),
                              "reason": "", "source": source})

    duplicates = duplicate_unit_traces(hits)
    # Done traces are represented by their unit rows only: a label unit with no
    # graph node must stay "not listed" instead of being covered by a trace-wide
    # zero hit.  Failed traces keep a trace row so every unit inherits the gap.
    scoring_rows = [
        {"trace_id": row["trace_id"], "segment": row["segment"], "unit": "",
         "status": row["status"], "hits": row["hits"], "reason": row["reason"],
         "source": row["source"]}
        for row in complete if row["status"] != "done"
    ] + unit_rows
    write_tsv(out / "ineff_hits.tsv", hits, ["unit", "type", "detector", "trace", "harness"])
    write_tsv(out / "graph-complete.tsv", complete,
              ["trace_id", "segment", "index_key", "status", "units", "node_units", "hits",
               "events", "nodes", "edges", "facts", "ad_units", "ad_rows", "detector_count",
               "verification", "index_sha256", "input_sha256", "source_sha256",
               "runner_sha256", "source", "reason"])
    write_tsv(out / "graph-complete-units.tsv", unit_rows,
              ["trace_id", "segment", "unit", "status", "hits", "reason", "source"])
    write_tsv(out / "graph-complete-scoring.tsv", scoring_rows,
              ["trace_id", "segment", "unit", "status", "hits", "reason", "source"])
    write_tsv(out / "unit-trace-duplicates.tsv", duplicates,
              ["unit", "traces", "trace_count"])
    status_counts = {}
    for row in complete:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    summary = {"expected": len(expected_keys) if expected_keys else len(shards),
               "scope_known": scope_known,
               "shards": len(shards), "ok": sum(1 for row in shards if row.get("ok")),
               "failed": sum(1 for row in shards if not row.get("ok")),
               "hits": len(hits), "status_counts": status_counts,
               "completion": summarize_completion(complete),
               "duplicate_units": len(duplicates), "contract": contract}
    write_json(out / "graph-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    bad = sum(count for status, count in status_counts.items() if status != "done")
    return 0 if not bad or args.allow_failures else 2


def _run_one(args, trace: str, shard_dir: Path) -> tuple[str, int]:
    log_path = shard_dir / f"{trace}.log"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).with_name("fullrun_worker.py")),
               "--trace", trace, "--index", args.index, "--code", args.code, "--out", str(shard_dir),
               "--index-sha", args.index_sha, "--source-sha", args.source_sha]
    segments = (getattr(args, "segment_map", {}) or {}).get(trace, "")
    if segments:
        command += ["--segments", segments]
    if args.fast_memo:
        command.append("--fast-memo")
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                              cwd=args.code, text=True, encoding="utf-8", errors="replace")
    return trace, proc.returncode


def _shard_contract_matches(path: Path, contract: dict) -> bool:
    try:
        row = read_projection(path)
    except Exception:
        return False
    actual = row.get("contract") or {}
    return all(not value or actual.get(key) == value for key, value in contract.items())


def cmd_run_graph(args) -> int:
    shard_dir = Path(args.out) / "graph-shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    keys = [line.strip() for line in Path(args.traces).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if args.limit:
        keys = keys[:args.limit]
    args.index_sha = args.index_sha or sha256_file(args.index)
    args.source_sha = args.source_sha or source_digest(args.code)
    segment_map = {}
    if getattr(args, "segments_file", "") and Path(args.segments_file).exists():
        for row in read_tsv(args.segments_file):
            key = str(row.get("index_key") or "").strip()
            if key:
                segment_map[key] = str(row.get("segments") or "")
    args.segment_map = segment_map
    expected_contract = {"input_index_sha256": args.index_sha,
                         "source_code_sha256": args.source_sha,
                         "runner_sha256": runner_digest(Path(__file__).with_name("fullrun_worker.py"),
                                                         Path(__file__).with_name("fullrun.py"))}
    pending = []
    for key in keys:
        target = shard_dir / f"{key}.json.gz"
        if not target.exists() or args.force or (args.recheck and not _shard_contract_matches(target, expected_contract)):
            pending.append(key)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for trace, rc in pool.map(lambda key: _run_one(args, key, shard_dir), pending):
            if rc:
                failures.append(trace)
            print(json.dumps({"trace": trace, "ok": not rc}), flush=True)
    merge_traces = args.traces
    if args.limit:
        merge_traces = str(Path(args.out) / "selected-traces.txt")
        Path(merge_traces).write_text("\n".join(keys) + "\n", encoding="utf-8")
    merge_args = argparse.Namespace(shards=str(shard_dir), out=args.out, allow_failures=True,
                                    plan="", traces=merge_traces,
                                    index=args.index, source="", source_sha=args.source_sha,
                                    runner_sha=expected_contract["runner_sha256"])
    rc = cmd_merge_graph(merge_args)
    write_json(Path(args.out) / "graph-run-status.json", {"requested": len(keys), "already_done": len(keys) - len(pending),
                                                          "attempted": len(pending), "failed_keys": failures,
                                                          "contract": expected_contract,
                                                          "smoke": bool(args.smoke),
                                                          "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return 2 if failures else rc


def cmd_intent_audit(args) -> int:
    old_rows, new_rows = [], []
    for path in args.old:
        old_rows.extend(read_jsonl(path))
    for path in args.new:
        new_rows.extend(read_jsonl(path))
    rows = compare_request_rows(old_rows, new_rows)
    out = Path(args.out)
    write_tsv(out / "intent-request-hash-comparison.tsv", rows,
              ["uid", "comparison", "old_hash", "new_hash", "old_semantic_hash", "new_semantic_hash",
               "old_model", "new_model", "old_system", "new_system"])
    counts = {}
    for row in rows:
        counts[row["comparison"]] = counts.get(row["comparison"], 0) + 1
    write_json(out / "intent-audit-summary.json", {"rows": len(rows), "counts": counts})
    print(json.dumps({"rows": len(rows), "counts": counts}, ensure_ascii=False))
    return 0


def cmd_intent_package(args) -> int:
    send_rows = []
    for path in args.send_list:
        send_rows.extend(read_jsonl(path))
    result_rows = []
    for path in args.results:
        result_rows.extend(read_jsonl(path))
    label_rows = []
    if args.labels:
        label_rows = list(csv.DictReader(Path(args.labels).open(encoding="utf-8-sig"), delimiter="\t"))
    source = ";".join(str(path) for path in args.results)
    rows, summary = package_intent_results(send_rows, result_rows, label_rows, source=source)
    out = Path(args.out)
    write_tsv(out / "intent-complete.tsv", rows,
              ["trace_id", "segment", "unit", "status", "hits", "source", "reason", "retries"])
    write_json(out / "intent-package-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--inputs", required=True); p.add_argument("--release", required=True); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_preflight)
    p = sub.add_parser("plan")
    p.add_argument("--inputs", required=True); p.add_argument("--release", required=True); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("run-graph")
    p.add_argument("--index", required=True); p.add_argument("--code", required=True); p.add_argument("--traces", required=True)
    p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true"); p.add_argument("--smoke", action="store_true")
    p.add_argument("--segments-file", default=""); p.add_argument("--index-sha", default="")
    p.add_argument("--source-sha", default=""); p.add_argument("--fast-memo", action="store_true")
    p.add_argument("--recheck", action="store_true")
    p.set_defaults(func=cmd_run_graph)
    p = sub.add_parser("merge-graph")
    p.add_argument("--shards", required=True); p.add_argument("--out", required=True); p.add_argument("--allow-failures", action="store_true")
    p.add_argument("--plan", default=""); p.add_argument("--traces", default="")
    p.add_argument("--index", default=""); p.add_argument("--source", default="")
    p.add_argument("--source-sha", default=""); p.add_argument("--runner-sha", default="")
    p.set_defaults(func=cmd_merge_graph)
    p = sub.add_parser("intent-audit")
    p.add_argument("--old", nargs="+", required=True); p.add_argument("--new", nargs="+", required=True); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_intent_audit)
    p = sub.add_parser("intent-package")
    p.add_argument("--send-list", nargs="+", required=True); p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--labels"); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_intent_package)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
