#!/usr/bin/env python3
"""Audit WildClaw evidence views: pairing, capability matrix, explicit gaps.

Reads only decode output (views/*.jsonl + *.meta.json) plus the sample
manifest. Produces per-run audit rows and a summary whose every count carries
its denominator. This is a structural description of the evidence: no
redundancy rates, no redundancy-type labels, no success claims.

CLI:
    audit.py --data D
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CAPABILITIES = (
    "text_open_discovery",
    "image_discovery",
    "prefix_visibility",
    "state_criteria",
    "cost_statistics",
    "final_quality_verification",
)


def _cap(level, limitations=None, source_refs=None):
    return {"level": level, "limitations": list(limitations or []),
            "source_refs": list(source_refs or [])}


def _branch_ids(events):
    """Branch key per source record: nearest fork-child chain, else 'main'."""
    parent_of = {}
    for event in events:
        rid = event.get("source_event_id")
        if rid is not None and rid not in parent_of:
            parent_of[rid] = event.get("parent_id")
    children = Counter(p for p in parent_of.values() if p is not None)
    branches = {}

    def resolve(rid):
        if rid in branches:
            return branches[rid]
        chain = []
        cur = rid
        seen = set()
        while cur is not None and cur in parent_of and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = parent_of[cur]
        forks = []
        for node in chain:
            parent = parent_of.get(node)
            if parent is not None and children.get(parent, 0) > 1:
                forks.append(node)
        branches[rid] = "/".join(forks) if forks else "main"
        return branches[rid]

    def branch_for_event(event):
        rid = event.get("source_event_id")
        if rid is not None:
            return resolve(rid)
        parent = event.get("parent_id")
        if parent is not None and parent in parent_of:
            return resolve(parent)
        return "unknown"

    return {event["event_id"]: branch_for_event(event) for event in events}


def pair_tool_events(events):
    """Pair calls and results by (run, branch, call_id). Never by proximity."""
    branch = _branch_ids(events)
    calls, results = {}, {}
    for event in events:
        if event["kind"] == "tool_call" and event["origin"] == "recorded":
            key = (event["call_id"], branch.get(event["event_id"], "unknown"))
            calls.setdefault(key, []).append(event)
        elif event["kind"] == "tool_result":
            key = (event["call_id"], branch.get(event["event_id"], "unknown"))
            # one toolResult message may carry several blocks (text + image);
            # results are counted per message, keyed by source line
            results.setdefault(key, {}).setdefault(event["source_ref"]["line"], []).append(event)

    call_keys = [k for k in calls if k[0] is not None]
    result_keys = [k for k in results if k[0] is not None]
    details = []
    orphans = []
    counts = Counter()
    used_results = set()

    for key in sorted(call_keys, key=lambda k: (k[1] or "", k[0])):
        cid, br = key
        call_events = sorted(calls[key], key=lambda e: e["sequence"])
        res_messages = results.get(key, {})
        res_events = [e for line in sorted(res_messages) for e in res_messages[line]]
        used_results.update((e["event_id"], br) for e in res_events)
        if len(call_events) > 1:
            # Same id twice inside one branch: every call stays ambiguous and
            # no result is attributed to any of them.
            for call_event in call_events:
                counts["ambiguous_duplicate_call_id"] += 1
                details.append({
                    "call_id": cid, "branch": br, "status": "ambiguous_duplicate_call_id",
                    "call_event_id": call_event["event_id"],
                    "call_line": call_event["source_ref"]["line"],
                    "tool_name": call_event.get("tool_name"),
                    "result_event_ids": [e["event_id"] for e in res_events],
                    "result_lines": [e["source_ref"]["line"] for e in res_events],
                    "result_is_error": None,
                    "success": None,
                    "out_of_order": False,
                })
            continue
        if len(res_messages) == 0:
            status = "missing_result"
        elif len(res_messages) > 1:
            status = "multiple_results"
        else:
            status = "paired"
        counts[status] += 1
        first_call = call_events[0]
        res = res_events[0] if res_events else None
        out_of_order = bool(res and res["sequence"] < first_call["sequence"])
        if out_of_order:
            status += "+out_of_order"
            counts["out_of_order"] += 1
        error = None
        if res is not None:
            meta = res.get("message_meta") or {}
            error = meta.get("isError")
        details.append({
            "call_id": cid, "branch": br, "status": status,
            "call_event_id": first_call["event_id"],
            "call_line": first_call["source_ref"]["line"],
            "tool_name": first_call.get("tool_name"),
            "result_event_ids": [e["event_id"] for e in res_events],
            "result_lines": sorted(res_messages),
            "result_is_error": error,
            "success": None,
            "out_of_order": out_of_order,
        })

    for key in sorted(result_keys, key=lambda k: (k[1] or "", k[0])):
        cid, br = key
        if key in used_results or any(d["call_id"] == cid and d["branch"] == br for d in details):
            continue
        if cid not in {k[0] for k in call_keys}:
            counts["orphan_results"] += 1
            first_line = min(results[key])
            res = results[key][first_line][0]
            meta = res.get("message_meta") or {}
            orphans.append({
                "call_id": cid, "branch": br, "event_id": res["event_id"],
                "line": res["source_ref"]["line"], "tool_name": res.get("tool_name"),
                "result_is_error": meta.get("isError"), "success": None,
            })
    # results inside a call key we already paired are consumed above; results
    # sharing a key with an ambiguous call are counted via that call's status.

    no_id_calls = sum(1 for e in events if e["kind"] == "tool_call" and e["call_id"] is None)
    no_id_results = sum(1 for e in events if e["kind"] == "tool_result" and e["call_id"] is None)
    ambiguous = counts["ambiguous_duplicate_call_id"] + counts["multiple_results"] + counts["out_of_order"]
    return {
        "tool_calls": sum(1 for e in events if e["kind"] == "tool_call" and e["origin"] == "recorded"),
        "tool_results": len({e["source_ref"]["line"] for e in events if e["kind"] == "tool_result"}),
        "paired": counts["paired"],
        "missing_result": counts["missing_result"],
        "multiple_results": counts["multiple_results"],
        "ambiguous_duplicate_call_id": counts["ambiguous_duplicate_call_id"],
        "out_of_order": counts["out_of_order"],
        "ambiguous": ambiguous,
        "orphan_results": counts["orphan_results"],
        "calls_without_id": no_id_calls,
        "results_without_id": no_id_results,
        "details": details,
        "orphans": orphans,
    }


def _assistant_message_lines(events):
    lines = {}
    for event in events:
        if event["kind"] in ("assistant", "reasoning", "tool_call") and event["origin"] == "recorded":
            lines.setdefault(event["source_ref"]["line"], event.get("message_meta") or {})
    return lines


def _identity_order(structure, events):
    branch_ids = set(_branch_ids(events).values()) - {"main", "unknown"}
    return {
        "records": structure.get("records", 0),
        "records_without_id": structure.get("records_without_id", 0),
        "duplicate_ids": structure.get("duplicate_ids", []),
        "branch_parents": structure.get("branch_parents", []),
        "missing_parents": structure.get("missing_parents", []),
        "roots": structure.get("roots", []),
        "branches_detected": len(branch_ids) if branch_ids else 1,
        "decode_status": structure.get("decode_status"),
        "unknown_blocks": structure.get("unknown_blocks", 0),
        "malformed_lines": structure.get("malformed_lines", []),
        "identity_check": structure.get("identity_check"),
    }


def _capabilities(events, structure, dims):
    caps = {}
    user_events = [e for e in events if e["kind"] == "user" and e["origin"] == "recorded"]
    agent_events = [e for e in events
                    if e["kind"] in ("assistant", "reasoning", "tool_call") and e["origin"] == "recorded"]
    broken = len(structure.get("malformed_lines", [])) + structure.get("unknown_blocks", 0)
    if user_events and agent_events and structure.get("decode_status") == "decoded":
        caps["text_open_discovery"] = _cap(
            "partial" if broken else "supported",
            ["synthetic or unmapped structures present; text is preserved but flagged"]
            if broken else [],
            [user_events[0]["source_ref"], agent_events[-1]["source_ref"]],
        )
    else:
        caps["text_open_discovery"] = _cap("unavailable", ["no recorded user request or no recorded agent events"])

    media = structure.get("media", [])
    inlined = sum(1 for m in media if m["status"] == "payload_inlined")
    placeholders = sum(1 for m in media if m["status"] == "payload_unavailable")
    refs = sum(1 for m in media if m["status"] == "path_reference")
    if inlined and placeholders == 0:
        caps["image_discovery"] = _cap("supported", ["only inline payloads verified; original archives not fetched"])
    elif inlined or placeholders or refs:
        caps["image_discovery"] = _cap(
            "unavailable",
            ["trace holds placeholders or path references only; payloads live in undownloaded output archives",
             "semantic judgments that need image content are not possible from this trace"],
            [m for m in media if m["status"] != "payload_inlined"][:3],
        )
    else:
        caps["image_discovery"] = _cap("unknown", ["no media references observed in this run"])

    caps["prefix_visibility"] = _cap(
        "partial",
        ["only record-order (sequence) cutting can be proven; agent and detector arrival times are not observable"],
        [{"sequence_range": [0, len(events) - 1]}],
    )

    state_evidence = dims["state"]
    if state_evidence["version_identifiers"] > 0:
        caps["state_criteria"] = _cap("partial", ["state version fields observed; still not proof of no-op writes"])
    elif state_evidence["results_with_exit_code"] or state_evidence["edit_diffs"] or state_evidence["write_confirmations"]:
        caps["state_criteria"] = _cap(
            "partial",
            ["exit codes / diffs / write confirmations observed, but no version identifiers: "
             "a matching return value does not prove state did not change; invalid writes cannot be certified"],
        )
    else:
        caps["state_criteria"] = _cap("unavailable", ["no state, version or side-effect evidence fields"])

    cost = dims["cost"]
    if cost["usage_observed"] == 0:
        caps["cost_statistics"] = _cap("unavailable", ["no usage fields recorded"])
    else:
        lims = []
        if cost["usage_missing"]:
            lims.append(f"{cost['usage_missing']} assistant messages lack usage; missing is not zero")
        if cost["zero_usage_records"]:
            lims.append(f"{cost['zero_usage_records']} messages report all-zero usage; recorded zeros, not verified truth")
        lims.append("per-message semantics observed (non-cumulative), units and cost currency unknown; no sums, no money")
        caps["cost_statistics"] = _cap("partial", lims)

    caps["final_quality_verification"] = _cap(
        "unavailable",
        ["dataset scores and task artifacts stay in undownloaded output archives; "
         "trace_status is the exporter's terminal state, not task success"],
    )
    return caps


def audit_run(events, structure, run_info):
    calls = pair_tool_events(events)
    assistant_lines = _assistant_message_lines(events)

    usages = []
    zero_ids = []
    for line, meta in sorted(assistant_lines.items()):
        usage = meta.get("usage")
        if usage is None:
            continue
        usages.append(usage)
        if all(usage.get(k) in (0, None) for k in ("input", "output", "totalTokens")) and usage.get("input") == 0:
            zero_ids.append(line)
    fields = sorted({k for u in usages for k in u}) if usages else []

    rec_clocks = [e["time_raw"]["record"] for e in events if e["time_raw"]["record"] is not None]
    msg_clocks = [e["time_raw"]["message"] for e in events if isinstance(e["time_raw"].get("message"), int)]
    rec_mono = all(str(a) <= str(b) for a, b in zip(rec_clocks, rec_clocks[1:])) if rec_clocks else None
    msg_mono = all(a <= b for a, b in zip(msg_clocks, msg_clocks[1:])) if msg_clocks else None

    durations = 0
    exit_codes = statuses = diffs = writes = truncations = 0
    user_events = [e for e in events if e["kind"] == "user" and e["origin"] == "recorded"]
    refusals = 0
    preamble = False
    for event in events:
        meta = event.get("message_meta") or {}
        if event["kind"] == "tool_result":
            details = meta.get("details") or {}
            if isinstance(details, dict):
                if "exitCode" in details:
                    exit_codes += 1
                if "status" in details:
                    statuses += 1
                if "diff" in details:
                    diffs += 1
                if details.get("truncated"):
                    truncations += 1
            if meta.get("isError"):
                refusals += 1
            if (event.get("tool_name") or "").startswith("write") and not meta.get("isError"):
                writes += 1
        if event["kind"] == "user":
            body = event["payload"].get("text") if isinstance(event["payload"], dict) else ""
            if isinstance(body, str) and body.startswith("[") and "] You are an expert in a restricted" in body[:200]:
                preamble = True

    recorded_assistant = [e for e in events if e["kind"] == "assistant" and e["origin"] == "recorded"]
    if calls["tool_calls"] + calls["tool_results"] == 0:
        completeness = "no_tool_calls"
    elif calls["missing_result"] == 0 and calls["orphan_results"] == 0 and calls["ambiguous"] == 0:
        completeness = "all_calls_resolved"
    else:
        completeness = "incomplete_tool_results"

    dims = {
        "identity_order": _identity_order(structure, events),
        "calls": calls,
        "requirements": {
            "user_events": len(user_events),
            "user_messages": len({e["source_ref"]["line"] for e in user_events}),
            "later_user_messages": max(0, len({e["source_ref"]["line"] for e in user_events}) - 1),
            "harness_preamble_detected": preamble,
            "tool_errors_or_refusals": refusals,
            "system_role_messages": sum(1 for e in events if (e.get("message_meta") or {}).get("role") == "system"),
        },
        "state": {
            "results_with_exit_code": exit_codes,
            "results_with_status": statuses,
            "edit_diffs": diffs,
            "write_confirmations": writes,
            "version_identifiers": 0,
        },
        "context": {
            "compression_records": 0,
            "truncation_flags": truncations,
            "note": "absence of compression records is not proof that no compaction happened",
        },
        "multimodal": {
            "inline_payloads": sum(1 for m in structure.get("media", []) if m["status"] == "payload_inlined"),
            "placeholders": sum(1 for m in structure.get("media", []) if m["status"] == "payload_unavailable"),
            "path_references": sum(1 for m in structure.get("media", []) if m["status"] == "path_reference"),
        },
        "time": {
            "events": len(events),
            "record_clock_observed": len(rec_clocks),
            "message_clock_observed": len(msg_clocks),
            "record_clock_monotonic": rec_mono,
            "message_clock_monotonic": msg_mono,
            "tool_durations_observed": durations,
            "message_clock_span_ms_unverified": (max(msg_clocks) - min(msg_clocks)) if msg_clocks else None,
            "elapsed_estimate_ms": None,
        },
        "cost": {
            "assistant_messages": len(assistant_lines),
            "usage_observed": len(usages),
            "usage_missing": len(assistant_lines) - len(usages),
            "zero_usage_records": len(zero_ids),
            "fields_observed": fields,
            "cost_unit": "unknown",
            "totals": None,
        },
        "terminal": {
            "source_status": (structure.get("evaluation_only") or {}).get("trace_status"),
            "source_status_reason": (structure.get("evaluation_only") or {}).get("trace_status_reason"),
            "task_success": None,
            "measured_completeness": completeness,
            "final_recorded_assistant_event": recorded_assistant[-1]["event_id"] if recorded_assistant else None,
            "export_markers": len(structure.get("synthetic_events", [])),
            "scores_available": False,
        },
    }
    dims["time"]["tool_durations_observed"] = _tool_durations(events)
    dims["capabilities"] = _capabilities(events, structure, dims)
    row = {
        "run_id": run_info.get("run_id"),
        "selection_id": run_info.get("selection_id"),
        "task_id": run_info.get("task_id"),
        "model": run_info.get("model"),
        "category": run_info.get("category"),
        "source_path": run_info.get("source_path"),
        "schema_probe": run_info.get("schema_probe", False),
        "audit_status": "audited",
    }
    row.update(dims)
    return row


def _tool_durations(events):
    count = 0
    for event in events:
        if event["kind"] != "tool_result":
            continue
        details = (event.get("message_meta") or {}).get("details")
        if isinstance(details, dict) and "durationMs" in details:
            count += 1
        if isinstance(details, dict) and "tookMs" in details:
            count += 1
    return count


def _summarize_capability(rows, name):
    levels = {"supported": [], "partial": [], "unavailable": [], "unknown": []}
    for row in rows:
        cap = row["capabilities"][name]
        levels.setdefault(cap["level"], []).append(row["run_id"])
    return {
        level: {"count": len(runs), "runs": runs}
        for level, runs in levels.items()
        if runs or level in ("supported", "partial", "unavailable")
    }


def summarize(rows, sample_runs):
    audited = [r for r in rows if r.get("audit_status") == "audited"]
    not_audited = [r["run_id"] for r in sample_runs if r["run_id"] not in {a["run_id"] for a in audited}]

    def total(field):
        return sum(r["calls"].get(field, 0) for r in audited)

    calls = {
        "tool_calls": total("tool_calls"),
        "tool_results": total("tool_results"),
        "paired": total("paired"),
        "missing_result": total("missing_result"),
        "orphan_results": total("orphan_results"),
        "ambiguous": total("ambiguous"),
        "calls_without_id": total("calls_without_id"),
        "results_without_id": total("results_without_id"),
        "denominator": "runs_audited",
    }
    statuses = Counter(row["terminal"]["source_status"] for row in audited)
    tool_families = _tool_families(audited)
    identity_mismatch = [r["run_id"] for r in audited
                         if (r["identity_order"].get("identity_check") or {}).get("ok") is False]
    summary = {
        "runs": {
            "in_sample": len(sample_runs),
            "audited": len(audited),
            "not_audited": not_audited,
            "identity_mismatch": identity_mismatch,
            "denominators": "every count below is over runs_audited unless stated",
        },
        "calls": calls,
        "terminal_source_status": dict(statuses),
        "tool_families": dict(tool_families),
        "capabilities": {name: _summarize_capability(audited, name) for name in CAPABILITIES},
    }
    return summary


def _tool_families(rows):
    families = Counter()
    for row in rows:
        for event_line in row["calls"]["details"]:
            name = event_line.get("tool_name")
            if name:
                families[name] += 1
        for orphan in row["calls"]["orphans"]:
            if orphan.get("tool_name"):
                families[orphan["tool_name"]] += 1
    return families


# --- CLI -----------------------------------------------------------------------


def _load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit_data_dir(data_dir):
    data_dir = Path(data_dir)
    sample = json.loads((data_dir / "sample.json").read_text(encoding="utf-8"))
    rows = []
    for run in sample.get("runs", []):
        run_id = run.get("run_id")
        view = data_dir / "views" / f"{run_id}.jsonl"
        meta_path = data_dir / "views" / f"{run_id}.meta.json"
        if not run_id or not view.exists() or not meta_path.exists():
            rows.append({
                "run_id": run_id, "selection_id": run.get("selection_id"),
                "task_id": run.get("task_id"), "model": run.get("model"),
                "category": run.get("category"), "source_path": run.get("source_path"),
                "schema_probe": run.get("schema_probe", False),
                "audit_status": "not_decoded",
            })
            continue
        events = _load_jsonl(view)
        structure = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append(audit_run(events, structure, run))
    summary = summarize([r for r in rows if r["audit_status"] == "audited"], sample.get("runs", []))
    audit_dir = data_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    with open(audit_dir / "runs.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (audit_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rows, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    args = parser.parse_args(argv)
    rows, summary = audit_data_dir(args.data)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not summary["runs"]["not_audited"] else 4


if __name__ == "__main__":
    sys.exit(main())
