#!/usr/bin/env python3
"""Export WildClaw evidence packets and verify the whole bundle.

Packets hold the judge-visible semantic projection of recorded events: export
synthetic markers, dataset terminal status headers, scores and any outcome
label are kept out and written to evaluation-only/ instead. Prefix packets cut
on record order only and say so. verify_bundle re-derives every artifact from
the frozen raw files and refuses silent drift.

CLI:
    packet.py --data D                 # export packets, evaluation-only, handoff
    packet.py --data D --verify        # recompute and cross-check everything
    packet.py --data D --prefix RUN_ID:SEQ
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import decode
from sample import build_sample, canonical_run_id

FORBIDDEN_PACKET_KEYS = frozenset({
    "trace_status", "trace_status_reason", "score", "scores", "success", "task_success",
    "passed", "reward", "redundancy", "redundancy_type", "redundancy_types", "label", "labels",
    "verdict", "source_status", "source_status_reason", "measured_completeness",
})
PAGE_SIZE = 200
PREFIX_CLAIM = ("Cut at a record-order (sequence) boundary. This proves only that the "
                "sequence was truncated here; it says nothing about when the agent or a "
                "detector actually observed these events.")
HANDOFF_LIMITS = [
    "trace_status and export markers are evaluation-only; never judge evidence",
    "no task success, scores or artifacts: output archives were not fetched",
    "two recorded clocks (record ISO, message epoch ms) are unverified; no real-time latency claims",
    "usage is per-message with unknown units; missing usage is not zero; nothing is summed or priced",
    "prefix packets prove sequence cuts only, not arrival times",
    "holdout tasks are never downloaded, decoded or exported",
]


class PacketError(Exception):
    """Packet contract violation."""


class HoldoutViolation(PacketError):
    """Holdout material reached a place it must never be."""


# --- helpers --------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(obj) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _deep_keys(obj, acc=None) -> set:
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for key, value in obj.items():
            acc.add(key)
            _deep_keys(value, acc)
    elif isinstance(obj, list):
        for value in obj:
            _deep_keys(value, acc)
    return acc


def _git_head():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=15, check=True)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _task_of_session_path(path: str):
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "sessions" and parts[-1].endswith(".jsonl"):
        return parts[-1][: -len(".jsonl")]
    return None


# --- judge projection -----------------------------------------------------------------


def _strip_map(structure: dict) -> dict:
    strip = {}
    for item in structure.get("evaluation_only_pointers", []):
        strip[item["event_id"]] = [p.lstrip("/") for p in item.get("pointers", [])]
    return strip


def project_event(event: dict, strip_map: dict) -> dict:
    payload = event["payload"]
    keys = strip_map.get(event["event_id"])
    if keys and isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k not in keys}
    return {
        "event_id": event["event_id"],
        "sequence": event["sequence"],
        "kind": event["kind"],
        "call_id": event.get("call_id"),
        "parent_id": event.get("parent_id"),
        "tool_name": event.get("tool_name"),
        "payload": payload,
        "message_meta": event.get("message_meta"),
        "time_raw": event.get("time_raw"),
        "time_semantics": event.get("time_semantics"),
        "missing": event.get("missing", []),
        "origin": event.get("origin"),
        "source_line": event["source_ref"]["line"],
        "json_pointer": event["source_ref"]["json_pointer"],
    }


def judge_events(events: list[dict], structure: dict) -> list[dict]:
    strip = _strip_map(structure)
    return [project_event(e, strip) for e in events if decode.is_agent_event(e)]


def _pages(events: list[dict]) -> list[dict]:
    pages = []
    for start in range(0, len(events), PAGE_SIZE):
        chunk = events[start:start + PAGE_SIZE]
        pages.append({"page": len(pages) + 1, "sequence_from": chunk[0]["sequence"],
                      "sequence_to": chunk[-1]["sequence"], "events": len(chunk)})
    return pages


def _final_answer(events: list[dict]):
    answers = [e for e in events if e["kind"] == "assistant"]
    return answers[-1]["event_id"] if answers else None


# --- export -------------------------------------------------------------------------------


def _check_holdout(data_dir: Path, sample: dict, split: dict) -> None:
    holdout = set(split.get("holdout", []))
    raw_sessions = data_dir / "raw" / "sessions"
    if raw_sessions.exists():
        for path in raw_sessions.rglob("*.jsonl"):
            task = path.stem
            if task in holdout:
                raise HoldoutViolation(f"raw material for holdout task {task!r} present at {path}")
    for run in sample.get("runs", []):
        if run.get("task_id") in holdout:
            raise HoldoutViolation(f"sample run {run.get('selection_id')!r} belongs to holdout")
        task = _task_of_session_path(run.get("source_path") or "")
        if task in holdout:
            raise HoldoutViolation(f"run {run.get('run_id')} points at holdout file {run.get('source_path')}")


def _export_run(data_dir: Path, source: dict, run: dict, audit_rows: dict):
    run_id = run["run_id"]
    views = data_dir / "views"
    view_path = views / f"{run_id}.jsonl"
    meta_path = views / f"{run_id}.meta.json"
    if not view_path.exists() or not meta_path.exists():
        return None
    events = _load_jsonl(view_path)
    structure = _read_json(meta_path)
    judge = judge_events(events, structure)
    inventory = {r["path"]: r for r in _load_jsonl(data_dir / "inventory.jsonl")}
    file_sha = inventory.get(run["source_path"], {}).get("sha256")

    media = [
        {"sha256": m["sha256"], "path": m["stored_path"], "mime": m.get("mime"),
         "length": m.get("length"), "event_id": m["event_id"]}
        for m in structure.get("media", []) if m.get("stored_path")
    ]
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "selection_id": run.get("selection_id"),
        "task_id": run.get("task_id"),
        "model": run.get("model"),
        "category": run.get("category"),
        "source_path": run.get("source_path"),
        "mapping_version": structure.get("mapping_version"),
        "events": len(judge),
        "request_event_ids": [e["event_id"] for e in judge if e["kind"] == "user"],
        "final_answer_event_id": _final_answer(judge),
        "media": media,
        "pages": _pages(judge),
        "content_hash": content_sha256(judge),
        "provenance": "provenance.json",
        "notes": [
            "events are the recorded semantic projection; export markers and terminal headers removed",
            "source_line/json_pointer locate each event in the raw file named in provenance.json",
            "media paths are relative to <data>/views and hold the verbatim base64 text",
        ],
    }
    provenance = {
        "run_id": run_id,
        "repo_id": source["repo_id"],
        "revision": source["revision"],
        "source_path": run.get("source_path"),
        "file_sha256": file_sha,
        "view_sha256": _sha256_file(view_path),
        "meta_sha256": _sha256_file(meta_path),
        "events_total": len(events),
        "events_exported": len(judge),
        "synthetic_events_removed": structure.get("synthetic_events", []),
        "evaluation_only_stripped": structure.get("evaluation_only_pointers", []),
    }
    packet_dir = data_dir / "packets" / run_id
    _write_jsonl(packet_dir / "events.jsonl", judge)
    _write_json(packet_dir / "manifest.json", manifest)
    _write_json(packet_dir / "provenance.json", provenance)

    audit_row = audit_rows.get(run_id) or {}
    eval_only = {
        "run_id": run_id,
        "task_id": run.get("task_id"),
        "model": run.get("model"),
        "header_evaluation_only": structure.get("evaluation_only", {}),
        "synthetic_events": [e for e in events if not decode.is_agent_event(e)],
        "decode_status": structure.get("decode_status"),
        "identity_check": structure.get("identity_check"),
        "audit_terminal": audit_row.get("terminal"),
    }
    _write_json(data_dir / "evaluation-only" / f"{run_id}.json", eval_only)
    capabilities = {name: cap["level"] for name, cap in (audit_row.get("capabilities") or {}).items()}
    return {
        "run_id": run_id,
        "selection_id": run.get("selection_id"),
        "task_id": run.get("task_id"),
        "model": run.get("model"),
        "category": run.get("category"),
        "source_path": run.get("source_path"),
        "schema_probe": run.get("schema_probe", False),
        "status": "exported",
        "raw_sha256": file_sha,
        "view_sha256": provenance["view_sha256"],
        "meta_sha256": provenance["meta_sha256"],
        "packet_content_hash": manifest["content_hash"],
        "evaluation_only_sha256": _sha256_file(data_dir / "evaluation-only" / f"{run_id}.json"),
        "events_exported": len(judge),
        "capabilities": capabilities,
    }


def export_prefix(data_dir, run_id: str, upto_sequence: int) -> dict:
    data_dir = Path(data_dir)
    view_path = data_dir / "views" / f"{run_id}.jsonl"
    structure = _read_json(data_dir / "views" / f"{run_id}.meta.json")
    split = _read_json(data_dir / "split.json")
    header = structure.get("header") or {}
    if header.get("task_id") in set(split.get("holdout", [])):
        raise HoldoutViolation(f"run {run_id} belongs to a holdout task")
    judge = judge_events(_load_jsonl(view_path), structure)
    prefix = [e for e in judge if e["sequence"] <= upto_sequence]
    full_hash = content_sha256(judge)
    final_id = _final_answer(judge)
    visible = final_id is not None and any(e["event_id"] == final_id for e in prefix)
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "boundary": "sequence",
        "upto_sequence": upto_sequence,
        "events": len(prefix),
        "final_answer_event_id": final_id if visible else None,
        "final_answer_visible": visible,
        "content_hash": content_sha256(prefix),
        "parent_packet_content_hash": full_hash,
        "claim": PREFIX_CLAIM,
    }
    prefix_dir = data_dir / "packets" / run_id / f"prefix-{upto_sequence:06d}"
    _write_jsonl(prefix_dir / "events.jsonl", prefix)
    _write_json(prefix_dir / "manifest.json", manifest)
    return manifest


def _key_files(data_dir: Path) -> dict:
    names = ["source.json", "inventory.jsonl", "catalog.jsonl", "split.json", "sample.json",
             "mapping.json", "decode_manifest.json", "audit/runs.jsonl", "audit/summary.json",
             "review.jsonl"]
    return {name: _sha256_file(data_dir / name) for name in names if (data_dir / name).exists()}


def export_packets(data_dir) -> dict:
    data_dir = Path(data_dir)
    source = _read_json(data_dir / "source.json")
    sample = _read_json(data_dir / "sample.json")
    split = _read_json(data_dir / "split.json")
    _check_holdout(data_dir, sample, split)

    audit_rows = {}
    audit_path = data_dir / "audit" / "runs.jsonl"
    if audit_path.exists():
        audit_rows = {r["run_id"]: r for r in _load_jsonl(audit_path) if r.get("run_id")}

    runs = []
    for run in sample.get("runs", []):
        exported = _export_run(data_dir, source, run, audit_rows)
        if exported is None:
            runs.append({"run_id": run.get("run_id"), "selection_id": run.get("selection_id"),
                         "task_id": run.get("task_id"), "model": run.get("model"),
                         "category": run.get("category"), "source_path": run.get("source_path"),
                         "schema_probe": run.get("schema_probe", False),
                         "status": "not_exported", "reason": "no decoded view"})
        else:
            runs.append(exported)

    media_dir = data_dir / "views" / "media"
    media = {}
    if media_dir.exists():
        for path in sorted(media_dir.glob("*.b64")):
            media[path.stem] = f"media/{path.name}"

    exported = [r for r in runs if r["status"] == "exported"]
    content = {
        "schema_version": 1,
        "source": {"repo_id": source["repo_id"], "revision": source["revision"]},
        "seed": sample.get("seed"),
        "mapping_version": decode.MAPPING_VERSION,
        "code_baseline": _git_head(),
        "files": _key_files(data_dir),
        "runs": runs,
        "media": media,
        "allowlist": sorted(r["run_id"] for r in exported),
        "limits": HANDOFF_LIMITS,
        "status": "exported_all" if len(exported) == len(runs) else "exported_partial",
    }
    handoff = {
        "content": content,
        "content_sha256": content_sha256(content),
        "volatile": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "python": platform.python_version()},
    }
    _write_json(data_dir / "handoff.json", handoff)
    return handoff


# --- verification -----------------------------------------------------------------------


class _Check:
    def __init__(self):
        self.checked = 0
        self.passed = 0
        self.failures = []

    def ok(self):
        self.checked += 1
        self.passed += 1

    def fail(self, message):
        self.checked += 1
        self.failures.append(message)

    def as_dict(self):
        return {"checked": self.checked, "passed": self.passed, "failures": self.failures}


def verify_bundle(data_dir) -> dict:
    data_dir = Path(data_dir)
    checks = {name: _Check() for name in (
        "raw_hashes", "holdout_isolation", "split_frozen", "sample_run_ids", "mapping_identity",
        "views_rebuild", "record_dispositions", "packets", "media_refs", "handoff",
    )}
    source = _read_json(data_dir / "source.json")
    sample = _read_json(data_dir / "sample.json")
    split = _read_json(data_dir / "split.json")
    inventory = {r["path"]: r for r in _load_jsonl(data_dir / "inventory.jsonl")}
    holdout = set(split.get("holdout", []))
    identity = {"repo_id": source["repo_id"], "revision": source["revision"]}

    # 1. raw file identity
    for path, row in sorted(inventory.items()):
        if row.get("status") not in ("downloaded", "redownloaded", "reused"):
            continue
        raw = data_dir / "raw" / path
        if not raw.exists():
            checks["raw_hashes"].fail(f"missing raw {path}")
        elif _sha256_file(raw) != row.get("sha256"):
            checks["raw_hashes"].fail(f"sha mismatch {path}")
        else:
            checks["raw_hashes"].ok()

    # 2. holdout isolation
    raw_sessions = data_dir / "raw" / "sessions"
    if raw_sessions.exists():
        for path in sorted(raw_sessions.rglob("*.jsonl")):
            if path.stem in holdout:
                checks["holdout_isolation"].fail(f"holdout raw present: {path.name}")
            else:
                checks["holdout_isolation"].ok()
    for run in sample.get("runs", []):
        if run.get("task_id") in holdout:
            checks["holdout_isolation"].fail(f"holdout run in sample: {run.get('selection_id')}")
        else:
            checks["holdout_isolation"].ok()
    packets_dir = data_dir / "packets"
    if packets_dir.exists():
        for manifest_path in sorted(packets_dir.glob("*/manifest.json")):
            manifest = _read_json(manifest_path)
            if manifest.get("task_id") in holdout:
                checks["holdout_isolation"].fail(f"holdout packet: {manifest_path.parent.name}")
            else:
                checks["holdout_isolation"].ok()

    # 3. frozen split reproduces from the catalog
    catalog_rows = _load_jsonl(data_dir / "catalog.jsonl")
    rebuilt_split, _, _ = build_sample(catalog_rows, split["seed"], identity=identity)
    if (rebuilt_split["development"], rebuilt_split["holdout"]) == (split["development"], split["holdout"]):
        checks["split_frozen"].ok()
    else:
        checks["split_frozen"].fail("split.json does not match a rebuild from catalog.jsonl")

    # 4. run ids are canonical
    for run in sample.get("runs", []):
        if not run.get("source_path"):
            continue
        expected = canonical_run_id(source["repo_id"], source["revision"], run["source_path"])
        if run.get("run_id") == expected:
            checks["sample_run_ids"].ok()
        else:
            checks["sample_run_ids"].fail(f"run_id drift for {run['source_path']}")

    # 5. mapping identity
    mapping_info = source.get("mapping") or {}
    mapping_path = data_dir / "mapping.json"
    if mapping_info.get("mapping_sha256") and mapping_path.exists():
        if _sha256_file(mapping_path) == mapping_info["mapping_sha256"]:
            checks["mapping_identity"].ok()
        else:
            checks["mapping_identity"].fail("mapping.json differs from the sha recorded in source.json")

    # 6./7. views rebuild + dispositions
    views = data_dir / "views"
    judge_by_run = {}
    with tempfile.TemporaryDirectory() as tmp:
        for run in sample.get("runs", []):
            run_id = run.get("run_id")
            view_path = views / f"{run_id}.jsonl"
            meta_path = views / f"{run_id}.meta.json"
            if not run_id or not view_path.exists() or not meta_path.exists():
                continue
            stored_events = _load_jsonl(view_path)
            stored_meta = _read_json(meta_path)
            raw = data_dir / "raw" / run["source_path"]
            row = inventory.get(run["source_path"], {})
            if not raw.exists():
                checks["views_rebuild"].fail(f"raw missing for {run_id}")
                continue
            rebuilt = decode.decode_session(raw, row.get("sha256"), stored_meta.get("mapping_version"),
                                            identity=identity, source_path=run["source_path"],
                                            media_root=Path(tmp) / "media")
            meta_cmp = {k: v for k, v in stored_meta.items() if k != "identity_check"}
            if rebuilt["events"] == stored_events and rebuilt["structure"] == meta_cmp:
                checks["views_rebuild"].ok()
            else:
                checks["views_rebuild"].fail(f"view differs from re-decode: {run_id}")
            covered = {e["source_ref"]["line"] for e in stored_events}
            covered |= set(stored_meta.get("blank_lines", [])) | set(stored_meta.get("malformed_lines", []))
            if covered == set(range(1, stored_meta.get("lines_total", 0) + 1)):
                checks["record_dispositions"].ok()
            else:
                checks["record_dispositions"].fail(f"lines without disposition: {run_id}")
            judge_by_run[run_id] = judge_events(stored_events, stored_meta)

    # 8./9. packets and media
    if packets_dir.exists():
        for packet_dir in sorted(p for p in packets_dir.iterdir() if p.is_dir()):
            run_id = packet_dir.name
            manifest_path = packet_dir / "manifest.json"
            if not manifest_path.exists():
                checks["packets"].fail(f"packet without manifest: {run_id}")
                continue
            manifest = _read_json(manifest_path)
            events = _load_jsonl(packet_dir / "events.jsonl")
            problems = []
            expected = judge_by_run.get(run_id)
            if expected is None:
                problems.append("no view to compare")
            elif events != expected:
                problems.append("events differ from judge projection of view")
            if manifest.get("content_hash") != content_sha256(events):
                problems.append("content_hash mismatch")
            leaked = (_deep_keys(manifest) | _deep_keys(events)) & FORBIDDEN_PACKET_KEYS
            if leaked:
                problems.append(f"forbidden keys present: {sorted(leaked)}")
            if "file_sha256" in _deep_keys(events):
                problems.append("file hash leaked into judge events")
            provenance_path = packet_dir / "provenance.json"
            if provenance_path.exists():
                provenance = _read_json(provenance_path)
                if provenance.get("file_sha256") != inventory.get(manifest.get("source_path"), {}).get("sha256"):
                    problems.append("provenance file_sha256 does not match inventory")
            else:
                problems.append("missing provenance.json")
            if problems:
                checks["packets"].fail(f"{run_id}: " + "; ".join(problems))
            else:
                checks["packets"].ok()
            for prefix_dir in sorted(packet_dir.glob("prefix-*")):
                pm = _read_json(prefix_dir / "manifest.json")
                pev = _load_jsonl(prefix_dir / "events.jsonl")
                exp_prefix = [e for e in (expected or []) if e["sequence"] <= pm.get("upto_sequence", -1)]
                if pev == exp_prefix and pm.get("content_hash") == content_sha256(pev) and pm.get("boundary") == "sequence":
                    checks["packets"].ok()
                else:
                    checks["packets"].fail(f"{run_id}/{prefix_dir.name}: prefix differs or hash mismatch")
            for event in events:
                for ref in _iter_media_refs(event.get("payload")):
                    try:
                        decode.rebuild_payload({decode.MEDIA_REF_KEY: ref}, views / "media")
                        checks["media_refs"].ok()
                    except decode.MediaIntegrityError as exc:
                        checks["media_refs"].fail(f"{run_id}: {exc}")

    # 10. handoff integrity
    handoff_path = data_dir / "handoff.json"
    if handoff_path.exists():
        handoff = _read_json(handoff_path)
        content = handoff.get("content", {})
        problems = []
        if handoff.get("content_sha256") != content_sha256(content):
            problems.append("content_sha256 does not match content")
        for name, sha in (content.get("files") or {}).items():
            path = data_dir / name
            if not path.exists() or _sha256_file(path) != sha:
                problems.append(f"file changed since handoff: {name}")
        for run in content.get("runs", []):
            if run.get("status") != "exported":
                continue
            view_path = views / f"{run['run_id']}.jsonl"
            if not view_path.exists() or _sha256_file(view_path) != run.get("view_sha256"):
                problems.append(f"view changed since handoff: {run['run_id']}")
            manifest_path = packets_dir / run["run_id"] / "manifest.json"
            if not manifest_path.exists() or _read_json(manifest_path).get("content_hash") != run.get("packet_content_hash"):
                problems.append(f"packet changed since handoff: {run['run_id']}")
        for sha, rel in (content.get("media") or {}).items():
            path = views / rel
            if not path.exists() or hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != sha:
                problems.append(f"media changed or missing: {rel}")
        if problems:
            checks["handoff"].fail("; ".join(problems))
        else:
            checks["handoff"].ok()
    else:
        checks["handoff"].fail("handoff.json missing")

    report = {"checks": {name: check.as_dict() for name, check in checks.items()}}
    report["ok"] = all(not check.failures for check in checks.values())
    return report


def _iter_media_refs(obj):
    if isinstance(obj, dict):
        if set(obj) == {decode.MEDIA_REF_KEY}:
            yield obj[decode.MEDIA_REF_KEY]
            return
        for value in obj.values():
            yield from _iter_media_refs(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_media_refs(value)


# --- CLI ------------------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--prefix", default=None, help="RUN_ID:SEQ to export a sequence prefix")
    args = parser.parse_args(argv)
    if args.verify:
        report = verify_bundle(args.data)
        for name, check in report["checks"].items():
            line = f"{name}: {check['passed']}/{check['checked']} passed"
            if check["failures"]:
                line += f"; {len(check['failures'])} failures"
            print(line)
            for failure in check["failures"][:20]:
                print(f"    - {failure}")
        print("OK" if report["ok"] else "FAILED")
        return 0 if report["ok"] else 5
    if args.prefix:
        run_id, seq = args.prefix.rsplit(":", 1)
        manifest = export_prefix(args.data, run_id, int(seq))
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    handoff = export_packets(args.data)
    runs = handoff["content"]["runs"]
    print(json.dumps({
        "status": handoff["content"]["status"],
        "exported": sum(1 for r in runs if r["status"] == "exported"),
        "not_exported": [r["run_id"] for r in runs if r["status"] != "exported"],
        "media_files": len(handoff["content"]["media"]),
        "content_sha256": handoff["content_sha256"],
    }, ensure_ascii=False, indent=2))
    return 0 if handoff["content"]["status"] == "exported_all" else 3


if __name__ == "__main__":
    sys.exit(main())
