#!/usr/bin/env python3
"""Decode WildClaw Pi-session-v3 JSONL into faithful research events (§4.1).

Every source line and every content block gets exactly one disposition: a
semantic event, a structural/unknown event, or a malformed-line event. Nothing
is dropped, nothing is invented: missing fields become null plus a reason,
export-synthetic markers are labelled but kept, media are located and hashed.

CLI:
    decode.py --data D --group schema_probe|all_selected
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sample import canonical_run_id

MAPPING_VERSION = "wildclaw-pi-v3-20260916r2"
_BLOCK_KINDS_R1 = {
    ("user", "text"): "user",
    ("assistant", "text"): "assistant",
    ("assistant", "thinking"): "reasoning",
    ("assistant", "toolCall"): "tool_call",
    ("toolResult", "text"): "tool_result",
}
_BLOCK_KINDS_R2 = dict(_BLOCK_KINDS_R1)
_BLOCK_KINDS_R2.update({
    ("user", "image"): "user",
    ("toolResult", "image"): "tool_result",
})
KNOWN_MAPPINGS = {
    "wildclaw-pi-v3-20260916": {
        "time_semantics": "record_write_vs_message_event_ms_unverified",
        "header": {"type": "session", "version": 3, "harness": "openclaw"},
        "block_kinds": _BLOCK_KINDS_R1,
    },
    MAPPING_VERSION: {
        "time_semantics": "record_write_vs_message_event_ms_unverified",
        "header": {"type": "session", "version": 3, "harness": "openclaw"},
        "block_kinds": _BLOCK_KINDS_R2,
    },
}
SYSTEM_RECORD_TYPES = {"session", "model_change", "thinking_level_change", "custom"}
ROLE_FALLBACK_KIND = {"user": "user", "assistant": "assistant", "toolResult": "tool_result"}
SYNTHETIC_ID_PREFIX = "wildclawbench-status-"
SYNTHETIC_PROVIDER = "wildclawbench"
SYNTHETIC_MODEL = "trace-status"
EVALUATION_ONLY_HEADER_FIELDS = ("trace_status", "trace_status_reason")
MEDIA_EXT = r"(?:png|jpe?g|gif|webp|bmp|svg|tiff?)"
PATH_REF_RE = re.compile(r"[\w./~\-]*/[\w.\-]+\." + MEDIA_EXT + r"\b", re.IGNORECASE)
DATA_URI_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.DOTALL)
MEDIA_INLINE_LIMIT = 4096  # base64 chars kept inline; longer payloads are stored beside the views
MEDIA_REF_KEY = "$media_ref"


class MediaIntegrityError(Exception):
    """A stored media payload no longer matches its recorded hash."""


def is_agent_event(event: dict) -> bool:
    return event.get("origin") == "recorded"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _externalize_media(payload, media_root: Path, stored: list) -> object:
    """Replace long inline base64 with $media_ref, storing the verbatim text."""
    if isinstance(payload, dict):
        out = {}
        for key, value in payload.items():
            if (key == "data" and isinstance(value, str) and len(value) > MEDIA_INLINE_LIMIT
                    and _looks_base64(value)):
                sha = _sha256_text(value)
                rel = f"media/{sha}.b64"
                target = media_root / f"{sha}.b64"
                media_root.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if target.read_text(encoding="utf-8") != value:
                        raise MediaIntegrityError(f"{target} exists with different content")
                else:
                    target.write_text(value, encoding="utf-8", newline="")
                mime = payload.get("mimeType") or payload.get("media_type") or payload.get("mime_type")
                stored.append({"sha256": sha, "stored_path": rel})
                out[key] = {MEDIA_REF_KEY: {"sha256": sha, "length": len(value), "mime": mime,
                                            "path": rel, "encoding": "base64"}}
            else:
                out[key] = _externalize_media(value, media_root, stored)
        return out
    if isinstance(payload, list):
        return [_externalize_media(item, media_root, stored) for item in payload]
    return payload


def rebuild_payload(payload, media_root):
    """Inverse of _externalize_media; verifies every stored payload hash."""
    media_root = Path(media_root)
    if isinstance(payload, dict):
        if set(payload) == {MEDIA_REF_KEY}:
            ref = payload[MEDIA_REF_KEY]
            target = media_root / Path(ref["path"]).name
            if not target.exists():
                raise MediaIntegrityError(f"missing stored media {ref['path']}")
            text = target.read_text(encoding="utf-8")
            if _sha256_text(text) != ref["sha256"] or len(text) != ref["length"]:
                raise MediaIntegrityError(f"stored media {ref['path']} does not match its hash")
            return text
        return {k: rebuild_payload(v, media_root) for k, v in payload.items()}
    if isinstance(payload, list):
        return [rebuild_payload(item, media_root) for item in payload]
    return payload


def _is_synthetic(record: dict, message: dict | None) -> bool:
    rid = record.get("id")
    if isinstance(rid, str) and rid.startswith(SYNTHETIC_ID_PREFIX):
        return True
    if message is not None:
        if message.get("provider") == SYNTHETIC_PROVIDER or message.get("model") == SYNTHETIC_MODEL:
            return True
    return False


def _looks_base64(value: str) -> bool:
    if len(value) < 16 or len(value) % 4 != 0:
        return False
    try:
        base64.b64decode(value, validate=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def _scan_media(payload, pointer: str, line: int, event_id: str, out: list) -> None:
    """Locate inline payloads, placeholders and path references inside a block."""
    if isinstance(payload, dict):
        if "sha256" in payload and "data" not in payload and any(
            k in payload for k in ("length", "size", "bytes")
        ):
            out.append({"json_pointer": pointer, "line": line, "event_id": event_id,
                        "status": "payload_unavailable", "sha256": payload.get("sha256"),
                        "length": payload.get("length", payload.get("size", payload.get("bytes"))),
                        "reason": "placeholder_without_payload"})
            return
        for key, value in payload.items():
            child = f"{pointer}/{key}"
            if key == "data" and isinstance(value, str) and _looks_base64(value):
                mime = payload.get("media_type") or payload.get("mime_type") or payload.get("mimeType")
                out.append({"json_pointer": child, "line": line, "event_id": event_id,
                            "status": "payload_inlined", "sha256": _sha256_text(value),
                            "length": len(value), "mime": mime, "encoding": "base64"})
                continue
            _scan_media(value, child, line, event_id, out)
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            _scan_media(item, f"{pointer}/{index}", line, event_id, out)
    elif isinstance(payload, str):
        match = DATA_URI_RE.match(payload)
        if match:
            out.append({"json_pointer": pointer, "line": line, "event_id": event_id,
                        "status": "payload_inlined", "sha256": _sha256_text(match.group(2)),
                        "length": len(match.group(2)), "mime": match.group(1), "encoding": "base64"})
            return
        for ref in PATH_REF_RE.findall(payload):
            out.append({"json_pointer": pointer, "line": line, "event_id": event_id,
                        "status": "path_reference", "reference": ref})


def _new_event(run_id, line, block_index, source_sha, pointer, kind, payload, *,
               record=None, message=None, call_id=None, tool_name=None,
               missing=None, origin="recorded", time_semantics="unknown", message_meta=None):
    record = record or {}
    return {
        "run_id": run_id,
        "event_id": f"{run_id}:{line}:{block_index}",
        "source_ref": {"file_sha256": source_sha, "line": line, "json_pointer": pointer},
        "source_event_id": record.get("id"),
        "sequence": None,
        "kind": kind,
        "call_id": call_id,
        "parent_id": record.get("parentId"),
        "tool_name": tool_name,
        "payload": payload,
        "message_meta": message_meta,
        "time_raw": {
            "record": record.get("timestamp"),
            "message": message.get("timestamp") if isinstance(message, dict) else None,
        },
        "time_semantics": time_semantics,
        "missing": list(missing or []),
        "origin": origin,
    }


def decode_session(path, source_sha: str, mapping_version: str, identity=None,
                   source_path=None, media_root=None) -> dict:
    path = Path(path)
    data = path.read_bytes()
    bom = data.startswith(b"\xef\xbb\xbf")
    if bom:
        data = data[3:]
    text = data.decode("utf-8", errors="surrogateescape")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    if identity and source_path:
        run_id = canonical_run_id(identity["repo_id"], identity["revision"], source_path)
    else:
        run_id = "local:" + source_sha[:16]

    mapping = KNOWN_MAPPINGS.get(mapping_version)
    mapping_verified = mapping is not None
    block_kinds = mapping["block_kinds"] if mapping else {}
    media_root = Path(media_root) if media_root is not None else None
    time_semantics = mapping["time_semantics"] if mapping else "unknown"

    events: list[dict] = []
    structure = {
        "run_id": run_id,
        "mapping_version": mapping_version,
        "mapping_verified": mapping_verified,
        "bom": bom,
        "lines_total": len(lines),
        "blank_lines": [],
        "malformed_lines": [],
        "records": 0,
        "events": 0,
        "unsupported": False,
        "header": None,
        "evaluation_only": {},
        "evaluation_only_pointers": [],
        "roots": [],
        "duplicate_ids": [],
        "branch_parents": [],
        "missing_parents": [],
        "records_without_id": 0,
        "record_types": {},
        "roles": {},
        "block_types": {},
        "tool_names": {},
        "tool_calls": 0,
        "tool_results": 0,
        "duplicate_call_ids": [],
        "calls_without_result": [],
        "unmatched_tool_results": [],
        "synthetic_events": [],
        "unknown_blocks": 0,
        "unknown_records": 0,
        "media": [],
    }
    record_types = Counter()
    roles = Counter()
    block_types = Counter()
    tool_names = Counter()
    ids = Counter()
    parents = Counter()
    seen_ids = set()
    first_record = None
    call_ids = Counter()
    call_event_by_id: dict[str, str] = {}
    result_events: list[tuple[str, str | None]] = []

    for index, raw_line in enumerate(lines):
        line_no = index + 1
        if raw_line.strip() == "":
            structure["blank_lines"].append(line_no)
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            structure["malformed_lines"].append(line_no)
            events.append(_new_event(
                run_id, line_no, 0, source_sha, "", "unknown",
                {"raw_line": raw_line, "error": str(exc)},
                missing=["json_decode"], origin="unknown", time_semantics=time_semantics,
            ))
            continue
        if not isinstance(record, dict):
            structure["malformed_lines"].append(line_no)
            events.append(_new_event(
                run_id, line_no, 0, source_sha, "", "unknown", {"raw_value": record},
                missing=["record_not_object"], origin="unknown", time_semantics=time_semantics,
            ))
            continue

        structure["records"] += 1
        if first_record is None:
            first_record = record
        rtype = record.get("type")
        record_types[rtype] += 1
        rid = record.get("id")
        base_missing = []
        if rid is None:
            structure["records_without_id"] += 1
            base_missing.append("id")
        else:
            if rid in seen_ids:
                ids[rid] += 1
            seen_ids.add(rid)
        if "parentId" not in record:
            base_missing.append("parent_id")
        elif record.get("parentId") is None:
            structure["roots"].append(rid)
        else:
            parents[record["parentId"]] += 1
        if "timestamp" not in record:
            base_missing.append("timestamp")

        if rtype == "message" and isinstance(record.get("message"), dict):
            message = record["message"]
            role = message.get("role")
            roles[role] += 1
            synthetic = _is_synthetic(record, message)
            origin = "export_synthetic" if synthetic else "recorded"
            message_meta = {k: v for k, v in message.items() if k != "content"}
            msg_missing = list(base_missing)
            if "timestamp" not in message:
                msg_missing.append("message_timestamp")
            if role == "assistant" and "usage" not in message:
                msg_missing.append("usage")
            call_id = message.get("toolCallId") if role == "toolResult" else None
            tool_name = message.get("toolName") if role == "toolResult" else None
            if role == "toolResult":
                if call_id is None:
                    msg_missing.append("call_id")
                if tool_name is None:
                    msg_missing.append("tool_name")
            content = message.get("content")
            if not isinstance(content, list):
                kind = ROLE_FALLBACK_KIND.get(role, "unknown") if mapping_verified else "unknown"
                events.append(_new_event(
                    run_id, line_no, 0, source_sha, "/message/content", kind, content,
                    record=record, message=message, call_id=call_id, tool_name=tool_name,
                    missing=msg_missing + ["content_not_list"], origin=origin,
                    time_semantics=time_semantics, message_meta=message_meta,
                ))
                continue
            if not content:
                kind = ROLE_FALLBACK_KIND.get(role, "unknown") if mapping_verified else "unknown"
                events.append(_new_event(
                    run_id, line_no, 0, source_sha, "/message", kind, message,
                    record=record, message=message, call_id=call_id, tool_name=tool_name,
                    missing=msg_missing + ["empty_content"], origin=origin,
                    time_semantics=time_semantics, message_meta=message_meta,
                ))
                continue
            for block_index, block in enumerate(content):
                pointer = f"/message/content/{block_index}"
                btype = block.get("type") if isinstance(block, dict) else None
                block_types[f"{role}:{btype}"] += 1
                kind = block_kinds.get((role, btype)) if mapping_verified else None
                block_missing = list(msg_missing)
                if kind is None:
                    kind = "unknown"
                    block_missing.append("block_type_unmapped")
                    structure["unknown_blocks"] += 1
                b_call_id, b_tool = call_id, tool_name
                if kind == "tool_call":
                    b_call_id = block.get("id")
                    b_tool = block.get("name")
                    if b_call_id is None:
                        block_missing.append("call_id")
                    if b_tool is None:
                        block_missing.append("tool_name")
                    tool_names[b_tool] += 1
                event = _new_event(
                    run_id, line_no, block_index, source_sha, pointer, kind, block,
                    record=record, message=message, call_id=b_call_id, tool_name=b_tool,
                    missing=block_missing, origin=origin, time_semantics=time_semantics,
                    message_meta=message_meta,
                )
                events.append(event)
                if synthetic:
                    structure["synthetic_events"].append(event["event_id"])
                if kind == "tool_call":
                    structure["tool_calls"] += 1
                    if b_call_id is not None:
                        call_ids[b_call_id] += 1
                        call_event_by_id.setdefault(b_call_id, event["event_id"])
                elif kind == "tool_result":
                    structure["tool_results"] += 1
                    result_events.append((event["event_id"], b_call_id))
                _scan_media(block, pointer, line_no, event["event_id"], structure["media"])
                if media_root is not None:
                    stored: list = []
                    event["payload"] = _externalize_media(block, media_root, stored)
                    for item in stored:
                        for entry in structure["media"]:
                            if entry.get("sha256") == item["sha256"] and entry["event_id"] == event["event_id"]:
                                entry["stored_path"] = item["stored_path"]
            if role == "toolResult" and isinstance(message.get("details"), (dict, list)):
                _scan_media(message["details"], "/message/details", line_no,
                            f"{run_id}:{line_no}:0", structure["media"])
            continue

        # non-message records
        if rtype in SYSTEM_RECORD_TYPES and mapping_verified:
            kind = "system"
            missing = list(base_missing)
        else:
            kind = "unknown"
            missing = base_missing + ["record_type_unmapped"]
            structure["unknown_records"] += 1
            structure["unknown_blocks"] += 1
        event = _new_event(
            run_id, line_no, 0, source_sha, "", kind, record, record=record,
            missing=missing, origin="recorded", time_semantics=time_semantics,
        )
        events.append(event)
        if rtype == "session":
            structure["header"] = {k: record.get(k) for k in
                                   ("type", "version", "harness", "id", "model", "task_id",
                                    "task_category", "run_id", "source_archive", "timestamp")}
            eval_only = {k: record[k] for k in EVALUATION_ONLY_HEADER_FIELDS if k in record}
            if eval_only:
                structure["evaluation_only"].update(eval_only)
                structure["evaluation_only_pointers"].append(
                    {"event_id": event["event_id"], "pointers": [f"/{k}" for k in eval_only]}
                )

    # sequence = record/block order, never wall clock
    for seq, event in enumerate(events):
        event["sequence"] = seq

    # anomalies
    structure["duplicate_ids"] = sorted(ids)
    structure["branch_parents"] = sorted(p for p, c in parents.items() if c > 1)
    structure["missing_parents"] = sorted(p for p in parents if p not in seen_ids)
    structure["duplicate_call_ids"] = sorted(c for c, n in call_ids.items() if n > 1)
    matched_calls = {cid for _, cid in result_events if cid is not None}
    structure["calls_without_result"] = sorted(c for c in call_ids if c not in matched_calls)
    structure["unmatched_tool_results"] = [
        eid for eid, cid in result_events if cid is None or cid not in call_ids
    ]
    structure["record_types"] = dict(record_types)
    structure["roles"] = dict(roles)
    structure["block_types"] = dict(block_types)
    structure["tool_names"] = dict(tool_names)
    structure["events"] = len(events)

    # dispatch check on header
    expected = mapping["header"] if mapping else None
    if not first_record:
        decode_status = "empty_session"
        structure["unsupported"] = True
    elif expected is None:
        decode_status = "mapping_unverified"
    elif any(first_record.get(k) != v for k, v in expected.items()):
        decode_status = "unsupported_schema"
        structure["unsupported"] = True
    else:
        decode_status = "decoded"
    structure["decode_status"] = decode_status
    return {
        "run_id": run_id,
        "mapping_version": mapping_version,
        "decode_status": decode_status,
        "events": events,
        "structure": structure,
    }


# --- CLI -----------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _select_runs(sample: dict, group: str) -> list[dict]:
    runs = sample.get("runs", [])
    if group == "schema_probe":
        return [r for r in runs if r.get("schema_probe")]
    if group == "all_selected":
        return list(runs)
    raise ValueError(f"unknown group {group!r}")


def decode_group(data_dir, group: str) -> dict:
    data_dir = Path(data_dir)
    source = json.loads((data_dir / "source.json").read_text(encoding="utf-8"))
    sample = json.loads((data_dir / "sample.json").read_text(encoding="utf-8"))
    inventory = {r["path"]: r for r in _load_jsonl(data_dir / "inventory.jsonl")}
    identity = {"repo_id": source["repo_id"], "revision": source["revision"]}
    views = data_dir / "views"
    views.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "decode_manifest.json"
    manifest = {"mapping_version": MAPPING_VERSION, "runs": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("runs", {})

    summary = {"group": group, "decoded": [], "unsupported": [], "missing_raw": [],
               "identity_mismatch": [], "pending": []}
    for run in _select_runs(sample, group):
        source_path = run.get("source_path")
        if not source_path:
            summary["pending"].append(run.get("selection_id"))
            continue
        row = inventory.get(source_path)
        raw = data_dir / "raw" / source_path
        if row is None or row.get("status") not in ("downloaded", "redownloaded", "reused") or not raw.exists():
            summary["missing_raw"].append(source_path)
            manifest["runs"][run["run_id"]] = {"source_path": source_path, "status": "missing_raw"}
            continue
        out = decode_session(raw, row["sha256"], MAPPING_VERSION, identity=identity,
                             source_path=source_path, media_root=views / "media")
        run_id = out["run_id"]
        if run_id != run.get("run_id"):
            raise RuntimeError(f"run_id drift for {source_path}: sample {run.get('run_id')} vs decode {run_id}")
        header = out["structure"].get("header") or {}
        identity_ok = header.get("model") == run.get("model") and header.get("task_id") == run.get("task_id")
        out["structure"]["identity_check"] = {
            "expected_model": run.get("model"), "header_model": header.get("model"),
            "expected_task": run.get("task_id"), "header_task": header.get("task_id"),
            "ok": identity_ok,
        }
        view_path = views / f"{run_id}.jsonl"
        with open(view_path, "w", encoding="utf-8", newline="\n") as handle:
            for event in out["events"]:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        (views / f"{run_id}.meta.json").write_text(
            json.dumps(out["structure"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        status = out["decode_status"]
        manifest["runs"][run_id] = {
            "source_path": source_path, "status": status, "identity_ok": identity_ok,
            "events": len(out["events"]), "records": out["structure"]["records"],
            "malformed_lines": len(out["structure"]["malformed_lines"]),
            "file_sha256": row["sha256"], "view": view_path.name,
        }
        if not identity_ok:
            summary["identity_mismatch"].append(run_id)
        (summary["decoded"] if status == "decoded" else summary["unsupported"]).append(run_id)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--group", required=True, choices=["schema_probe", "all_selected"])
    args = parser.parse_args(argv)
    summary = decode_group(args.data, args.group)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["missing_raw"] or summary["identity_mismatch"]:
        return 4
    return 3 if summary["unsupported"] else 0


if __name__ == "__main__":
    sys.exit(main())
