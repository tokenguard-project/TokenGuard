"""Bidirectional UID projection between the frozen label namespace and the
current replay graph namespace.

The labels were authored on the old benchmark dump.  The current normalizer may
renumber events (``eNNNNNN``) while preserving calls, model-message indices and
the original source coordinates.  Scoring keyed only by the printed unit id
would then silently turn a real hit into a miss.  This module builds an
auditable table old label unit -> original source -> current unit(s), and the
inverse table, without reading ``y``, ``type`` or any prediction result.

Design rules
------------
* An event is matched by immutable source coordinates plus kind/role/content
  hash; event numbers and equal text alone are never sufficient.
* A call is matched by its frozen ``call_id`` only together with a source
  coordinate or original-call identity check.  Arguments/tool names are
  recorded even when the normalizer rewrites them.
* A model unit is matched by the same message-identity rule the product uses
  (message key / turn / message index / record index), never by a bare number.
* Ambiguous or missing evidence is explicit (``multiple`` / ``unmapped``).
* The table columns deliberately contain only ids, coordinates, hashes and
  short reasons, never original prompt or reply text.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "uid-projection/v1"
TABLE_NAME = "uid-projection.tsv"
REVERSE_NAME = "uid-projection-reverse.tsv"
SUMMARY_NAME = "uid-projection-summary.json"
UNRESOLVED_NAME = "uid-projection-unresolved.tsv"

_COORD_FIELDS = (
    "record_index", "block_index", "step_index", "turn_index",
    "text_start", "text_end", "message_index", "declaration_index",
)
_UNIT_EVENT = re.compile(r"-e\d{6}$")
_UNIT_CALL = re.compile(r"-m\d+c\d+$")

TABLE_COLUMNS = [
    "uid", "family", "trace_id", "segment", "part", "harness", "scope",
    "unit", "unit_kind", "status", "decision", "mapping", "new_unit",
    "new_units", "old_event_id", "new_event_ids", "old_call_id",
    "new_call_ids", "old_model_unit", "new_model_unit",
    "old_coord", "new_coord", "old_role", "new_role", "old_kind", "new_kind",
    "old_content_sha16", "new_content_sha16",
    "old_visible_sha16", "new_visible_sha16",
    "old_visible", "new_visible",
    "old_arguments_sha16", "new_arguments_sha16",
    "old_tool", "new_tool", "old_original_call_id", "new_original_call_id",
    "source_record", "source_block", "source_step", "source_turn",
    "source_text_start", "source_text_end", "source_path_sha16",
    "evidence", "reason",
]
REVERSE_COLUMNS = [
    "new_unit", "new_unit_kind", "old_uid", "old_unit", "family",
    "trace_id", "segment", "status", "mapping", "evidence",
]


def _sha16(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, (str, bytes)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str):
        value = value.encode("utf-8", "surrogatepass")
    return hashlib.sha256(value).hexdigest()[:16]


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: str | Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_lines_from_bytes(data: bytes, slices: Sequence[Sequence[int]]) -> list[dict]:
    out = []
    for offset, length, _index in slices:
        chunk = data[offset:offset + length]
        if chunk.endswith(b"\n"):
            chunk = chunk[:-1]
        out.append(json.loads(chunk.decode("utf-8")))
    return out


def _read_new_entry(entry: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    events_path = entry.get("events_path") or ""
    with open(events_path, "rb") as f:
        events_bytes = f.read()
    events = _json_lines_from_bytes(events_bytes, entry.get("events") or [])
    call_path = os.path.join(os.path.dirname(events_path), "call_map.jsonl")
    if os.path.exists(call_path):
        with open(call_path, "rb") as f:
            call_bytes = f.read()
        calls = _json_lines_from_bytes(call_bytes, entry.get("call_map") or [])
    else:
        calls = []
    return events, calls


def _read_old_entry(zf: zipfile.ZipFile, entry: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    events_path = entry.get("events_path") or ""
    events_bytes = zf.read(events_path)
    events = _json_lines_from_bytes(events_bytes, entry.get("events") or [])
    call_path = events_path.rsplit("/", 1)[0] + "/call_map.jsonl"
    try:
        call_bytes = zf.read(call_path)
    except KeyError:
        calls = []
    else:
        calls = _json_lines_from_bytes(call_bytes, entry.get("call_map") or [])
    return events, calls


def _event_coord(event: Mapping[str, Any]) -> tuple:
    ref = event.get("source_ref") or {}
    if ref.get("record_index") is not None:
        return ("record", ref.get("record_index"), ref.get("block_index"),
                ref.get("step_index"))
    if ref.get("turn_index") is not None:
        return ("turn", ref.get("turn_index"), ref.get("text_start"),
                ref.get("text_end"), ref.get("block_index"))
    if ref.get("message_index") is not None:
        return ("message", ref.get("message_index"), ref.get("block_index"))
    if ref.get("text_start") is not None:
        return ("text", ref.get("text_start"), ref.get("text_end"),
                ref.get("block_index"))
    if ref.get("declaration_index") is not None:
        return ("declaration", ref.get("declaration_index"), ref.get("block_index"))
    values = tuple(sorted((key, str(ref.get(key))) for key in _COORD_FIELDS
                          if ref.get(key) is not None))
    return ("other", values)


def _call_coord(call: Mapping[str, Any]) -> tuple:
    coord = _event_coord(call)
    if coord[0] == "other":
        return ("call", call.get("message_index"), call.get("call_index"),
                call.get("tool_name_raw"))
    return coord


def _event_hash(event: Mapping[str, Any]) -> str:
    payload = "\x1f".join([
        str(event.get("kind") or ""),
        str(event.get("role") or ""),
        str(event.get("content") or ""),
    ])
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def _event_visible(event: Mapping[str, Any]) -> str:
    return "1" if str(event.get("visible_text") or "").strip() else ""


def _event_coord_text(coord: tuple) -> str:
    return ":".join(str(x) if x is not None else "" for x in coord)


def _call_semantics(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "coord": _call_coord(call),
        "original_call_id": call.get("original_call_id") or "",
        "arguments_sha16": _sha16(call.get("arguments_raw")),
        "tool": call.get("tool_name_raw") or "",
        "call_id": call.get("call_id") or "",
    }


def _same_role(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return str(left.get("role") or "") == str(right.get("role") or "")


def _same_kind(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return str(left.get("kind") or "") == str(right.get("kind") or "")


def _event_mapping(old_event: Mapping[str, Any],
                   new_events: Sequence[Mapping[str, Any]],
                   new_by_coord: Mapping[tuple, list[Mapping[str, Any]]],
                   new_by_hash: Mapping[str, list[Mapping[str, Any]]]) -> dict[str, Any]:
    """Return mapping evidence for one old event.  Never guesses on ties."""
    coord = _event_coord(old_event)
    content_sha = _event_hash(old_event)
    candidates = list(new_by_coord.get(coord, ()))
    same_kind_role = [e for e in candidates
                      if _same_kind(e, old_event) and _same_role(e, old_event)]
    exact = [e for e in same_kind_role if _event_hash(e) == content_sha]
    if len(exact) == 1:
        return {"targets": exact, "mapping": "event_coord_content",
                "decision": "unique", "status": "mapped"}
    if len(exact) > 1:
        return {"targets": exact, "mapping": "event_coord_content",
                "decision": "multiple", "status": "multiple",
                "reason": "same_coordinates_and_content"}
    if len(same_kind_role) == 1:
        return {"targets": same_kind_role, "mapping": "event_coord_kind_role",
                "decision": "unique", "status": "mapped"}
    if len(same_kind_role) > 1:
        return {"targets": same_kind_role, "mapping": "event_coord_kind_role",
                "decision": "multiple", "status": "multiple",
                "reason": "same_coordinates_kind_role"}
    # Coordinates may have changed while the immutable text did not.  This is
    # only accepted when the content hash is unique in the whole trace.
    fallback = [e for e in new_by_hash.get(content_sha, ())
                if _same_kind(e, old_event) and _same_role(e, old_event)]
    if len(fallback) == 1:
        return {"targets": fallback, "mapping": "event_content_fallback",
                "decision": "unique", "status": "mapped",
                "reason": "coordinates_changed"}
    if len(fallback) > 1:
        return {"targets": fallback, "mapping": "event_content_fallback",
                "decision": "multiple", "status": "multiple",
                "reason": "content_duplicate"}
    return {"targets": [], "mapping": "", "decision": "undecided",
            "status": "unmapped", "reason": "no_source_coordinates_or_content"}


def _message_identity(event: Mapping[str, Any]) -> tuple[tuple | None, int | None]:
    """Product model-message identity (units.py), reduced to the fields that
    are present in both the old and current normalized events."""
    ref = event.get("source_ref") or {}
    if ref.get("message_key") is not None:
        index = ref.get("record_index")
        if index is None:
            index = ref.get("turn_index")
        if index is None:
            index = ref.get("message_index")
        return ("message_key", str(ref["message_key"])), index
    if ref.get("turn_index") is not None:
        return ("turn", int(ref["turn_index"])), int(ref["turn_index"])
    if ref.get("message_index") is not None:
        return ("message_index", int(ref["message_index"])), int(ref["message_index"])
    if ref.get("record_index") is not None:
        return ("record", int(ref["record_index"])), int(ref["record_index"])
    return None, None


def _is_agent_message(event: Mapping[str, Any]) -> bool:
    if event.get("kind") == "message":
        return str(event.get("role") or "").casefold() in {"assistant", "agent"}
    return event.get("kind") == "tool_call"


def _model_groups(events: Sequence[Mapping[str, Any]], trace_id: str) -> dict[str, list[dict]]:
    groups: dict[tuple, list[tuple[int, dict]]] = collections.defaultdict(list)
    for event in events:
        if not _is_agent_message(event):
            continue
        key, index = _message_identity(event)
        if key is None or index is None:
            continue
        groups[key].append((int(index), event))
    out: dict[str, list[dict]] = {}
    for key, rows in groups.items():
        index = min(item[0] for item in rows)
        unit = f"model:{trace_id}:m{index:04d}"
        out.setdefault(unit, []).extend(event for _i, event in rows)
    return out


def _model_fingerprints(events: Sequence[Mapping[str, Any]]) -> list[str]:
    seen = set()
    out = []
    for event in events:
        fp = _event_coord_text(_event_coord(event)) + "|" + _event_hash(event)
        if fp not in seen:
            seen.add(fp)
            out.append(fp)
    return sorted(out)


def _map_model(unit: str, trace_id: str, old_events: Sequence[Mapping[str, Any]],
               new_events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    old_groups = _model_groups(old_events, trace_id)
    new_groups = _model_groups(new_events, trace_id)
    if unit in old_groups and unit in new_groups:
        old_fp = set(_model_fingerprints(old_groups[unit]))
        new_fp = set(_model_fingerprints(new_groups[unit]))
        shared = len(old_fp & new_fp)
        return {"targets": [new_groups[unit][0]], "target_unit": unit,
                "mapping": "model_message_index",
                "decision": "unique", "status": "mapped",
                "evidence": f"shared_events={shared};old_events={len(old_fp)};new_events={len(new_fp)}"}
    # The message index can move when a reader inserts synthetic records.
    # Match the old model group to a new group only by shared immutable events.
    old_group = old_groups.get(unit)
    if old_group:
        old_fp = set(_model_fingerprints(old_group))
        scored = []
        for candidate, rows in new_groups.items():
            new_fp = set(_model_fingerprints(rows))
            common = old_fp & new_fp
            if common:
                scored.append((len(common), candidate, rows))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            _n, candidate, rows = scored[0]
            return {"targets": [rows[0]], "target_unit": candidate,
                    "mapping": "model_group_fallback",
                    "decision": "unique", "status": "mapped",
                    "reason": "message_index_moved",
                    "evidence": f"candidate={candidate};shared_events={scored[0][0]}"}
        if len(scored) > 1:
            return {"targets": [rows[0] for _n, _c, rows in scored],
                    "target_units": [candidate for _n, candidate, _rows in scored],
                    "mapping": "model_group_fallback", "decision": "multiple",
                    "status": "multiple", "reason": "shared_events_tie"}
    return {"targets": [], "mapping": "", "decision": "undecided",
            "status": "unmapped", "reason": "no_model_group"}


def _map_call(unit: str, old_calls: Mapping[str, Mapping[str, Any]],
              new_calls: Mapping[str, Mapping[str, Any]],
              old_by_coord: Mapping[tuple, list[Mapping[str, Any]]],
              new_by_coord: Mapping[tuple, list[Mapping[str, Any]]]) -> dict[str, Any]:
    old = old_calls.get(unit)
    new = new_calls.get(unit)
    if new is not None:
        if old is None:
            return {"targets": [new], "mapping": "call_id_new_only",
                    "decision": "unique", "status": "mapped",
                    "reason": "old_call_missing"}
        old_sem = _call_semantics(old)
        new_sem = _call_semantics(new)
        evidence = []
        if old_sem["coord"] == new_sem["coord"]:
            evidence.append("coord=eq")
        if old_sem["original_call_id"] and old_sem["original_call_id"] == new_sem["original_call_id"]:
            evidence.append("original=eq")
        if old_sem["arguments_sha16"] == new_sem["arguments_sha16"]:
            evidence.append("args=eq")
        if old_sem["tool"] == new_sem["tool"]:
            evidence.append("tool=eq")
        if any(item in evidence for item in ("coord=eq", "original=eq")):
            return {"targets": [new], "mapping": "call_id_source",
                    "decision": "unique", "status": "mapped",
                    "evidence": ";".join(evidence)}
    if old is not None:
        coord = _call_coord(old)
        candidates = list(new_by_coord.get(coord, ()))
        candidates = [c for c in candidates
                      if c.get("tool_name_raw") == old.get("tool_name_raw")
                      or c.get("original_call_id") == old.get("original_call_id")]
        if len(candidates) == 1:
            return {"targets": candidates, "mapping": "call_source_fallback",
                    "decision": "unique", "status": "mapped",
                    "reason": "call_id_changed"}
        if len(candidates) > 1:
            return {"targets": candidates, "mapping": "call_source_fallback",
                    "decision": "multiple", "status": "multiple",
                    "reason": "call_id_changed_source_tie"}
    return {"targets": [], "mapping": "", "decision": "undecided",
            "status": "unmapped", "reason": "call_not_in_current_replay"}


class OldZip:
    """Read the frozen old index files from the benchmark zip."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.zf = zipfile.ZipFile(self.path)
        self.indexes: dict[str, tuple[str, dict]] = {}
        self.index_names = []
        for name in self.zf.namelist():
            if not name.startswith("indexes/") or not name.endswith(".json"):
                continue
            try:
                payload = json.loads(self.zf.read(name))
            except (KeyError, json.JSONDecodeError):
                continue
            data = payload.get("index", payload) if isinstance(payload, dict) else {}
            if not isinstance(data, dict):
                continue
            self.index_names.append(name)
            for key, entry in data.items():
                self.indexes.setdefault(str(key), (name, entry))

    def resolve(self, trace_id: str, manifest_rows: Sequence[Mapping[str, Any]]) -> tuple[str, dict] | None:
        if trace_id in self.indexes:
            return self.indexes[trace_id]
        for row in manifest_rows:
            key = row.get("index_key") or ""
            if key and key in self.indexes:
                return self.indexes[key]
        candidate = trace_id
        while "-" in candidate:
            candidate = candidate.rsplit("-", 1)[0]
            if candidate in self.indexes:
                return self.indexes[candidate]
        return None


def _scope_for(trace_id: str, segment: str,
               manifest: Mapping[tuple[str, str], Mapping[str, Any]]) -> tuple[str, Mapping[str, Any] | None]:
    row = manifest.get((trace_id, str(segment)))
    if row is None:
        return "no_key", None
    return ("in" if str(row.get("in_scope")) == "1" else "out"), row


def _base_row(label: Mapping[str, Any], scope: str) -> dict[str, str]:
    return {
        "uid": label.get("uid") or "",
        "family": label.get("family") or "",
        "trace_id": label.get("trace_id") or "",
        "segment": str(label.get("segment") or ""),
        "part": label.get("part") or "",
        "harness": label.get("harness") or "",
        "scope": scope,
        "unit": label.get("unit") or "",
        "unit_kind": _unit_kind(label.get("unit") or ""),
    }


def _unit_kind(unit: str) -> str:
    if unit.startswith("model:"):
        return "model"
    if _UNIT_EVENT.search(unit):
        return "event"
    if _UNIT_CALL.search(unit):
        return "call"
    return "other"


def _mapping_row(base: Mapping[str, str], result: Mapping[str, Any],
                 old_obj: Mapping[str, Any] | None = None,
                 trace_id: str = "") -> dict[str, str]:
    targets = list(result.get("targets") or [])
    if result.get("target_units"):
        new_units = [str(x) for x in result["target_units"]]
    elif result.get("target_unit"):
        new_units = [str(result["target_unit"])]
    else:
        new_units = []
        for target in targets:
            if isinstance(target, str):
                new_units.append(target)
            elif target.get("event_id"):
                new_units.append(str(target["event_id"]))
            elif target.get("call_id"):
                new_units.append(str(target["call_id"]))
            else:
                new_units.append(str(target))
    new_units = sorted(set(new_units))
    row = dict(base)
    row.update({
        "status": result.get("status") or "unmapped",
        "decision": result.get("decision") or "undecided",
        "mapping": result.get("mapping") or "",
        "new_unit": new_units[0] if new_units else "",
        "new_units": ",".join(new_units),
        "evidence": result.get("evidence") or "",
        "reason": result.get("reason") or "",
    })
    if old_obj is not None:
        ref = old_obj.get("source_ref") or {}
        row.update({
            "old_event_id": str(old_obj.get("event_id") or ""),
            "old_call_id": str(old_obj.get("call_id") or ""),
            "old_role": str(old_obj.get("role") or ""),
            "old_kind": str(old_obj.get("kind") or ""),
            "old_content_sha16": _sha16(old_obj.get("content")),
            "old_visible_sha16": _sha16(old_obj.get("visible_text")),
            "old_visible": _event_visible(old_obj),
            "source_record": str(ref.get("record_index") if ref.get("record_index") is not None else ""),
            "source_block": str(ref.get("block_index") if ref.get("block_index") is not None else ""),
            "source_step": str(ref.get("step_index") if ref.get("step_index") is not None else ""),
            "source_turn": str(ref.get("turn_index") if ref.get("turn_index") is not None else ""),
            "source_text_start": str(ref.get("text_start") if ref.get("text_start") is not None else ""),
            "source_text_end": str(ref.get("text_end") if ref.get("text_end") is not None else ""),
            "source_path_sha16": _sha16(ref.get("path")),
        })
        if base.get("unit_kind") == "call":
            row["old_arguments_sha16"] = _sha16(old_obj.get("arguments_raw"))
            row["old_tool"] = str(old_obj.get("tool_name_raw") or "")
            row["old_original_call_id"] = str(old_obj.get("original_call_id") or "")
    if targets:
        target = targets[0]
        if isinstance(target, Mapping):
            ref = target.get("source_ref") or {}
            row.update({
                "new_event_ids": str(target.get("event_id") or ""),
                "new_call_ids": str(target.get("call_id") or ""),
                "new_role": str(target.get("role") or ""),
                "new_kind": str(target.get("kind") or ""),
                "new_content_sha16": _sha16(target.get("content")),
                "new_visible_sha16": _sha16(target.get("visible_text")),
                "new_visible": _event_visible(target),
                "new_coord": _event_coord_text(_event_coord(target)),
            })
            if base.get("unit_kind") == "call":
                row["new_arguments_sha16"] = _sha16(target.get("arguments_raw"))
                row["new_tool"] = str(target.get("tool_name_raw") or "")
                row["new_original_call_id"] = str(target.get("original_call_id") or "")
            if base.get("unit_kind") == "model":
                row["new_model_unit"] = new_units[0] if new_units else ""
            if base.get("unit_kind") == "event":
                row["new_event_ids"] = ",".join(new_units)
    if old_obj is not None:
        row["old_coord"] = _event_coord_text(_event_coord(old_obj))
        if base.get("unit_kind") == "model":
            row["old_model_unit"] = base.get("unit") or ""
    return row


def build_projection(index_path: str | Path, old_zip_path: str | Path,
                     labels_path: str | Path, manifest_path: str | Path,
                     out_dir: str | Path | None = None) -> "Projection":
    index_path = Path(index_path)
    labels_path = Path(labels_path)
    manifest_path = Path(manifest_path)
    old_zip_path = Path(old_zip_path)
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    index = payload.get("index", payload)
    labels = read_tsv(labels_path)
    manifest_rows = read_tsv(manifest_path)
    manifest: dict[tuple[str, str], dict[str, str]] = {}
    by_trace_manifest: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for row in manifest_rows:
        manifest[(row.get("trace_id") or "", str(row.get("segment") or ""))] = row
        by_trace_manifest[row.get("trace_id") or ""].append(row)
    old_zip = OldZip(old_zip_path)

    by_trace: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for row in labels:
        by_trace[row.get("trace_id") or ""].append(row)

    rows: list[dict[str, str]] = []
    for trace_id in sorted(by_trace):
        trace_labels = by_trace[trace_id]
        new_entry = index.get(trace_id)
        new_events, new_calls = _read_new_entry(new_entry) if new_entry else ([], [])
        new_by_coord = collections.defaultdict(list)
        new_by_hash = collections.defaultdict(list)
        for event in new_events:
            new_by_coord[_event_coord(event)].append(event)
            new_by_hash[_event_hash(event)].append(event)
        new_calls_by_id = {str(c.get("call_id")): c for c in new_calls if c.get("call_id")}
        new_calls_by_coord = collections.defaultdict(list)
        for call in new_calls:
            new_calls_by_coord[_call_coord(call)].append(call)
        old_entry = old_zip.resolve(trace_id, by_trace_manifest.get(trace_id, []))
        old_events, old_calls = _read_old_entry(old_zip.zf, old_entry[1]) if old_entry else ([], [])
        old_calls_by_id = {str(c.get("call_id")): c for c in old_calls if c.get("call_id")}
        old_calls_by_coord = collections.defaultdict(list)
        for call in old_calls:
            old_calls_by_coord[_call_coord(call)].append(call)
        old_events_by_id = {str(e.get("event_id")): e for e in old_events}
        for label in trace_labels:
            scope, _mrow = _scope_for(trace_id, label.get("segment") or "", manifest)
            base = _base_row(label, scope)
            if scope != "in":
                status = "out_of_scope" if scope == "out" else "no_key"
                result = {"targets": [], "status": status, "decision": "not_applicable",
                          "reason": "excluded_from_formal_scope" if scope == "out" else "no_manifest_key"}
                rows.append(_mapping_row(base, result, trace_id=trace_id))
                continue
            if new_entry is None:
                result = {"targets": [], "status": "no_new_trace", "decision": "not_applicable",
                          "reason": "trace_missing_from_current_index"}
                rows.append(_mapping_row(base, result, trace_id=trace_id))
                continue
            unit = label.get("unit") or ""
            kind = base["unit_kind"]
            old_obj = None
            if kind == "event":
                old_obj = old_events_by_id.get(unit)
                if old_obj is None:
                    result = {"targets": [], "status": "unmapped", "decision": "undecided",
                              "reason": "old_event_missing"}
                else:
                    result = _event_mapping(old_obj, new_events, new_by_coord, new_by_hash)
            elif kind == "call":
                old_obj = old_calls_by_id.get(unit)
                result = _map_call(unit, old_calls_by_id, new_calls_by_id,
                                   old_calls_by_coord, new_calls_by_coord)
            elif kind == "model":
                result = _map_model(unit, trace_id, old_events, new_events)
                if result["targets"]:
                    old_group = _model_groups(old_events, trace_id).get(unit) or []
                    old_obj = old_group[0] if old_group else None
            else:
                result = {"targets": [], "status": "unmapped", "decision": "undecided",
                          "reason": "unrecognised_unit_shape"}
            row = _mapping_row(base, result, old_obj=old_obj, trace_id=trace_id)
            if kind == "model" and result.get("targets"):
                row["new_model_unit"] = row["new_unit"]
            rows.append(row)

    rows.sort(key=lambda r: r.get("uid", ""))
    reverse = []
    for row in rows:
        if row.get("status") not in {"mapped", "multiple"}:
            continue
        for new_unit in (row.get("new_units") or "").split(","):
            if not new_unit:
                continue
            reverse.append({
                "new_unit": new_unit,
                "new_unit_kind": row.get("unit_kind", ""),
                "old_uid": row.get("uid", ""),
                "old_unit": row.get("unit", ""),
                "family": row.get("family", ""),
                "trace_id": row.get("trace_id", ""),
                "segment": row.get("segment", ""),
                "status": row.get("status", ""),
                "mapping": row.get("mapping", ""),
                "evidence": row.get("evidence", ""),
            })
    reverse.sort(key=lambda r: (r["new_unit"], r["family"], r["old_uid"]))
    projection = Projection(rows, reverse, {
        "schema": SCHEMA,
        "index_sha256": _sha256_file(index_path),
        "old_zip_sha256": _sha256_file(old_zip_path),
        "labels_sha256": _sha256_file(labels_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "index_schema": payload.get("schema", ""),
        "old_indexes": old_zip.index_names,
    })
    projection.summary.update(projection.compute_summary())
    if out_dir is not None:
        projection.write(out_dir)
    return projection


class Projection:
    def __init__(self, rows: Sequence[Mapping[str, str]],
                 reverse: Sequence[Mapping[str, str]],
                 meta: Mapping[str, Any] | None = None):
        self.rows = [dict(r) for r in rows]
        self.reverse = [dict(r) for r in reverse]
        self.meta = dict(meta or {})
        self.summary = dict(self.meta)
        self.by_uid = {r.get("uid", ""): r for r in self.rows}
        self.by_unit_family: dict[tuple[str, str], dict[str, str]] = {}
        self.by_unit_any: dict[str, dict[str, str]] = {}
        self._targets: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        self._targets_any: dict[str, set[str]] = collections.defaultdict(set)
        self._sources: dict[str, list[str]] = collections.defaultdict(list)
        for row in self.rows:
            self.by_unit_family.setdefault(
                (row.get("unit", ""), row.get("family", "")), row)
            self.by_unit_any.setdefault(row.get("unit", ""), row)
            if row.get("status") not in {"mapped", "multiple"}:
                continue
            for new_unit in (row.get("new_units") or "").split(","):
                if new_unit:
                    self._targets[(new_unit, row.get("family", ""))].append(row.get("unit", ""))
                    self._targets_any[new_unit].add(row.get("unit", ""))
                    self._sources[row.get("unit", "")].append(new_unit)
        self.table_sha256 = _sha16("\n".join(
            "\t".join(row.get(col, "") for col in TABLE_COLUMNS) for row in self.rows))

    def compute_summary(self) -> dict[str, Any]:
        counts = {
            "labels": len(self.rows),
            "by_scope": dict(collections.Counter(r.get("scope", "") for r in self.rows)),
            "by_family": dict(collections.Counter(r.get("family", "") for r in self.rows)),
            "by_unit_kind": dict(collections.Counter(r.get("unit_kind", "") for r in self.rows)),
            "by_status": dict(collections.Counter(r.get("status", "") for r in self.rows)),
            "by_mapping": dict(collections.Counter(r.get("mapping", "") for r in self.rows)),
        }
        in_rows = [r for r in self.rows if r.get("scope") == "in"]
        counts["in_scope"] = len(in_rows)
        counts["in_scope_mapped"] = sum(1 for r in in_rows if r.get("status") == "mapped")
        counts["in_scope_multiple"] = sum(1 for r in in_rows if r.get("status") == "multiple")
        counts["in_scope_unmapped"] = sum(1 for r in in_rows
                                          if r.get("status") not in {"mapped", "multiple"})
        counts["reverse_edges"] = len(self.reverse)
        counts["table_sha256"] = self.table_sha256
        return {"counts": counts, "generated_at": _now()}

    def targets_for_unit(self, new_unit: str, family: str | None = None) -> list[str]:
        if family:
            out = self._targets.get((new_unit, family), [])
        else:
            out = self._targets_any.get(new_unit, ())
        return sorted(set(out))

    def sources_for_unit(self, old_unit: str) -> list[str]:
        return sorted(set(self._sources.get(old_unit, [])))

    def write(self, out_dir: str | Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_tsv(out_dir / TABLE_NAME, TABLE_COLUMNS, self.rows)
        write_tsv(out_dir / REVERSE_NAME, REVERSE_COLUMNS, self.reverse)
        unresolved = [r for r in self.rows
                      if r.get("status") not in {"mapped", "multiple"}]
        write_tsv(out_dir / UNRESOLVED_NAME, TABLE_COLUMNS, unresolved)
        (out_dir / SUMMARY_NAME).write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8")


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def load_projection(path: str | Path) -> Projection:
    path = Path(path)
    if path.is_dir():
        table = path / TABLE_NAME
        summary_path = path / SUMMARY_NAME
    else:
        table = path
        summary_path = path.with_name(SUMMARY_NAME)
    rows = read_tsv(table)
    reverse_path = table.with_name(REVERSE_NAME)
    reverse = read_tsv(reverse_path) if reverse_path.exists() else []
    meta = {}
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
    proj = Projection(rows, reverse, meta)
    if meta:
        proj.summary = meta
        proj.summary.setdefault("counts", {}).setdefault("table_sha256", proj.table_sha256)
    return proj


def _infer_family(row: Mapping[str, str], explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    typ = str(row.get("type") or "")
    if typ.startswith("F.") or typ == "A.2":
        return "ineff"
    return row.get("family") or None


def apply_hits(projection: Projection, in_path: str | Path, out_path: str | Path,
               family: str | None = None) -> dict[str, Any]:
    input_rows = read_tsv(in_path)
    columns = list(input_rows[0].keys()) if input_rows else ["unit", "type", "detector", "trace", "harness"]
    extra = ["original_unit", "projection_status", "projection_basis", "new_unit"]
    out_columns = columns + [c for c in extra if c not in columns]
    out_rows = []
    counts = collections.Counter()
    for row in input_rows:
        original = row.get("unit") or ""
        fam = _infer_family(row, family)
        targets = projection.targets_for_unit(original, fam)
        if not targets:
            out = dict(row)
            out.update({"original_unit": original, "projection_status": "unlabeled",
                        "projection_basis": "", "new_unit": original})
            out_rows.append(out)
            counts["unlabeled"] += 1
            continue
        for target in targets:
            out = dict(row)
            out["unit"] = target
            out.update({"original_unit": original,
                        "projection_status": "multiple" if len(targets) > 1 else "mapped",
                        "projection_basis": projection.by_uid.get(
                            _uid_for_unit(projection, target, fam), {}).get("mapping", ""),
                        "new_unit": ""})
            # Record the concrete target's source unit when the reverse table
            # has a single direct edge.
            rev = [r for r in projection.reverse
                   if r.get("old_unit") == target and r.get("family") == (fam or "")
                   and r.get("new_unit") == original]
            if rev:
                out["new_unit"] = original
            out_rows.append(out)
            counts["multiple" if len(targets) > 1 else "mapped"] += 1
    out_rows.sort(key=lambda r: (r.get("unit", ""), r.get("type", ""), r.get("trace", "")))
    write_tsv(out_path, out_columns, out_rows)
    return {"input": len(input_rows), "output": len(out_rows), "counts": dict(counts)}


def _uid_for_unit(projection: Projection, unit: str, family: str | None) -> str:
    if family:
        row = projection.by_unit_family.get((unit, family))
    else:
        row = projection.by_unit_any.get(unit)
    return row.get("uid", "") if row else ""


def _project_run_document(doc: Mapping[str, Any], projection: Projection,
                          family: str | None = None) -> dict[str, Any]:
    out = dict(doc)
    original_units = list(doc.get("units") or [])
    projected_units: list[str] = []
    unlabeled: list[str] = []
    skipped_events: list[str] = []
    for unit in original_units:
        targets = projection.targets_for_unit(str(unit), family)
        if targets:
            kinds = {r.get("new_unit_kind") for r in projection.reverse
                     if r.get("new_unit") == str(unit)}
            if kinds == {"event"}:
                # Event predictions belong to ineff_hits, not the AD unit row.
                skipped_events.append(str(unit))
                continue
            projected_units.extend(targets)
        else:
            projected_units.append(str(unit))
            unlabeled.append(str(unit))
    out["units"] = sorted(set(projected_units))
    old_in = doc.get("old") or {}
    old_out: dict[str, Any] = {}
    for unit, value in old_in.items():
        targets = projection.targets_for_unit(str(unit), family)
        if targets:
            for target in targets:
                old_out.setdefault(target, value)
        else:
            old_out.setdefault(str(unit), value)
            if str(unit) not in unlabeled:
                unlabeled.append(str(unit))
    out["old"] = old_out
    hits = []
    for hit in doc.get("ineff_hits") or []:
        original = str(hit.get("unit") or "")
        targets = projection.targets_for_unit(original, "ineff")
        if not targets:
            item = dict(hit)
            item["original_unit"] = original
            item["projection_status"] = "unlabeled"
            hits.append(item)
            continue
        for target in targets:
            item = dict(hit)
            item.update({"unit": target, "original_unit": original,
                         "projection_status": "multiple" if len(targets) > 1 else "mapped"})
            hits.append(item)
    if "ineff_hits" in doc:
        out["ineff_hits"] = sorted(hits, key=lambda h: (h.get("unit", ""), h.get("type", "")))
    out["new_units"] = original_units
    out["new_old"] = doc.get("old") or {}
    out["projection"] = {
        "schema": SCHEMA,
        "table_sha256_16": projection.table_sha256,
        "unlabeled_units": sorted(set(unlabeled)),
        "event_units_skipped": sorted(set(skipped_events)),
        "counts": {
            "units_in": len(original_units),
            "units_out": len(out["units"]),
            "old_in": len(old_in),
            "old_out": len(old_out),
        },
    }
    return out


def _read_run_document(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_run_document(path: Path, doc: Mapping[str, Any]):
    text = json.dumps(doc, ensure_ascii=False) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def apply_runs(projection: Projection, in_path: str | Path, out_dir: str | Path,
               family: str | None = None) -> dict[str, Any]:
    in_path = Path(in_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if in_path.is_dir():
        files = sorted(list(in_path.glob("*.json")) + list(in_path.glob("*.json.gz")))
    else:
        files = [in_path]
    counts = collections.Counter()
    for source in files:
        doc = _read_run_document(source)
        if not isinstance(doc, dict) or "trace" not in doc:
            continue
        projected = _project_run_document(doc, projection, family)
        target = out_dir / source.name
        _write_run_document(target, projected)
        counts["files"] += 1
        counts["units"] += len(doc.get("units") or [])
        counts["hits"] += len(doc.get("ineff_hits") or [])
    return dict(counts)


def _cmd_build(args: argparse.Namespace) -> int:
    projection = build_projection(args.index, args.old_zip, args.labels,
                                  args.manifest, out_dir=args.out)
    counts = projection.summary["counts"]
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    return 0


def _cmd_apply_hits(args: argparse.Namespace) -> int:
    projection = load_projection(args.table)
    result = apply_hits(projection, args.inp, args.out, family=args.family)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


def _cmd_apply_runs(args: argparse.Namespace) -> int:
    projection = load_projection(args.table)
    result = apply_runs(projection, args.inp, args.out, family=args.family)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    projection = load_projection(args.table)
    row = projection.by_uid.get(args.uid) or next(
        (r for r in projection.rows if r.get("unit") == args.uid
         and (args.family is None or r.get("family") == args.family)), None)
    if row is None:
        print("{}")
        return 2
    print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build/apply the RQ1 old-label to current-graph UID projection")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="build the auditable projection table")
    p.add_argument("--index", required=True)
    p.add_argument("--old-zip", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_build)
    p = sub.add_parser("apply-hits", help="project low-efficiency hit units before scoring")
    p.add_argument("--table", required=True)
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--family", default=None)
    p.set_defaults(func=_cmd_apply_hits)
    p = sub.add_parser("apply-runs", help="project AD run JSON units before scoring")
    p.add_argument("--table", required=True)
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--family", default=None)
    p.set_defaults(func=_cmd_apply_runs)
    p = sub.add_parser("show", help="show one unit's mapping")
    p.add_argument("--table", required=True)
    p.add_argument("--uid", required=True)
    p.add_argument("--family", default=None)
    p.set_defaults(func=_cmd_show)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
