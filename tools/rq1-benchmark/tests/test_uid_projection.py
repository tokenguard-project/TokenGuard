import csv
import hashlib
import json
import zipfile
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uid_projection as up


TRACE = "T1"
BASE = "B1"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_tsv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def event(eid, record, block, role="assistant", content="hello", kind="message",
          step=None, turn=None, text_start=None, text_end=None):
    ref = {"record_index": record, "block_index": block, "operator": "agent"}
    if step is not None:
        ref["step_index"] = step
    if turn is not None:
        ref["turn_index"] = turn
        ref["text_start"] = text_start
        ref["text_end"] = text_end
    return {
        "event_id": eid, "trace_id": TRACE, "order_key": [record or 0, block or 0, 0],
        "kind": kind, "role": role, "origin": "agent", "content": content,
        "call_id": None, "original_call_id": None, "tool_name_raw": None,
        "arguments_raw": None, "arguments": None, "argument_status": None,
        "status": None, "result_status": None, "source_ref": ref,
        "batch_id": None, "timestamp": None, "cwd": None, "visible_text": None,
    }


def call(cid, record, block, tool="Bash", args='{"command": "ls"}'):
    return {
        "trace_id": TRACE, "call_id": cid, "original_call_id": cid + "-orig",
        "message_index": record, "call_index": 0, "tool_name_raw": tool,
        "arguments_raw": args, "arguments": {"command": "ls"},
        "argument_status": "valid",
        "source_ref": {"path": "raw.jsonl", "record_index": record, "block_index": block},
        "batch_id": None, "request_complete": None, "source": "github", "subset": None,
        "channel": "Entire", "dialect": "entire-claude", "client": "claude",
        "cwd": None, "path_platform": None, "selected": True, "replayable": True,
        "trace_status": "complete",
    }


def make_case(tmp_path, label_rows=None, old_events=None, new_events=None,
              old_calls=None, new_calls=None, manifest_rows=None, old_index_name="indexes/ppt.json"):
    root = tmp_path / "case"
    new_root = root / "new" / TRACE
    new_root.mkdir(parents=True, exist_ok=True)
    new_events = new_events or [event(TRACE + "-e000009", 5, 0)]
    new_calls = new_calls if new_calls is not None else [call(TRACE + "-m0005c00", 5, 1)]
    write_jsonl(new_root / "events.jsonl", new_events)
    write_jsonl(new_root / "call_map.jsonl", new_calls)
    eb = (new_root / "events.jsonl").read_bytes()
    cb = (new_root / "call_map.jsonl").read_bytes()

    def slices(data):
        out, off = [], 0
        for i, line in enumerate(data.splitlines(keepends=True)):
            out.append([off, len(line), i])
            off += len(line)
        return out

    new_index = {
        "schema": "json-index/v1",
        "index": {
            TRACE: {
                "part": "pilot", "harness": "Claude Code", "root": TRACE,
                "source_kind": "local_exact", "events_path": str(new_root / "events.jsonl"),
                "events": slices(eb), "call_map": slices(cb),
                "metadata": [0, 1, 0], "raw_ref": str(new_root / "raw.jsonl"),
                "raw_sha256": "x", "dialect": "entire-claude",
                "status": "complete", "segments": 1,
            }
        },
        "files": {},
        "summary": {},
    }
    idx_path = root / "normalized-index.json"
    idx_path.write_text(json.dumps(new_index), encoding="utf-8")

    old_events = old_events or [event(TRACE + "-e000001", 5, 0)]
    old_calls = old_calls if old_calls is not None else [call(TRACE + "-m0005c00", 5, 1)]
    old_entry = {
        "part": "pilot", "events_path": f"records/{TRACE}/events.jsonl",
        "events": [], "call_map": [], "metadata": [0, 1, 0],
    }
    old_ev_b = b"".join((json.dumps(e, ensure_ascii=False) + "\n").encode("utf-8") for e in old_events)
    old_cm_b = b"".join((json.dumps(c, ensure_ascii=False) + "\n").encode("utf-8") for c in old_calls)
    off = 0
    for i, line in enumerate(old_ev_b.splitlines(keepends=True)):
        old_entry["events"].append([off, len(line), i]); off += len(line)
    off = 0
    for i, line in enumerate(old_cm_b.splitlines(keepends=True)):
        old_entry["call_map"].append([off, len(line), i]); off += len(line)
    old_idx = {"index": {TRACE: old_entry}}
    zip_path = root / "old.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr(old_index_name, json.dumps(old_idx))
        z.writestr(f"records/{TRACE}/events.jsonl", old_ev_b)
        z.writestr(f"records/{TRACE}/call_map.jsonl", old_cm_b)

    label_rows = label_rows or [
        {"uid": f"ineff:{TRACE}:0:{TRACE}-e000001", "family": "ineff", "trace_id": TRACE,
         "segment": "0", "unit": TRACE + "-e000001", "part": "pilot",
         "harness": "Claude Code", "y": "1", "type": "F.6"},
        {"uid": f"redundancy:{TRACE}:0:{TRACE}-m0005c00", "family": "redundancy",
         "trace_id": TRACE, "segment": "0", "unit": TRACE + "-m0005c00", "part": "pilot",
         "harness": "Claude Code", "y": "0", "type": ""},
        {"uid": f"redundancy:{TRACE}:0:model:{TRACE}:m0005", "family": "redundancy",
         "trace_id": TRACE, "segment": "0", "unit": f"model:{TRACE}:m0005", "part": "pilot",
         "harness": "Claude Code", "y": "0", "type": ""},
    ]
    for row in label_rows:
        row.setdefault("part", "pilot"); row.setdefault("harness", "Claude Code")
        row.setdefault("y", "0"); row.setdefault("type", "")
    labels_path = root / "labels.tsv"
    write_tsv(labels_path, ["uid", "family", "trace_id", "segment", "unit", "part", "harness", "y", "type"], label_rows)
    manifest_rows = manifest_rows or [
        {"trace_id": TRACE, "segment": "0", "part": "pilot", "harness": "Claude Code",
         "in_ppt_1089": "0", "in_scope": "1", "index_file": old_index_name,
         "index_key": TRACE},
    ]
    manifest_path = root / "manifest.tsv"
    write_tsv(manifest_path, ["trace_id", "segment", "part", "harness", "in_ppt_1089",
                              "in_scope", "index_file", "index_key"], manifest_rows)
    return idx_path, zip_path, labels_path, manifest_path


def test_event_maps_by_source_coordinates_not_event_number(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj = up.build_projection(idx, old_zip, labels, manifest)
    rows = {r["unit"]: r for r in proj.rows}
    row = rows[TRACE + "-e000001"]
    assert row["status"] == "mapped"
    assert row["mapping"] == "event_coord_content"
    assert row["new_unit"] == TRACE + "-e000009"
    assert row["decision"] == "unique"


def test_call_and_model_map_with_semantic_evidence(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj = up.build_projection(idx, old_zip, labels, manifest)
    rows = {r["unit"]: r for r in proj.rows}
    c = rows[TRACE + "-m0005c00"]
    assert c["status"] == "mapped" and c["mapping"] == "call_id_source"
    assert c["new_unit"] == TRACE + "-m0005c00"
    assert c["old_arguments_sha16"] == c["new_arguments_sha16"]
    m = rows[f"model:{TRACE}:m0005"]
    assert m["status"] == "mapped" and m["mapping"] == "model_message_index"
    assert m["new_unit"] == f"model:{TRACE}:m0005"


def test_label_y_and_type_do_not_affect_projection(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    first = up.build_projection(idx, old_zip, labels, manifest).table_sha256
    rows = list(csv.DictReader(open(labels, encoding="utf-8", newline=""), delimiter="\t"))
    for row in rows:
        row["y"] = "0" if row["y"] == "1" else "1"
        row["type"] = "F.4" if row["type"] != "F.4" else "F.1"
    write_tsv(labels, ["uid", "family", "trace_id", "segment", "unit", "part", "harness", "y", "type"], rows)
    second = up.build_projection(idx, old_zip, labels, manifest).table_sha256
    assert first == second


def test_multiple_candidates_are_marked_not_guessed(tmp_path):
    new_events = [event(TRACE + "-e000009", 5, 0), event(TRACE + "-e000010", 5, 0)]
    idx, old_zip, labels, manifest = make_case(tmp_path, new_events=new_events)
    proj = up.build_projection(idx, old_zip, labels, manifest)
    row = {r["unit"]: r for r in proj.rows}[TRACE + "-e000001"]
    assert row["status"] == "multiple"
    assert row["decision"] == "multiple"
    assert row["new_units"].split(",") == [TRACE + "-e000009", TRACE + "-e000010"]


def test_out_of_scope_and_no_key_are_ledgers_not_mapped(tmp_path):
    labels = [
        {"uid": f"ineff:{TRACE}:0:{TRACE}-e000001", "family": "ineff", "trace_id": TRACE,
         "segment": "0", "unit": TRACE + "-e000001", "part": "pilot", "harness": "Claude Code",
         "y": "1", "type": "F.6"},
        {"uid": "ineff:OUT:0:OUT-e000001", "family": "ineff", "trace_id": "OUT",
         "segment": "0", "unit": "OUT-e000001", "part": "pilot", "harness": "Claude Code",
         "y": "1", "type": "F.6"},
        {"uid": "ineff:NOKEY:0:NOKEY-m0001c00", "family": "ineff", "trace_id": "NOKEY",
         "segment": "0", "unit": "NOKEY-m0001c00", "part": "国产", "harness": "ZCode",
         "y": "0", "type": ""},
    ]
    manifest = [
        {"trace_id": TRACE, "segment": "0", "part": "pilot", "harness": "Claude Code",
         "in_ppt_1089": "0", "in_scope": "1", "index_file": "indexes/ppt.json", "index_key": TRACE},
        {"trace_id": "OUT", "segment": "0", "part": "pilot", "harness": "Claude Code",
         "in_ppt_1089": "0", "in_scope": "0", "index_file": "indexes/ppt.json", "index_key": "OUT"},
    ]
    idx, old_zip, labels_path, manifest_path = make_case(tmp_path, label_rows=labels, manifest_rows=manifest)
    proj = up.build_projection(idx, old_zip, labels_path, manifest_path)
    out = {r["uid"]: r for r in proj.rows}
    assert out["ineff:OUT:0:OUT-e000001"]["status"] == "out_of_scope"
    assert out["ineff:NOKEY:0:NOKEY-m0001c00"]["status"] == "no_key"
    assert out["ineff:OUT:0:OUT-e000001"]["new_unit"] == ""
    assert proj.summary["counts"]["by_scope"] == {"in": 1, "out": 1, "no_key": 1}


def test_apply_hits_expands_projection_and_keeps_unlabeled(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj = up.build_projection(idx, old_zip, labels, manifest, out_dir=tmp_path / "proj")
    hits = tmp_path / "hits.tsv"
    write_tsv(hits, ["unit", "type", "detector", "trace", "harness"], [
        {"unit": TRACE + "-e000009", "type": "F.6", "detector": "unverified_claim",
         "trace": TRACE, "harness": "Claude Code"},
        {"unit": TRACE + "-e999999", "type": "F.1", "detector": "overfetch",
         "trace": TRACE, "harness": "Claude Code"},
    ])
    out = tmp_path / "hits-projected.tsv"
    up.main(["apply-hits", "--table", str(tmp_path / "proj"), "--in", str(hits), "--out", str(out)])
    got = list(csv.DictReader(open(out, encoding="utf-8", newline=""), delimiter="\t"))
    assert got[0]["unit"] == TRACE + "-e000001"
    assert got[0]["original_unit"] == TRACE + "-e000009"
    assert got[0]["projection_status"] == "mapped"
    assert got[1]["unit"] == TRACE + "-e999999"
    assert got[1]["projection_status"] == "unlabeled"


def test_apply_runs_rewrites_units_and_old_without_losing_new_ids(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj_dir = tmp_path / "proj"
    up.build_projection(idx, old_zip, labels, manifest, out_dir=proj_dir)
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / (TRACE + ".json")).write_text(json.dumps({
        "trace": TRACE,
        "units": [TRACE + "-m0005c00", TRACE + "-e000009"],
        "old": {TRACE + "-m0005c00": [["detour", "node", "detour:v1", "idle_loop", "why"]]},
        "ineff_hits": [{"unit": TRACE + "-e000009", "type": "F.6",
                        "detector": "unverified_claim", "trace": TRACE, "harness": "H"}],
    }), encoding="utf-8")
    out = tmp_path / "runs-projected"
    up.main(["apply-runs", "--table", str(proj_dir), "--in", str(runs), "--out", str(out)])
    got = json.loads((out / (TRACE + ".json")).read_text(encoding="utf-8"))
    assert set(got["units"]) == {TRACE + "-m0005c00"}
    assert got["ineff_hits"][0]["unit"] == TRACE + "-e000001"
    assert got["ineff_hits"][0]["original_unit"] == TRACE + "-e000009"
    assert got["new_units"] == [TRACE + "-m0005c00", TRACE + "-e000009"]


def test_reverse_table_is_bidirectional(tmp_path):
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj_dir = tmp_path / "proj"
    up.build_projection(idx, old_zip, labels, manifest, out_dir=proj_dir)
    rev = up.load_projection(proj_dir)
    assert rev.targets_for_unit(TRACE + "-e000009", "ineff") == [TRACE + "-e000001"]
    assert rev.sources_for_unit(TRACE + "-e000001") == [TRACE + "-e000009"]


def test_apply_runs_reads_and_writes_gzip_shards(tmp_path):
    import gzip
    idx, old_zip, labels, manifest = make_case(tmp_path)
    proj_dir = tmp_path / "proj"
    up.build_projection(idx, old_zip, labels, manifest, out_dir=proj_dir)
    runs = tmp_path / "runs-gz"
    runs.mkdir()
    payload = {"trace": TRACE, "units": [TRACE + "-m0005c00"],
               "old": {}, "ineff_hits": [{"unit": TRACE + "-e000009", "type": "F.6",
                                          "detector": "unverified_claim", "trace": TRACE,
                                          "harness": "H"}]}
    with gzip.open(runs / (TRACE + ".json.gz"), "wt", encoding="utf-8") as f:
        f.write(json.dumps(payload))
    out = tmp_path / "runs-gz-projected"
    up.main(["apply-runs", "--table", str(proj_dir), "--in", str(runs), "--out", str(out)])
    with gzip.open(out / (TRACE + ".json.gz"), "rt", encoding="utf-8") as f:
        got = json.load(f)
    assert got["ineff_hits"][0]["unit"] == TRACE + "-e000001"
