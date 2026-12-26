import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullrun_core import (canonical_harness, inspect_release, part_group,
                          summarize_completion, validate_inputs_accepted)


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_release(root):
    release = root / "release"
    release.mkdir()
    write_tsv(release / "manifest.tsv", [
        {"trace_id": "T1", "segment": "0", "part": "原有", "harness": "Copilot CLI", "in_ppt_1089": "1", "in_scope": "1", "index_file": "indexes/ppt.json", "index_key": "K1"},
        {"trace_id": "T2", "segment": "0", "part": "pilot", "harness": "Cursor IDE", "in_ppt_1089": "1", "in_scope": "1", "index_file": "indexes/ppt.json", "index_key": "K2"},
        {"trace_id": "T3", "segment": "0", "part": "国产", "harness": "ZCode", "in_ppt_1089": "0", "in_scope": "1", "index_file": "indexes/domestic.json", "index_key": "K3"},
        {"trace_id": "T4", "segment": "0", "part": "找补", "harness": "Codex", "in_ppt_1089": "0", "in_scope": "0", "index_file": "", "index_key": ""},
    ], ["trace_id", "segment", "part", "harness", "in_ppt_1089", "in_scope", "index_file", "index_key"])
    write_tsv(release / "labels.tsv", [
        {"uid": "U1", "family": "ineff", "trace_id": "T1", "segment": "0", "unit": "m1", "calls": "", "part": "原有", "batch": "", "harness": "Copilot CLI", "y": "1", "how": "", "type": "F.1", "type_old": "", "source": "", "version": "v2"},
    ], ["uid", "family", "trace_id", "segment", "unit", "calls", "part", "batch", "harness", "y", "how", "type", "type_old", "source", "version"])
    return release


def accepted_json(release, index, segments):
    return {
        "schema_version": "inputs-accepted/v1",
        "release": {"manifest": str(release / "manifest.tsv"), "labels": str(release / "labels.tsv")},
        "input_index": {"path": str(index), "format": "json-index/v1"},
        "source_code": {"path": "CODE", "src_sha256": "abc123"},
        "segments": segments,
    }


def test_harness_and_part_canonicalization():
    assert canonical_harness("Copilot CLI") == "Copilot"
    assert canonical_harness("GitHub Copilot") == "Copilot"
    assert canonical_harness("Cursor IDE") == "Cursor"
    assert canonical_harness("Claude Code") == "Claude Code"
    assert part_group("pilot") == "八批"
    assert part_group("o3-pi") == "八批"
    assert part_group("原有") == "原有"
    assert part_group("国产") == "国产"


def test_release_inspection_counts_scope_and_families(tmp_path):
    release = make_release(tmp_path)
    info = inspect_release(release)
    assert info["manifest_rows"] == 4
    assert info["in_scope_segments"] == 3
    assert info["in_scope_trace_ids"] == 3
    assert info["label_rows"] == 1
    assert info["families"] == {"ineff": 1}
    assert len(info["manifest_sha256"]) == 64
    assert len(info["labels_sha256"]) == 64


def test_validate_inputs_accepted_covers_every_in_scope_segment(tmp_path):
    release = make_release(tmp_path)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"index": {}}), encoding="utf-8")
    accepted = tmp_path / "inputs-accepted.json"
    segments = [
        {"trace_id": "T1", "segment": "0", "status": "ready", "index_key": "K1", "input_fingerprint": "a"},
        {"trace_id": "T2", "segment": "0", "status": "ready", "index_key": "K2", "input_fingerprint": "b"},
        {"trace_id": "T3", "segment": "0", "status": "missing_source", "reason": "raw archive absent", "index_key": "K3"},
    ]
    accepted.write_text(json.dumps(accepted_json(release, index, segments)), encoding="utf-8")
    report = validate_inputs_accepted(accepted, release)
    assert report["ok"] is True
    assert report["coverage"]["in_scope_segments"] == 3
    assert report["coverage"]["ready"] == 2
    assert report["coverage"]["blocked"] == 1
    assert report["coverage"]["missing"] == 0
    assert report["can_run"] is True


def test_validate_inputs_accepted_rejects_undocumented_segment(tmp_path):
    release = make_release(tmp_path)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"index": {}}), encoding="utf-8")
    accepted = tmp_path / "inputs-accepted.json"
    accepted.write_text(json.dumps(accepted_json(release, index, [
        {"trace_id": "T1", "segment": "0", "status": "ready", "index_key": "K1"},
        {"trace_id": "T2", "segment": "0", "status": "ready", "index_key": "K2"},
    ])), encoding="utf-8")
    with pytest.raises(ValueError, match="undocumented in-scope segments"):
        validate_inputs_accepted(accepted, release)


def test_completion_summary_distinguishes_zero_hit_no_case_and_failures():
    rows = [
        {"trace_id": "T1", "segment": "0", "status": "done", "hits": "0", "units": "9"},
        {"trace_id": "T2", "segment": "0", "status": "done", "hits": "2", "units": "9"},
        {"trace_id": "T3", "segment": "0", "status": "no_case", "reason": "no_case", "uid": "U3"},
        {"trace_id": "T4", "segment": "0", "status": "parse_failed", "reason": "bad json", "uid": "U4"},
        {"trace_id": "T5", "segment": "0", "status": "missing_answer", "reason": "no result row", "uid": "U5"},
        {"trace_id": "T6", "segment": "0", "status": "failed", "reason": "runner error"},
    ]
    summary = summarize_completion(rows)
    assert summary["completed-zero-hit"] == 1
    assert summary["completed-with-hit"] == 1
    assert summary["no_case"] == 1
    assert summary["parse_failed"] == 1
    assert summary["missing_answer"] == 1
    assert summary["not_run"] == 1
    assert summary["uid_reason_rows"] == 3
