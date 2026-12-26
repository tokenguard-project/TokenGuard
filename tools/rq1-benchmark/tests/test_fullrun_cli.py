import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullrun import build_execution_plan, read_jsonl, write_tsv


def test_write_and_read_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"b": 2}]


def test_write_tsv(tmp_path):
    path = tmp_path / "x.tsv"
    write_tsv(path, [{"a": "1", "b": "2"}], ["a", "b"])
    rows = list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))
    assert rows == [{"a": "1", "b": "2"}]


def test_execution_plan_surfaces_input_bytes_for_large_trace_split(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"index": {
        "K1": {"events": [[0, 10, 1], [10, 20, 2]], "call_map": [[0, 5, 1]],
               "metadata": [0, 7, 1], "events_path": str(tmp_path / "x" / "events.jsonl")},
        "K2": {"events": [[0, 3, 1]], "call_map": [], "metadata": [0, 2, 1],
               "events_path": str(tmp_path / "y" / "events.jsonl")},
    }}), encoding="utf-8")
    accepted_report = {
        "input_index": str(index),
        "ready_segments": [
            {"trace_id": "T1", "segment": "0", "index_key": "K1"},
            {"trace_id": "T2", "segment": "0", "index_key": "K2"},
        ],
        "blocked_segments": [],
    }
    plan = build_execution_plan(accepted_report)
    by_key = {row["index_key"]: row for row in plan["run_rows"]}
    assert by_key["K1"]["bytes"] == "42"
    assert by_key["K2"]["bytes"] == "5"


def test_execution_plan_deduplicates_trace_and_preserves_blockers(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"index": {
        "K1": {"events": [1, 2, 3], "call_map": [], "metadata": [], "events_path": str(tmp_path / "x" / "events.jsonl")},
        "K2": {"events": [1], "call_map": [], "metadata": [], "events_path": str(tmp_path / "y" / "events.jsonl")},
    }}), encoding="utf-8")
    accepted_report = {
        "input_index": str(index),
        "ready_segments": [
            {"trace_id": "T1", "segment": "0", "index_key": "K1"},
            {"trace_id": "T1", "segment": "1", "index_key": "K1"},
            {"trace_id": "T2", "segment": "0", "index_key": "K2"},
        ],
        "blocked_segments": [{"trace_id": "T3", "segment": "0", "status": "missing_source", "reason": "x"}],
    }
    plan = build_execution_plan(accepted_report)
    assert [row["index_key"] for row in plan["run_rows"]] == ["K1", "K2"]
    assert plan["run_rows"][0]["segment_rows"] == "2"
    assert plan["run_rows"][0]["events"] == "3"
    assert plan["blocked_rows"][0]["status"] == "missing_source"
    assert plan["totals"] == {"unique_traces": 2, "ready_segments": 3, "blocked_segments": 1}
