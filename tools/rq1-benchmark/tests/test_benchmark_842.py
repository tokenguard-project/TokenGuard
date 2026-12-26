# -*- coding: utf-8 -*-
"""Offline tests for the clean 842 / 11-harness / 13-subtype recompute tool.

Everything is synthetic and built in ``tmp_path``.  The mini corpus covers
multi-harness / multi-task / multi-subtype data, relative ``events_path``
resolution through ``--traces-dir``, byte-offset ``call_map.jsonl`` reads,
redundancy "原有"-part / positive-trace gating, adjudicated FPs and the
cross-table reconciliation invariants.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import compute_benchmark_842 as cb  # noqa: E402

MANIFEST_COLS = ["trace_id", "segment", "part", "harness", "in_ppt_1089",
                 "in_scope", "index_file", "index_key"]
LABEL_COLS = ["uid", "family", "trace_id", "segment", "unit", "calls", "part",
              "batch", "harness", "y", "how", "type", "type_old", "source",
              "version"]
UNIT_COLS = ["uid", "result", "detectors", "family", "type", "type_old",
             "trace_id", "segment", "unit", "part", "batch", "in_scope",
             "harness", "y", "how", "label_types", "pred_types", "masked",
             "miss_reason", "completion_state", "completion_source",
             "completion_stage", "unit_kind", "label_source_types",
             "label_display_types", "label_display_note", "pred_source_types",
             "pred_display_types", "ad_run_state", "ad_run_reason"]
META_COLS = ["trace_id", "segment", "session", "harness", "part",
             "in_ppt_1089", "task_big", "task_sub", "steps", "user_turns_orig",
             "raw_user", "user_turns_true", "model_family", "model_version",
             "tool_calls", "read_calls", "search_calls", "edit_calls",
             "exec_calls", "compactions", "subagent_calls", "is_after_compact",
             "is_subagent_trace", "dep_chain_max", "consume_edges",
             "retry_edges", "coaccess_edges", "tool_fail_cnt",
             "user_interrupt_cnt", "subagent_dispatch_cnt", "bg_complete_cnt",
             "has_pos", "pos_units_all", "pos_redundancy", "pos_intent",
             "pos_ineff", "triggered_subtypes"]
ADJ_COLS = ["uid", "trace_id", "segment", "unit", "harness", "pred_kind",
            "verdict", "subtype_if_pos", "user_quote_evidence",
            "action_evidence", "rationale"]

HARNESS = {
    "T1": "Claude Code",
    "T2": "Antigravity",
    "T3": "Copilot",
    "T4": "SpecStory (IDE not recorded)",
    "T5": "Codex",
}


def write_tsv(path: Path, cols: list[str], rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter=",", lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def manifest_row(trace: str, in_scope: str = "1") -> dict:
    return {"trace_id": trace, "segment": "0", "part": "原有",
            "harness": HARNESS[trace], "in_ppt_1089": "1",
            "in_scope": in_scope, "index_file": "indexes/ppt.json",
            "index_key": trace}


def label_row(trace: str, unit: str, family: str, type_: str, y: str = "1",
              part: str = "原有") -> dict:
    return {
        "uid": f"{family}:{trace}:0:{unit}", "family": family,
        "trace_id": trace, "segment": "0", "unit": unit, "calls": unit,
        "part": part, "batch": "", "harness": HARNESS[trace], "y": y,
        "how": "", "type": type_, "type_old": type_, "source": "test",
        "version": "v2",
    }


def unit_row(trace: str, unit: str, family: str, result: str,
             type_: str = "?(no hit)", pred: str = "", y: str = "0",
             part: str = "原有", label_types: str | None = None,
             unit_kind: str = "event", in_scope: str = "1") -> dict:
    return {
        "uid": f"{family}:{trace}:0:{unit}", "result": result, "detectors": "",
        "family": family, "type": type_, "type_old": type_,
        "trace_id": trace, "segment": "0", "unit": unit, "part": part,
        "batch": "", "in_scope": in_scope, "harness": HARNESS[trace],
        "y": y, "how": "",
        "label_types": type_ if label_types is None else label_types,
        "pred_types": pred, "masked": "", "miss_reason": "",
        "completion_state": "", "completion_source": "",
        "completion_stage": "", "unit_kind": unit_kind,
        "label_source_types": type_, "label_display_types": "",
        "label_display_note": "", "pred_source_types": pred,
        "pred_display_types": "", "ad_run_state": "", "ad_run_reason": "",
    }


def meta_row(trace: str, *, task_big: str, task_sub: str, steps: int,
             turns: int, model_family: str, model_version: str,
             tool_fail: int = 0) -> dict:
    return {
        "trace_id": trace, "segment": "0", "session": trace,
        "harness": HARNESS[trace], "part": "原有", "in_ppt_1089": "1",
        "task_big": task_big, "task_sub": task_sub, "steps": str(steps),
        "user_turns_orig": str(turns), "raw_user": str(turns),
        "user_turns_true": str(turns), "model_family": model_family,
        "model_version": model_version, "tool_calls": "0", "read_calls": "0",
        "search_calls": "0", "edit_calls": "0", "exec_calls": "0",
        "compactions": "0", "subagent_calls": "0", "is_after_compact": "0",
        "is_subagent_trace": "0", "dep_chain_max": "2", "consume_edges": "1",
        "retry_edges": "0", "coaccess_edges": "3",
        "tool_fail_cnt": str(tool_fail), "user_interrupt_cnt": "0",
        "subagent_dispatch_cnt": "0", "bg_complete_cnt": "0",
        "has_pos": "1", "pos_units_all": "0", "pos_redundancy": "0",
        "pos_intent": "0", "pos_ineff": "0", "triggered_subtypes": "",
    }


def adj_row(trace: str, unit: str, pred_kind: str, verdict: str) -> dict:
    return {
        "uid": f"intent:{trace}:0:{unit}", "trace_id": trace, "segment": "0",
        "unit": unit, "harness": HARNESS[trace], "pred_kind": pred_kind,
        "verdict": verdict, "subtype_if_pos": "",
        "user_quote_evidence": "", "action_evidence": "", "rationale": "",
    }


def write_call_map(trace_dir: Path, entries: list[tuple[str, str, str]]) -> list:
    """Write call_map.jsonl and return its ``(offset, size, seq)`` index."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "events.jsonl").write_text("{}\n", encoding="utf-8")
    locations = []
    path = trace_dir / "call_map.jsonl"
    with path.open("wb") as f:
        for seq, (call_id, operation, raw) in enumerate(entries, start=1):
            data = json.dumps(
                {"call_id": call_id, "operation": operation,
                 "tool_name_raw": raw},
                ensure_ascii=False,
            ).encode("utf-8")
            locations.append([f.tell(), len(data), seq])
            f.write(data + b"\n")
    return locations


# Operations are chosen so every bucket (读文件/搜索/写入/执行命令/其他工具/
# Agent 回复) receives at least one counted unit.
CALL_ENTRIES = {
    "T1": [("U1", "shell_command", "bash"), ("U2", "file_read", "read_file"),
           ("U9", "generic_tool", "replace"), ("U25", "file_read", "read_file"),
           ("U30", "file_read", "read_file")],
    "T2": [("U6", "search", "grep_search"), ("U12", "file_read", "read_file"),
           ("U22", "file_edit", "edit_file"),
           ("U24", "shell_command", "bash"), ("U26", "search", "grep_search"),
           ("U27", "shell_command", "bash")],
    "T3": [("U7", "file_edit", "edit_file"),
           ("U8", "generic_tool", "webfetch"),
           ("U14", "file_read", "read_file"),
           ("U15", "shell_command", "bash"),
           ("U21", "file_read", "read_file"),
           ("U23", "search", "grep_search"),
           ("U28", "file_edit", "edit_file")],
}


def build_corpus(tmp_path: Path) -> dict:
    """Build the synthetic 3-clean-trace corpus (plus one excluded trace)."""
    traces_dir = tmp_path / "traces"
    index = {"schema": "test", "index": {}}
    for trace, entries in CALL_ENTRIES.items():
        locations = write_call_map(traces_dir / trace, entries)
        index["index"][trace] = {
            "events_path": f"{trace}/events.jsonl", "call_map": locations,
        }
    index_path = tmp_path / "normalized-index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    manifest = write_tsv(tmp_path / "release" / "manifest.tsv", MANIFEST_COLS, [
        manifest_row("T1"), manifest_row("T2"), manifest_row("T3"),
        manifest_row("T4"), manifest_row("T5", in_scope="0"),
    ])

    labels = write_tsv(tmp_path / "release" / "labels.tsv", LABEL_COLS, [
        # Clean positives.
        label_row("T1", "U1", "redundancy", "C.1"),
        label_row("T1", "U2", "ineff", "F.1"),
        label_row("T1", "U3", "intent", "E.1"),
        label_row("T1", "U11", "intent", "E.2"),
        label_row("T2", "U6", "redundancy", "未注明"),
        label_row("T2", "U12", "redundancy", "C.2"),
        label_row("T3", "U7", "ineff", "F.2"),
        label_row("T3", "U8", "intent", "E.3"),
        label_row("T3", "U15", "ineff", "F.4"),
        # Pure A.2 / F.5 labels must be dropped from the 13-subtype schema.
        label_row("T2", "U4", "ineff", "A.2"),
        label_row("T2", "U5", "redundancy", "A.2"),
        # Excluded harness and out-of-scope trace.
        label_row("T4", "S1", "ineff", "F.1"),
        label_row("T5", "X1", "ineff", "F.1"),
        # Negative / x labels.
        label_row("T1", "U9", "ineff", "?(no hit)", y="0"),
        label_row("T3", "U14", "ineff", "F.1", y="x"),
    ])

    units = write_tsv(tmp_path / "score" / "units.tsv", UNIT_COLS, [
        # T1: Claude Code / 功能开发.
        unit_row("T1", "U1", "redundancy", "TP", "C.1", "C.1", y="1"),
        unit_row("T1", "U2", "ineff", "TP", "F.1", "F.1", y="1"),
        unit_row("T1", "U3", "intent", "TP", "E.1", "E.1", y="1",
                 unit_kind="reply"),
        unit_row("T1", "U9", "ineff", "FP", "?(no hit)", "F.2", y="0"),
        unit_row("T1", "U10", "ineff", "TN", unit_kind="reply"),
        unit_row("T1", "U11", "intent", "R3", "E.2", "", y="1",
                 unit_kind="reply"),
        unit_row("T1", "U16", "ineff", "EXCLUDED_A2", "A.2"),
        unit_row("T1", "U17", "ineff", "EXCLUDED_F5", "F.5"),
        unit_row("T1", "U18", "ineff", "F7", "F.7"),
        unit_row("T1", "U25", "ineff", "TN"),
        # T2: Antigravity / 缺陷修复.
        unit_row("T2", "U6", "redundancy", "TP", "未注明", "", y="1"),
        unit_row("T2", "U12", "redundancy", "FN", "C.2", "", y="1"),
        unit_row("T2", "U22", "redundancy", "FP", "?(no hit)", "D.1", y="0"),
        unit_row("T2", "U24", "redundancy", "TN", part="新增"),
        unit_row("T2", "U26", "ineff", "TN"),
        unit_row("T2", "U27", "redundancy", "TN"),
        # T3: GitHub Copilot / 文档撰写与编辑 (office).
        unit_row("T3", "U7", "ineff", "TP", "F.2", "F.2", y="1"),
        unit_row("T3", "U8", "intent", "FN", "E.3", "", y="1"),
        unit_row("T3", "U14", "ineff", "FP", "F.1", "F.1", y="x"),
        unit_row("T3", "U15", "ineff", "FN", "F.4", "F.1", y="1"),
        unit_row("T3", "U20", "redundancy", "TN", part="新增"),
        unit_row("T3", "U21", "redundancy", "TN"),
        unit_row("T3", "U23", "redundancy", "未判", part="新增"),
        unit_row("T3", "U28", "intent", "TN"),
        # Excluded harness / out-of-manifest rows are never scored.
        unit_row("T4", "S2", "ineff", "TN"),
        unit_row("T5", "X2", "ineff", "TN"),
    ])

    # Note: no metadata rows for T4/T5.  The pipeline must resolve the clean
    # scope from the units table, not from the metadata table.
    metadata = write_csv(tmp_path / "tables" / "trace_metadata_842.csv",
                         META_COLS, [
        meta_row("T1", task_big="代码类", task_sub="功能开发", steps=10,
                 turns=3, model_family="Claude",
                 model_version="claude-opus-5-5", tool_fail=1),
        meta_row("T2", task_big="代码类", task_sub="缺陷修复", steps=20,
                 turns=5, model_family="Gemini",
                 model_version="gemini-3.8-flash-high"),
        meta_row("T3", task_big="通用办公类", task_sub="文档撰写与编辑",
                 steps=30, turns=0, model_family="GPT",
                 model_version="gpt-6.1"),
    ])

    adjudication = write_tsv(
        tmp_path / "score" / "adjudication_73.tsv", ADJ_COLS, [
            adj_row("T1", "U30", "intent_beyond:v1", "GENUINE_FP"),
            adj_row("T2", "U31", "intent_violation:v1", "BORDERLINE_KEEP_FP"),
            adj_row("T3", "U32", "intent_reply_only:v1",
                    "TRUE_INTENT_POSITIVE_UNADJUDICATED"),
            adj_row("T4", "S3", "intent_beyond:v1", "GENUINE_FP"),
        ])

    return {
        "manifest": manifest, "labels": labels, "units": units,
        "metadata": metadata, "adjudication": adjudication,
        "index": index_path, "traces_dir": traces_dir,
    }


def run_cli(corpus: dict, tmp_path: Path, extra: list[str] | None = None) -> tuple[Path, Path]:
    out_json = tmp_path / "out" / "payload.json"
    out_tables = tmp_path / "out" / "tables"
    argv = [
        "--manifest", str(corpus["manifest"]),
        "--labels", str(corpus["labels"]),
        "--units", str(corpus["units"]),
        "--adjudication", str(corpus["adjudication"]),
        "--metadata", str(corpus["metadata"]),
        "--normalized-index", str(corpus["index"]),
        "--traces-dir", str(corpus["traces_dir"]),
        "--out-json", str(out_json),
        "--out-tables-dir", str(out_tables),
        "--allow-subset",
    ]
    if extra:
        argv.extend(extra)
    assert cb.main(argv) == 0
    return out_json, out_tables


# ---------------------------------------------------------------------------
# Schema hygiene.
# ---------------------------------------------------------------------------

def test_subtypes_13_rejects_a2_f5():
    assert cb.EXCLUDED_TYPES == {
        ("ineff", "A.2"), ("ineff", "F.5"), ("redundancy", "A.2"),
    }
    ids = [row[0] for row in cb.SUBTYPES_13]
    assert len(ids) == 13 and len(set(ids)) == 13
    assert all(row[4] not in ("A.2", "F.5") for row in cb.SUBTYPES_13)
    for family, code in cb.EXCLUDED_TYPES:
        with pytest.raises(ValueError, match="excluded"):
            cb.canonical_subtype(family, code)
    assert cb.canonical_subtype("ineff", "F.1") == "3.5"
    assert cb.canonical_subtype("redundancy", "C.1") == "1.3"
    with pytest.raises(ValueError, match="not one of the 13"):
        cb.canonical_subtype("ineff", "F.9")


def test_harness_schema_is_clean_11():
    assert len(cb.CLEAN_HARNESSES) == 11
    assert cb.HARNESS_COUNT == 11
    assert cb.canonical_harness("Copilot") == "GitHub Copilot"
    assert cb.canonical_harness("DSH") == "DeepSeek Harness"
    assert cb.canonical_harness("MiMo") == "MiMo Code"
    with pytest.raises(ValueError, match="excluded"):
        cb.canonical_harness("SpecStory (IDE not recorded)")
    with pytest.raises(ValueError, match="unknown harness"):
        cb.canonical_harness("SomeUnlistedIDE")


def test_split_clean_segments_filters_excluded_and_rejects_unknown():
    harness_by_seg = {
        ("T1", "0"): "Claude Code",
        ("T4", "0"): "SpecStory (IDE not recorded)",
    }
    clean, excluded = cb.split_clean_segments(
        {("T1", "0"), ("T4", "0")}, harness_by_seg,
    )
    assert clean == {("T1", "0")}
    assert excluded == {"SpecStory (IDE not recorded)": 1}

    with pytest.raises(ValueError, match="unknown harness"):
        cb.split_clean_segments({("T9", "0")}, {("T9", "0"): "Mystery IDE"})
    with pytest.raises(ValueError, match="no units row"):
        cb.split_clean_segments({("T9", "0")}, {})


# ---------------------------------------------------------------------------
# Small isolated helpers.
# ---------------------------------------------------------------------------

def test_adjudication_verdict_selection():
    rows = [
        {"trace_id": "T1", "segment": "0", "verdict": "GENUINE_FP"},
        {"trace_id": "T1", "segment": "0", "verdict": "BORDERLINE_KEEP_FP"},
        {"trace_id": "T2", "segment": "0",
         "verdict": "TRUE_INTENT_POSITIVE_UNADJUDICATED"},
        {"trace_id": "T9", "segment": "0", "verdict": "GENUINE_FP"},
    ]
    kept = cb.select_adjudicated_fps(rows, {("T1", "0"), ("T2", "0")})
    assert len(kept) == 2
    assert {r["verdict"] for r in kept} == {"GENUINE_FP", "BORDERLINE_KEEP_FP"}


def test_relative_events_path_resolution(tmp_path):
    assert cb.resolve_events_path("T1/events.jsonl", tmp_path) == \
        tmp_path / "T1" / "events.jsonl"
    abs_path = tmp_path / "abs" / "events.jsonl"
    assert cb.resolve_events_path(str(abs_path), None) == abs_path
    with pytest.raises(ValueError, match="traces-dir"):
        cb.resolve_events_path("T1/events.jsonl", None)


def test_unit_op_map_override(tmp_path):
    path = write_tsv(tmp_path / "unit-op-map.tsv",
                     ["unit", "operation", "tool_name_raw"],
                     [{"unit": "U1", "operation": "file_read",
                       "tool_name_raw": "read_file"}])
    mapping = cb.load_call_op_map(None, {"T1"}, None, path)
    assert mapping == {"U1": ("file_read", "read_file")}


def test_canonical_gate_rejects_subset(tmp_path):
    corpus = build_corpus(tmp_path)
    with pytest.raises(AssertionError, match="canonical 842 verification failed"):
        cb.compute_benchmark(
            corpus["manifest"], corpus["labels"], corpus["units"],
            corpus["adjudication"], corpus["metadata"], corpus["index"],
            corpus["traces_dir"], verify_canonical=True,
        )


# ---------------------------------------------------------------------------
# Full synthetic corpus.
# ---------------------------------------------------------------------------

@pytest.fixture
def payload(tmp_path):
    corpus = build_corpus(tmp_path)
    out_json, out_tables = run_cli(corpus, tmp_path)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["_tables_dir"] = str(out_tables)
    return data


def test_totals_and_clean_scope(payload):
    totals = payload["totals"]
    assert totals["traces"] == 3
    assert totals["steps"] == 60
    assert totals["code_traces"] == 2
    assert totals["office_traces"] == 1
    assert totals["pos_units_unique"] == 9
    assert totals["red_units"] == 3 and totals["red_traces"] == 2
    assert totals["int_units"] == 3 and totals["int_traces"] == 2
    assert totals["ine_units"] == 3 and totals["ine_traces"] == 2
    assert totals["cross_fam_overlap"] == 0
    assert totals["red_unann"] == 1
    assert totals["turns_valid"] == 2 and totals["turns_zero"] == 1
    assert totals["rq1_tp"] == 5
    assert totals["rq1_fp"] == 6
    assert totals["rq1_fn"] == 3
    assert totals["rq1_tn"] == 7
    assert totals["rq1_r3"] == 1
    assert totals["rq1_cross_sub_fp"] == 1
    assert totals["rq1_ineff_yx_fp"] == 1
    assert totals["rq1_fp_base"] == 4
    assert totals["rq1_fp_adjudicated_added"] == 2
    assert (totals["rq1_p"], totals["rq1_r"], totals["rq1_f1"]) == (
        45.45, 62.5, 52.63,
    )
    # The excluded harness is recognised and dropped, never scored.
    assert payload["excluded_harnesses"] == {"SpecStory (IDE not recorded)": 1}
    assert {h["harness"] for h in payload["p11_harnesses"]} == {
        "Claude Code", "Antigravity", "GitHub Copilot",
    }


def test_eval_scope_family_and_subtype_counts(payload):
    fam = {r["fam"]: r for r in payload["p8_fam"]}
    assert (fam["ineff"]["TP"], fam["ineff"]["FP"], fam["ineff"]["FN"]) == (2, 3, 1)
    assert (fam["redundancy"]["TP"], fam["redundancy"]["FP"],
            fam["redundancy"]["FN"]) == (2, 1, 1)
    assert (fam["intent"]["TP"], fam["intent"]["FP"], fam["intent"]["FN"]) == (1, 2, 1)
    assert fam["ineff"]["P"] == 40.0 and fam["ineff"]["F1"] == 50.0
    assert fam["redundancy"]["F1"] == 66.67
    assert fam["intent"]["F1"] == 40.0

    sub = {r["id"]: r for r in payload["p10_subtypes"]}
    assert (sub["1.3"]["TP"], sub["1.3"]["FP"], sub["1.3"]["FN"]) == (1, 0, 0)
    assert (sub["1.4"]["TP"], sub["1.4"]["FP"], sub["1.4"]["FN"]) == (0, 0, 1)
    assert (sub["1.5"]["TP"], sub["1.5"]["FP"], sub["1.5"]["FN"]) == (0, 1, 0)
    assert (sub["2.1"]["TP"], sub["2.1"]["FP"], sub["2.1"]["FN"]) == (1, 1, 0)
    assert (sub["2.2"]["TP"], sub["2.2"]["FP"], sub["2.2"]["FN"]) == (0, 1, 0)
    assert (sub["2.3"]["TP"], sub["2.3"]["FP"], sub["2.3"]["FN"]) == (0, 0, 1)
    assert (sub["3.1"]["TP"], sub["3.1"]["FP"], sub["3.1"]["FN"]) == (0, 0, 1)
    assert (sub["3.2"]["TP"], sub["3.2"]["FP"], sub["3.2"]["FN"]) == (1, 1, 0)
    assert (sub["3.5"]["TP"], sub["3.5"]["FP"], sub["3.5"]["FN"]) == (1, 1, 0)
    assert sub["1.5"]["fp_by_harness"] == {"Antigravity": 1}
    assert sub["3.2"]["fp_by_harness"] == {"Claude Code": 1}
    assert sub["2.1"]["fp_by_harness"] == {"Claude Code": 1}
    assert sub["3.1"]["fn_by_harness"] == {"GitHub Copilot": 1}


def test_op_buckets_from_byte_offset_call_map(payload):
    ops = {r["操作类型"]: r for r in payload["p9_ops"]}
    assert ops["执行命令"] == {
        "操作类型": "执行命令", "TP": 1, "FP": 1, "FN": 1, "TN": 2,
        "R3": 0, "P": 50.0, "R": 50.0, "F1": 50.0,
    }
    assert (ops["写入"]["TP"], ops["写入"]["FP"], ops["写入"]["FN"],
            ops["写入"]["TN"]) == (1, 2, 0, 1)
    assert (ops["读文件"]["TP"], ops["读文件"]["FP"], ops["读文件"]["FN"],
            ops["读文件"]["TN"]) == (1, 2, 1, 2)
    assert (ops["搜索"]["TP"], ops["搜索"]["TN"]) == (1, 1)
    assert (ops["其他工具"]["TP"], ops["其他工具"]["FP"],
            ops["其他工具"]["FN"]) == (0, 0, 1)
    # Replies without a call-map entry fall into "Agent 回复".
    assert (ops["Agent 回复"]["TP"], ops["Agent 回复"]["FP"],
            ops["Agent 回复"]["TN"], ops["Agent 回复"]["R3"]) == (1, 1, 1, 1)


def test_task_tables_and_reconciliation(payload):
    tasks = {r["任务类型"]: r for r in payload["p9_tasks"]}
    assert tasks["功能开发"]["trace数"] == 1
    assert (tasks["功能开发"]["TP"], tasks["功能开发"]["FP"],
            tasks["功能开发"]["FN"]) == (3, 2, 0)
    assert (tasks["缺陷修复"]["TP"], tasks["缺陷修复"]["FP"],
            tasks["缺陷修复"]["FN"]) == (1, 2, 1)
    assert (tasks["文档撰写与编辑"]["TP"], tasks["文档撰写与编辑"]["FP"],
            tasks["文档撰写与编辑"]["FN"]) == (1, 2, 2)
    assert (tasks["代码小计"]["TP"], tasks["代码小计"]["FP"],
            tasks["代码小计"]["FN"]) == (4, 4, 1)
    assert (tasks["办公小计"]["TP"], tasks["办公小计"]["FP"],
            tasks["办公小计"]["FN"]) == (1, 2, 2)
    assert (tasks["全部合计"]["TP"], tasks["全部合计"]["FP"],
            tasks["全部合计"]["FN"]) == (5, 6, 3)

    big = payload["p8_task_big"]
    assert (big["代码类"]["TP"], big["代码类"]["FP"], big["代码类"]["FN"]) == (4, 4, 1)
    assert (big["办公类"]["TP"], big["办公类"]["FP"], big["办公类"]["FN"]) == (1, 2, 2)
    assert (big["合计"]["TP"], big["合计"]["FP"], big["合计"]["FN"]) == (5, 6, 3)

    rec = payload["p10_reconciliation"]
    assert rec["tp_sum"] == 4 and rec["tp_gap"] == 1
    assert rec["fn_sum"] == 3 and rec["fn_gap"] == 0
    assert rec["fp_sum"] == 5 and rec["ineff_yx_fp"] == 1 and rec["fp_gap"] == 0
    assert rec["gap_detail"] == {"redundancy_TP": 1}


def test_harness_and_bucket_tables(payload):
    har = {r["harness"]: r for r in payload["p11_harnesses"]}
    assert (har["Claude Code"]["TP"], har["Claude Code"]["FP"],
            har["Claude Code"]["FN"]) == (3, 2, 0)
    assert (har["Antigravity"]["TP"], har["Antigravity"]["FP"],
            har["Antigravity"]["FN"]) == (1, 2, 1)
    assert (har["GitHub Copilot"]["TP"], har["GitHub Copilot"]["FP"],
            har["GitHub Copilot"]["FN"]) == (1, 2, 2)
    assert har["Claude Code"]["int_FP"] == 1
    assert har["Antigravity"]["int_FP"] == 1
    assert har["GitHub Copilot"]["int_FP"] == 0

    p12 = payload["p12_fp_buckets"]
    assert p12["bucket1_ineff"]["count"] == 3
    assert p12["bucket2_redundancy_11_12"]["count"] == 0
    assert p12["bucket3_redundancy_13_15_intent"]["count"] == 3
    assert p12["bucket_sum"] == 6
    assert p12["bucket3_redundancy_13_15_intent"]["intent_count"] == 2

    p14 = payload["p14_fn_buckets"]
    assert p14["bucket1_redundancy"]["count"] == 1
    assert p14["bucket2_intent"]["count"] == 1
    assert p14["bucket3_ineff"]["count"] == 1
    assert p14["bucket_sum"] == 3


def test_cross_table_invariants(payload):
    validation = payload["validation"]
    for key in [
        "all_passed", "trace_sums_consistent", "p4_units_match_dedup",
        "cross_table_tp_fp_fn_equal", "p8_task_big_matches_leaf",
        "p10_tp_reconciled", "p10_fn_reconciled", "p10_fp_reconciled",
        "p10_fp_plus_yx_equals_total", "p12_buckets_sum_to_fp",
        "p14_buckets_sum_to_fn", "p12_bucket_pct_sum_100",
        "p14_bucket_pct_sum_100", "excluded_harnesses_only_known",
    ]:
        assert validation[key] is True, key
    # The canonical gate is off for a subset; the report must say so.
    assert validation["canonical_all_passed"] is False

    totals = payload["totals"]

    def triple(rows):
        return tuple(sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))

    p8 = triple(payload["p8_fam"])
    ops = triple(payload["p9_ops"])
    har = triple(payload["p11_harnesses"])
    leaf = [r for r in payload["p9_tasks"]
            if r["任务类型"] not in ("代码小计", "办公小计", "全部合计")]
    tasks = triple(leaf)
    expected = (totals["rq1_tp"], totals["rq1_fp"], totals["rq1_fn"])
    assert p8 == expected
    assert ops == expected
    assert har == expected
    assert tasks == expected


def test_csv_exports(payload):
    tables_dir = Path(payload["_tables_dir"])
    names = ["p8_fam.csv", "p9_tasks.csv", "p9_ops.csv",
             "p10_subtypes.csv", "p11_harnesses.csv"]
    for name in names:
        assert (tables_dir / name).is_file()
    with (tables_dir / "p8_fam.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["fam"] for r in rows} == {"ineff", "redundancy", "intent"}
