# -*- coding: utf-8 -*-
"""Export the 8-sheet formula-driven workbook for the 842-trace benchmark.

The workbook (``Benchmark与RQ1底表_842.xlsx``) is built on top of the clean
payload from :mod:`compute_benchmark_842`: every aggregate, count, P/R/F1,
per-100-step density, bucket share and audit rate is a plain (non-array)
Excel formula pointing at the two ``明细_*`` detail sheets.  Only medians and
quartiles are static, checked values.

Sheet order (exact):

1. ``明细_842条Trace``            53-column per-trace detail (data source)
2. ``明细_13小类与操作_底层``      13 subtypes, 6 operation buckets, 73 audits
3. ``00_口径说明与总览``           scope notes + core metrics
4. ``01_13小类GT与RQ1``            13 subtypes + family subtotals + dedup total
5. ``02_11类任务规模与RQ1``        11 task types + code/office/total subtotals
6. ``03_图结构与运行态``           graph/runtime summary + per-task dep medians
7. ``04_11款Harness构成与RQ1``     11 canonical harnesses + model blocks
8. ``05_6类操作与误漏报三桶``      operations, FP/FN buckets, audit FPR

No local absolute path is baked in: all inputs come from ``--data-dir`` or
explicit override flags, and the workbook goes to ``--out-xlsx``.

``--recalc`` recalculates through Windows Excel COM so that cached formula
values are populated for readers other than Excel itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Keep the sibling import working under ``python -I`` (isolated mode).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compute_benchmark_842 as cb  # noqa: E402

# Harness -> PPT behaviour cluster (informational column only).
HARNESS_CLUSTER = {
    "Antigravity": "自主命令行型", "Claude Code": "自主命令行型",
    "Codex": "沙箱批处理型", "Cursor": "IDE 局部改写型",
    "GitHub Copilot": "IDE 局部改写型", "DeepSeek Harness": "自主命令行型",
    "MiMo Code": "轻量对话型", "OpenCode": "自主命令行型",
    "Pi": "自主命令行型", "WorkBuddy": "自主命令行型", "ZCode": "自主命令行型",
}

DETAIL_SHEET = "明细_842条Trace"
OPS_SHEET = "明细_13小类与操作_底层"
OVERVIEW_SHEET = "00_口径说明与总览"
SUBTYPES_SHEET = "01_13小类GT与RQ1"
TASKS_SHEET = "02_11类任务规模与RQ1"
GRAPH_SHEET = "03_图结构与运行态"
HARNESS_SHEET = "04_11款Harness构成与RQ1"
OPS_BUCKETS_SHEET = "05_6类操作与误漏报三桶"

_COUNTED_RESULTS = ("TP", "FP", "FN", "TN", "R3", "未判", "遮罩", "x")
_RQ1_RESULTS = ("TP", "FP", "FN", "TN", "R3")
_FP_VERDICTS = frozenset({"GENUINE_FP", "BORDERLINE_KEEP_FP"})

_DETAIL_BASE_HEADERS = [
    "trace_id", "segment", "harness", "行为聚类", "task_big", "task_sub",
    "model_family", "model_version", "steps", "user_turns_true",
    "tool_fail_cnt", "user_interrupt_cnt", "is_after_compact",
    "is_subagent_trace", "subagent_dispatch_cnt", "bg_complete_cnt",
    "dep_chain_max", "consume_edges", "retry_edges", "coaccess_edges",
    "pos_units_all", "pos_redundancy", "pos_intent", "pos_ineff",
    "triggered_subtypes",
]
_DETAIL_FAMILY_HEADERS = [
    "ineff_tp", "ineff_fp", "ineff_fn",
    "red_tp", "red_fp", "red_fn",
    "int_tp", "int_fp_base", "int_fp_adj", "int_fn",
]
_DETAIL_RQ1_HEADERS = ["rq1_tp", "rq1_fp_total", "rq1_fn", "rq1_tn", "rq1_r3"]


# ---------------------------------------------------------------------------
# Shared Excel styling.
# ---------------------------------------------------------------------------

class _ExcelTheme:
    """Fonts / fills / borders plus the small styling helpers."""

    def __init__(self) -> None:
        self.hdr_fill = PatternFill("solid", fgColor="385723")
        self.sub_fill = PatternFill("solid", fgColor="E2EFDA")
        self.tot_fill = PatternFill("solid", fgColor="FFF2CC")
        self.zebra_fill = PatternFill("solid", fgColor="F7F9F5")
        self.white_fill = PatternFill("solid", fgColor="FFFFFF")
        self.hdr_font = Font(name="Microsoft YaHei", size=10, bold=True,
                             color="FFFFFF")
        self.body_font = Font(name="Microsoft YaHei", size=10, bold=False,
                              color="1F241E")
        self.bold_font = Font(name="Microsoft YaHei", size=10, bold=True,
                              color="1F241E")
        self.note_font = Font(name="Microsoft YaHei", size=9.5, italic=True,
                              color="4E544C")
        thin = Side(style="thin", color="D9D9D9")
        self.border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def set_hdr(self, ws, row: int, ncols: int) -> None:
        for col in range(1, ncols + 1):
            cell = ws.cell(row=row, column=col)
            cell.fill = self.hdr_fill
            cell.font = self.hdr_font
            cell.border = self.border
            cell.alignment = Alignment(horizontal="center", vertical="center",
                                       wrap_text=True)

    def style_row(self, ws, row: int, ncols: int, fill=None, font=None) -> None:
        for col in range(1, ncols + 1):
            cell = ws.cell(row=row, column=col)
            cell.font = font or self.body_font
            if fill is not None:
                cell.fill = fill
            cell.border = self.border

    def title(self, ws, text: str, sub: str | None = None) -> None:
        ws.cell(row=1, column=1, value=text).font = Font(
            name="Microsoft YaHei", size=14, bold=True, color="1F241E")
        if sub:
            ws.cell(row=2, column=1, value=sub).font = self.note_font

    def fmt(self, ws, row: int, cols, number_format: str) -> None:
        for col in cols:
            ws.cell(row=row, column=col).number_format = number_format

    def autofit(self, ws, freeze: str | None = None, maxw: int = 40) -> None:
        if freeze:
            ws.freeze_panes = freeze
        for column in ws.columns:
            width = 0
            for cell in column:
                value = "" if cell.value is None else str(cell.value)
                width = max(width, min(
                    sum(2 if ord(ch) > 127 else 1 for ch in value) + 2, maxw))
            ws.column_dimensions[get_column_letter(column[0].column)].width = \
                max(width, 8)


def _write_prf(ws, row: int, *, tp: str, fp: str, fn: str,
               p: str, r: str, f1: str) -> None:
    """Write Precision / Recall / F1 formulas for one row (percent scale)."""
    ws[f"{p}{row}"] = f"=IFERROR({tp}/({tp}+{fp}),0)"
    ws[f"{r}{row}"] = f"=IFERROR({tp}/({tp}+{fn}),0)"
    ws[f"{f1}{row}"] = f"=IFERROR(2*{p}{row}*{r}{row}/({p}{row}+{r}{row}),0)"


# ---------------------------------------------------------------------------
# Phase F: per-segment RQ1 detail (mirrors cb.eval_scope attribution).
# ---------------------------------------------------------------------------

def compute_seg_detail(paths: dict) -> dict:
    """Per-(trace_id, segment) RQ1 counters and audit attribution."""
    manifest = cb.load_manifest(paths["manifest"])
    positives = cb.load_positive_sets(paths["labels"], manifest)
    unit_rows = cb.load_units(paths["units"])
    harness_by_seg = cb.map_segment_harness(unit_rows)
    clean_segs, _excluded = cb.split_clean_segments(
        set(positives["by_seg_all"]), harness_by_seg)
    meta_by_key = cb.load_metadata(paths["metadata"], clean_segs)
    call_op_map = cb.load_call_op_map(
        paths["normalized_index"], {tid for tid, _ in clean_segs},
        paths["traces_dir"], paths["unit_op_map"],
    )
    adj_rows = cb.read_tsv(paths["adjudication"]) if paths["adjudication"] else []
    scope_keys = set(clean_segs)
    fp_adj = cb.select_adjudicated_fps(adj_rows, scope_keys)

    # Mirror eval_scope's skip rules exactly (redundancy gating included).
    red_pos_traces = {
        r["trace_id"] for r in unit_rows
        if (r["trace_id"], r["segment"]) in clean_segs
        and r["family"] == "redundancy" and r["result"] in ("TP", "FN")
    }
    seg = {key: Counter() for key in clean_segs}
    fam_seg = defaultdict(Counter)
    for r in unit_rows:
        key = (r["trace_id"], r["segment"])
        if key not in clean_segs:
            continue
        fam, res = r["family"], r["result"]
        if res in cb.EXCLUDED_RESULTS:
            continue
        if fam == "redundancy":
            if r["type"] == "A.2":
                continue
            if not (r["part"] == "原有" or r["trace_id"] in red_pos_traces
                    or res == "未判"):
                continue
        if res not in _COUNTED_RESULTS:
            continue
        counter = seg[key]
        counter[f"{fam}_{res}"] += 1
        counter["rq1_" + res] += 1 if res in _RQ1_RESULTS else 0
        fam_seg[(key, fam)][res] += 1
        if fam == "ineff" and res == "FN" and (r.get("pred_types") or "").strip():
            counter["ineff_FPX"] += 1
            fam_seg[(key, fam)]["FPX"] += 1

    adj_by_seg: Counter = Counter()
    adj_by_sub: Counter = Counter()
    adj_by_op: Counter = Counter()
    for ar in fp_adj:
        adj_by_seg[(ar["trace_id"], ar["segment"])] += 1
        try:
            adj_by_sub[cb.PRED_TO_SUB[ar["pred_kind"]]] += 1
        except KeyError:
            pass
        unit_kind = "reply" if ar["unit"].startswith("model:") else "tool"
        op, raw = call_op_map.get(ar["unit"], ("", ""))
        adj_by_op[cb.classify_op(op, raw, unit_kind)] += 1

    return {
        "clean_segs": clean_segs,
        "positives": positives,
        "meta_by_key": meta_by_key,
        "seg": seg,
        "fam_seg": fam_seg,
        "adj_rows": adj_rows,
        "fp_adj": fp_adj,
        "adj_by_seg": adj_by_seg,
        "adj_by_sub": adj_by_sub,
        "adj_by_op": adj_by_op,
        "scope_keys": scope_keys,
    }


# ---------------------------------------------------------------------------
# Sheet 1: 明细_842条Trace
# ---------------------------------------------------------------------------

def _detail_headers(sub_ids: list[str]) -> list[str]:
    return (
        _DETAIL_BASE_HEADERS
        + [f"sub_{sid}" for sid in sub_ids]
        + _DETAIL_FAMILY_HEADERS
        + _DETAIL_RQ1_HEADERS
    )


def _detail_row(key: tuple[str, str], detail: dict, sub_ids: list[str]) -> list:
    meta = detail["meta_by_key"][key]
    counter = detail["seg"][key]
    fam_seg = detail["fam_seg"]
    positives = detail["positives"]
    ine = fam_seg.get((key, "ineff"), Counter())
    red = fam_seg.get((key, "redundancy"), Counter())
    itr = fam_seg.get((key, "intent"), Counter())
    subs = positives["by_seg_sub"].get(key, {})
    harness = cb.canonical_harness(meta["harness"])

    row = [
        meta["trace_id"], int(meta["segment"]), harness,
        HARNESS_CLUSTER.get(harness, ""),
        meta["task_big"], meta["task_sub"],
        meta["model_family"], meta["model_version"],
        int(meta["steps"]), int(meta["user_turns_true"]),
        int(meta["tool_fail_cnt"]), int(meta["user_interrupt_cnt"]),
        int(meta["is_after_compact"]), int(meta["is_subagent_trace"]),
        int(meta["subagent_dispatch_cnt"]), int(meta["bg_complete_cnt"]),
        int(meta["dep_chain_max"]), int(meta["consume_edges"]),
        int(meta["retry_edges"]), int(meta["coaccess_edges"]),
        len(positives["by_seg_all"].get(key, set())),
        len(positives["by_seg_fam"][key].get("redundancy", set())),
        len(positives["by_seg_fam"][key].get("intent", set())),
        len(positives["by_seg_fam"][key].get("ineff", set())),
        ";".join(sorted(subs.keys())),
    ]
    row += [1 if sid in subs else 0 for sid in sub_ids]

    ine_fp = ine.get("FP", 0) + ine.get("FPX", 0)
    int_adj = detail["adj_by_seg"].get(key, 0)
    rq1_tp = sum(counter.get(f"{fam}_TP", 0)
                 for fam in ("ineff", "redundancy", "intent"))
    rq1_fn = sum(counter.get(f"{fam}_FN", 0)
                 for fam in ("ineff", "redundancy", "intent"))
    rq1_fp = ine_fp + red.get("FP", 0) + itr.get("FP", 0) + int_adj
    row += [
        ine.get("TP", 0), ine_fp, ine.get("FN", 0),
        red.get("TP", 0), red.get("FP", 0), red.get("FN", 0),
        itr.get("TP", 0), itr.get("FP", 0), int_adj, itr.get("FN", 0),
        rq1_tp, rq1_fp, rq1_fn,
        counter.get("rq1_TN", 0), counter.get("rq1_R3", 0),
    ]
    return row


def _build_detail_sheet(wb, detail: dict, theme) -> dict:
    ws = wb.active
    ws.title = DETAIL_SHEET
    sub_ids = [sid for sid, *_ in cb.SUBTYPES_13]
    headers = _detail_headers(sub_ids)
    ws.append(headers)
    theme.set_hdr(ws, 1, len(headers))

    sorted_segs = sorted(detail["clean_segs"], key=lambda k: (k[0], int(k[1])))
    for index, key in enumerate(sorted_segs, start=2):
        ws.append(_detail_row(key, detail, sub_ids))
        theme.style_row(ws, index, len(headers),
                        fill=(theme.zebra_fill if index % 2 == 0
                              else theme.white_fill))
        theme.fmt(ws, index, range(9, 25), "#,##0")
    theme.autofit(ws, freeze="A2", maxw=30)
    return {"H": {name: i + 1 for i, name in enumerate(headers)},
            "det_last": 1 + len(sorted_segs)}


# ---------------------------------------------------------------------------
# Sheet 2: 明细_13小类与操作_底层
# ---------------------------------------------------------------------------

def _build_ops_sheet(wb, payload: dict, detail: dict, theme, ref: dict) -> dict:
    ws = wb.create_sheet(OPS_SHEET)
    theme.title(
        ws, "明细：13 小类 GT 与 RQ1 底层计数 + 6 操作类型 + 73 条审计",
        "本表为公式汇总表的直接数据源；合计/小计行部分为公式。")
    colno = ref["H"]
    det1q = f"'{ref['det1']}'"
    det_last = ref["det_last"]

    def det_sums(col: str) -> str:
        letter = get_column_letter(colno[col])
        return f"{det1q}!{letter}2:{letter}{det_last}"

    # --- Table A: 13 subtypes ---------------------------------------------
    ws.cell(row=4, column=1,
            value="A. 13 小类（id/名称/大类/source_type/GT/RQ1）"
            ).font = theme.bold_font
    a_hdr = ["小类ID", "名称", "所属大类", "source_type", "GT_trace数",
             "GT_正例step数", "RQ1_TP", "RQ1_FP_基础", "审计追加FP",
             "RQ1_FP合计", "RQ1_FN", "Precision", "Recall", "F1"]
    for index, title in enumerate(a_hdr, start=1):
        ws.cell(row=5, column=index, value=title)
    theme.set_hdr(ws, 5, len(a_hdr))

    p10 = {row["id"]: row for row in payload["p10_subtypes"]}
    p3 = {row["id"]: row for row in payload["p3_subtypes"]}
    adj_by_sub = detail["adj_by_sub"]
    row = 6
    sub_first = row
    for sid, name, family_cn, _fam, src in cb.SUBTYPES_13:
        p10_row, p3_row = p10[sid], p3[sid]
        adj = adj_by_sub.get(sid, 0)
        fp_base = p10_row["FP"] - adj
        values = [sid, name, family_cn, src, p3_row["traces"],
                  p3_row["units"], p10_row["TP"], fp_base, adj, None,
                  p10_row["FN"], None, None, None]
        for index, value in enumerate(values, start=1):
            ws.cell(row=row, column=index, value=value)
        flag_col = get_column_letter(colno[f"sub_{sid}"])
        ws.cell(row=row, column=5,
                value=f"=SUM({det1q}!{flag_col}2:{flag_col}{det_last})")
        ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
        _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
                   p="L", r="M", f1="N")
        theme.fmt(ws, row, range(5, 15), "#,##0")
        theme.fmt(ws, row, (12, 13, 14), "0.00%")
        theme.style_row(ws, row, len(a_hdr),
                        fill=(theme.zebra_fill if (row - sub_first) % 2
                              else theme.white_fill))
        row += 1
    sub_last = row - 1

    # --- family subtotal rows (live formulas over the detail sheet) --------
    fam_first = row
    family_columns = {
        "redundancy": ("pos_redundancy", "red_tp", "red_fp", None, "red_fn"),
        "intent": ("pos_intent", "int_tp", "int_fp_base", "int_fp_adj",
                   "int_fn"),
        "ineff": ("pos_ineff", "ineff_tp", "ineff_fp", None, "ineff_fn"),
    }
    family_cn = {"redundancy": "冗余", "intent": "意图漂移", "ineff": "低效"}
    for fam in ("redundancy", "intent", "ineff"):
        pos_col, tp_col, fp_col, adj_col, fn_col = family_columns[fam]
        ws.cell(row=row, column=1, value=f"小计-{family_cn[fam]}")
        ws.cell(row=row, column=2, value=family_cn[fam])
        ws.cell(row=row, column=5,
                value=f'=COUNTIF({det_sums(pos_col)},">0")')
        ws.cell(row=row, column=6, value=f"=SUM({det_sums(pos_col)})")
        ws.cell(row=row, column=7, value=f"=SUM({det_sums(tp_col)})")
        ws.cell(row=row, column=8, value=f"=SUM({det_sums(fp_col)})")
        ws.cell(row=row, column=9,
                value=(f"=SUM({det_sums(adj_col)})" if adj_col else 0))
        ws.cell(row=row, column=11, value=f"=SUM({det_sums(fn_col)})")
        ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
        _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
                   p="L", r="M", f1="N")
        theme.fmt(ws, row, range(5, 15), "#,##0")
        theme.fmt(ws, row, (12, 13, 14), "0.00%")
        theme.style_row(ws, row, len(a_hdr), fill=theme.sub_fill,
                        font=theme.bold_font)
        row += 1
    fam_last = row - 1

    # --- dedup total row ---------------------------------------------------
    ws.cell(row=row, column=1, value="合计-去重")
    ws.cell(row=row, column=2, value="合计")
    units_col = get_column_letter(colno["pos_units_all"])
    ws.cell(row=row, column=5,
            value=f"=COUNTA({det1q}!A2:A{det_last})")
    ws.cell(row=row, column=6,
            value=f"=SUM({det1q}!{units_col}2:{units_col}{det_last})")
    for letter in "GHIK":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{fam_first}:{letter}{fam_last})")
    ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
    _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
               p="L", r="M", f1="N")
    theme.fmt(ws, row, range(5, 15), "#,##0")
    theme.fmt(ws, row, (12, 13, 14), "0.00%")
    theme.style_row(ws, row, len(a_hdr), fill=theme.tot_fill,
                    font=theme.bold_font)
    total_row = row
    row += 2

    # --- Table B: 6 operation types ---------------------------------------
    ws.cell(row=row, column=1,
            value="B. 6 类操作 RQ1（FP_合计=基础+审计追加）"
            ).font = theme.bold_font
    row += 1
    b_hdr = ["操作类型", "TP", "FP_基础", "审计追加FP", "FP_合计", "FN",
             "TN", "R3", "Precision", "Recall", "F1"]
    for index, title in enumerate(b_hdr, start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, len(b_hdr))
    op_first = row + 1
    for index, op_row in enumerate(payload["p9_ops"]):
        bucket = op_row["操作类型"]
        adj = detail["adj_by_op"].get(bucket, 0)
        fp_base = op_row["FP"] - adj
        r = op_first + index
        values = [bucket, op_row["TP"], fp_base, adj, None, op_row["FN"],
                  op_row["TN"], op_row["R3"], None, None, None]
        for col, value in enumerate(values, start=1):
            ws.cell(row=r, column=col, value=value)
        ws.cell(row=r, column=5, value=f"=C{r}+D{r}")
        _write_prf(ws, r, tp=f"B{r}", fp=f"E{r}", fn=f"F{r}",
                   p="I", r="J", f1="K")
        theme.fmt(ws, r, range(2, 9), "#,##0")
        theme.fmt(ws, r, (9, 10, 11), "0.00%")
        theme.style_row(ws, r, len(b_hdr),
                        fill=(theme.zebra_fill if (r - op_first) % 2
                              else theme.white_fill))
    op_last = op_first + len(payload["p9_ops"]) - 1
    row = op_last + 1

    # --- Table C: reconciliation notes ------------------------------------
    ws.cell(row=row, column=1, value="C. 口径说明与对账").font = theme.bold_font
    row += 1
    rec = payload["p10_reconciliation"]
    notes = [
        ("多标/未注明说明", "ineff FN 带预测按 FP 另计（cross_sub_fp）；"
         "y=x 低效 FP 计入 ineff_yx_fp；冗余 '未注明' 计入正例但不属 13 小类。"),
        ("ineff_yx_fp", rec.get("ineff_yx_fp", 0)),
        ("unattributed_gaps",
         json.dumps(rec.get("gap_detail", {}), ensure_ascii=False)),
        ("fp_sum_subtypes", rec.get("fp_sum")),
        ("fp_gap", rec.get("fp_gap")),
        ("fn_gap", rec.get("fn_gap")),
        ("tp_gap", rec.get("tp_gap")),
    ]
    for label, value in notes:
        ws.cell(row=row, column=1, value=label).font = theme.bold_font
        ws.cell(row=row, column=2, value=value)
        row += 1
    row += 1

    # --- Table D: adjudication detail + audit summary ---------------------
    ws.cell(row=row, column=1,
            value="D. adjudication_73 审计明细（73 行）").font = theme.bold_font
    row += 1
    d_hdr = ["uid", "trace_id", "segment", "unit", "pred_kind", "verdict",
             "在842范围内", "计入FP"]
    for index, title in enumerate(d_hdr, start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, len(d_hdr))
    adj_first = row + 1
    adj_rows = detail["adj_rows"]
    for ar in adj_rows:
        key = (ar["trace_id"], ar["segment"])
        in_scope = 1 if key in detail["scope_keys"] else 0
        is_fp = 1 if (in_scope and ar["verdict"] in _FP_VERDICTS) else 0
        values = [ar["uid"], ar["trace_id"], int(ar["segment"]), ar["unit"],
                  ar["pred_kind"], ar["verdict"], in_scope, is_fp]
        for index, value in enumerate(values, start=1):
            ws.cell(row=row + 1, column=index, value=value)
        row += 1
    adj_last = row

    row += 1
    ws.cell(row=row, column=1, value="审计汇总").font = theme.bold_font
    row += 1
    audit_first = row
    audit_labels = [
        "审计总行数", "范围内行数", "范围内GENUINE_FP",
        "范围内BORDERLINE_KEEP_FP",
        "范围内TRUE_INTENT_POSITIVE_UNADJUDICATED",
        "计入FP合计", "审计确认FP率(范围内)",
    ]
    if adj_rows:
        audit_rows = [
            (audit_labels[0], f"=COUNTA(B{adj_first}:B{adj_last})"),
            (audit_labels[1], f"=COUNTIF(G{adj_first}:G{adj_last},1)"),
            (audit_labels[2],
             f'=COUNTIFS(G{adj_first}:G{adj_last},1,'
             f'F{adj_first}:F{adj_last},"GENUINE_FP")'),
            (audit_labels[3],
             f'=COUNTIFS(G{adj_first}:G{adj_last},1,'
             f'F{adj_first}:F{adj_last},"BORDERLINE_KEEP_FP")'),
            (audit_labels[4],
             f'=COUNTIFS(G{adj_first}:G{adj_last},1,'
             f'F{adj_first}:F{adj_last},"TRUE_INTENT_POSITIVE_UNADJUDICATED")'),
            (audit_labels[5], f"=SUM(H{adj_first}:H{adj_last})"),
            (audit_labels[6],
             f"=IFERROR(SUM(H{adj_first}:H{adj_last})/"
             f"COUNTIF(G{adj_first}:G{adj_last},1),0)"),
        ]
    else:
        audit_rows = [(label, 0) for label in audit_labels]
    for label, value in audit_rows:
        ws.cell(row=row, column=1, value=label).font = theme.bold_font
        ws.cell(row=row, column=2, value=value)
        row += 1
    for audit_row in range(audit_first, row):
        ws.cell(row=audit_row, column=2).number_format = "#,##0"
    ws.cell(row=row - 1, column=2).number_format = "0.00%"

    theme.autofit(ws, freeze="A6", maxw=34)
    return {
        "det2": OPS_SHEET,
        "sub_first": sub_first, "sub_last": sub_last,
        "fam_first": fam_first, "fam_last": fam_last,
        "total_row": total_row, "op_first": op_first, "op_last": op_last,
        "adj_first": adj_first, "adj_last": adj_last,
        "audit_first": audit_first,
    }


# ---------------------------------------------------------------------------
# Sheet 3: 00_口径说明与总览
# ---------------------------------------------------------------------------

def _build_overview_sheet(wb, payload: dict, theme, ref: dict) -> None:
    ws = wb.create_sheet(OVERVIEW_SHEET)
    totals = payload["totals"]
    theme.title(
        ws,
        f"Benchmark 与 RQ1 底表 — {totals['traces']} 条 Trace / "
        f"{len(payload['p6_harnesses'])} 款 Harness / 13 小类",
        "所有汇总表的合计、计数、求和、P/R/F1、每百步密度、桶占比、73 条审计 "
        "FPR 均为指向 明细_* 底表的标准非数组公式；中位数/Q1/Q3 为经核对的静态值。")
    notes = [
        f"口径：clean {totals['traces']} = in_scope=1 且含有效正例的 "
        "(trace_id,segment)，已剔除 SpecStory（8 条）、A.2/F.5 排除小类、"
        "steps<5 零正例/范围外 trace。",
        f"RQ1 口径：TP/FP/FN/TN/R3 按 score/units.tsv 逐 unit 计；FP 含 base "
        f"{totals['rq1_fp_base']} + adjudication_73 审计追加 "
        f"{totals['rq1_fp_adjudicated_added']}（仅 intent，verdict∈GENUINE_FP/"
        "BORDERLINE_KEEP_FP 且在 842 范围内）。",
        f"ineff FN 带预测按 FP 另计（cross_sub_fp={totals['rq1_cross_sub_fp']}）；"
        f"y=x 低效 FP=ineff_yx_fp={totals['rq1_ineff_yx_fp']}；冗余 '未注明' "
        f"{totals['red_unann']} 条计入正例但不属 13 小类。",
        "数据源：release/ + score/ + tables/ + 01-Benchmark轨迹-v2-842.zip；"
        "复算：compute_benchmark_842.py --data-dir <stage> --traces-dir <解压目录>。",
    ]
    row = 4
    for note in notes:
        cell = ws.cell(row=row, column=1, value=note)
        cell.font = theme.note_font
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        row += 1
    row += 1
    ws.cell(row=row, column=1,
            value="核心指标（公式自 明细_842条Trace）").font = theme.bold_font
    row += 1
    for index, title in enumerate(["指标", "数值", "说明"], start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, 3)
    row += 1
    data_start = row

    det1q = f"'{ref['det1']}'"
    d1, last_row = 2, ref["det_last"]
    colno = ref["H"]

    def letter(name: str) -> str:
        return get_column_letter(colno[name])
    tp_ref = f"{det1q}!{letter('rq1_tp')}{d1}:{letter('rq1_tp')}{last_row}"
    fp_ref = (f"{det1q}!{letter('rq1_fp_total')}{d1}:"
              f"{letter('rq1_fp_total')}{last_row}")
    fn_ref = f"{det1q}!{letter('rq1_fn')}{d1}:{letter('rq1_fn')}{last_row}"
    tn_ref = f"{det1q}!{letter('rq1_tn')}{d1}:{letter('rq1_tn')}{last_row}"
    r3_ref = f"{det1q}!{letter('rq1_r3')}{d1}:{letter('rq1_r3')}{last_row}"

    metrics = [
        ("trace 数（段）", f"=COUNTA({det1q}!A{d1}:A{last_row})",
         "#,##0", ""),
        ("总步数 steps",
         f"=SUM({det1q}!{letter('steps')}{d1}:{letter('steps')}{last_row})",
         "#,##0", ""),
        ("代码类 trace",
         f'=COUNTIF({det1q}!{letter("task_big")}{d1}:'
         f'{letter("task_big")}{last_row},"代码类")', "#,##0", ""),
        ("办公类 trace",
         f'=COUNTIF({det1q}!{letter("task_big")}{d1}:'
         f'{letter("task_big")}{last_row},"通用办公类")', "#,##0", ""),
        ("steps 中位数", totals["steps_med"], "0.0", "静态核对值"),
        ("steps Q1", totals["steps_q1"], "0.0", "静态核对值"),
        ("steps Q3", totals["steps_q3"], "0.0", "静态核对值"),
        ("有效轮次 trace",
         f'=COUNTIF({det1q}!{letter("user_turns_true")}{d1}:'
         f'{letter("user_turns_true")}{last_row},">=1")',
         "#,##0", "user_turns_true>=1"),
        ("轮次中位数", totals["turns_med"], "0.0", "静态核对值"),
        ("GT 正例单元（去重）",
         f"=SUM({det1q}!{letter('pos_units_all')}{d1}:"
         f"{letter('pos_units_all')}{last_row})",
         "#,##0", f"pos_units_unique={totals['pos_units_unique']:,}"),
        ("RQ1 TP", f"=SUM({tp_ref})", "#,##0", ""),
        ("RQ1 FP（含审计）", f"=SUM({fp_ref})", "#,##0",
         f"base{totals['rq1_fp_base']}+audit"
         f"{totals['rq1_fp_adjudicated_added']}"),
        ("RQ1 FN", f"=SUM({fn_ref})", "#,##0", ""),
        ("RQ1 TN", f"=SUM({tn_ref})", "#,##0", ""),
        ("RQ1 R3", f"=SUM({r3_ref})", "#,##0", ""),
    ]
    tp_row = data_start + 10
    fp_row = data_start + 11
    fn_row = data_start + 12
    p_row = data_start + 15
    r_row = data_start + 16
    metrics += [
        ("Precision", f"=IFERROR(B{tp_row}/(B{tp_row}+B{fp_row}),0)",
         "0.00%", ""),
        ("Recall", f"=IFERROR(B{tp_row}/(B{tp_row}+B{fn_row}),0)",
         "0.00%", ""),
        ("F1", f"=IFERROR(2*B{p_row}*B{r_row}/(B{p_row}+B{r_row}),0)",
         "0.00%", ""),
    ]
    for name, value, number_format, note in metrics:
        ws.cell(row=row, column=1, value=name).font = theme.bold_font
        cell = ws.cell(row=row, column=2, value=value)
        cell.number_format = number_format
        ws.cell(row=row, column=3, value=note).font = theme.note_font
        row += 1
    theme.autofit(ws, freeze="A5", maxw=60)


# ---------------------------------------------------------------------------
# Sheet 4: 01_13小类GT与RQ1
# ---------------------------------------------------------------------------

def _build_subtypes_sheet(wb, payload: dict, theme, ref: dict) -> None:
    ws = wb.create_sheet(SUBTYPES_SHEET)
    theme.title(ws, "P3/P10 — 13 小类 GT 与 RQ1",
                "数值引用 明细_13小类与操作_底层 A 表；FP合计/P/R/F1 为公式。")
    hdr = ["小类ID", "名称", "所属大类", "source_type", "GT_trace数",
           "GT_正例step数", "RQ1_TP", "RQ1_FP基础", "审计追加FP",
           "RQ1_FP合计", "RQ1_FN", "Precision", "Recall", "F1"]
    for index, title in enumerate(hdr, start=1):
        ws.cell(row=4, column=index, value=title)
    theme.set_hdr(ws, 4, len(hdr))
    det2q = f"'{ref['det2']}'"

    row = 5
    sub_first = row
    for offset in range(ref["sub_first"], ref["sub_last"] + 1):
        for letter in "ABCDEFGHIJKLMN":
            ws.cell(row=row, column=ord(letter) - 64,
                    value=f"={det2q}!{letter}{offset}")
        ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
        _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
                   p="L", r="M", f1="N")
        theme.style_row(ws, row, len(hdr),
                        fill=(theme.zebra_fill if (row - sub_first) % 2
                              else theme.white_fill))
        theme.fmt(ws, row, range(5, 12), "#,##0")
        theme.fmt(ws, row, (12, 13, 14), "0.00%")
        row += 1
    fam_first = row
    for offset in range(ref["fam_first"], ref["fam_last"] + 1):
        for letter in "ABCDEFGHIJKLMN":
            ws.cell(row=row, column=ord(letter) - 64,
                    value=f"={det2q}!{letter}{offset}")
        ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
        _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
                   p="L", r="M", f1="N")
        theme.style_row(ws, row, len(hdr), fill=theme.sub_fill,
                        font=theme.bold_font)
        theme.fmt(ws, row, range(5, 12), "#,##0")
        theme.fmt(ws, row, (12, 13, 14), "0.00%")
        row += 1
    fam_last = row - 1

    # Row 21: simple sum of the 13 subtype rows.
    ws.cell(row=row, column=1,
            value="13小类简单加和(含重叠/未含未注明与yx)")
    for letter in "EFGHIK":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{sub_first}:{letter}{sub_first + 12})")
    ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
    _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
               p="L", r="M", f1="N")
    theme.style_row(ws, row, len(hdr), fill=theme.sub_fill,
                    font=theme.bold_font)
    theme.fmt(ws, row, range(5, 12), "#,##0")
    theme.fmt(ws, row, (12, 13, 14), "0.00%")
    row += 1

    # Row 22: dedup total (full-set scope).
    ws.cell(row=row, column=1, value="合计-去重(全集口径)")
    ws.cell(row=row, column=5,
            value=f"={det2q}!E{ref['total_row']}")
    ws.cell(row=row, column=6,
            value=f"={det2q}!F{ref['total_row']}")
    for letter in "GHIK":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{fam_first}:{letter}{fam_last})")
    ws.cell(row=row, column=10, value=f"=H{row}+I{row}")
    _write_prf(ws, row, tp=f"G{row}", fp=f"J{row}", fn=f"K{row}",
               p="L", r="M", f1="N")
    theme.style_row(ws, row, len(hdr), fill=theme.tot_fill,
                    font=theme.bold_font)
    theme.fmt(ws, row, range(5, 12), "#,##0")
    theme.fmt(ws, row, (12, 13, 14), "0.00%")
    theme.autofit(ws, freeze="A5", maxw=30)


# ---------------------------------------------------------------------------
# Sheet 5: 02_11类任务规模与RQ1
# ---------------------------------------------------------------------------

def _build_tasks_sheet(wb, payload: dict, theme, ref: dict) -> None:
    ws = wb.create_sheet(TASKS_SHEET)
    theme.title(
        ws, "P4/P9 — 11 类任务规模与 RQ1",
        "trace数/步数/正例/RQ1 均为对 明细_842条Trace 的 COUNTIFS/SUMIFS；"
        "中位数与分位数为静态核对值。")
    hdr = ["任务大类", "任务小类", "trace数", "总步数", "steps_med",
           "steps_q1", "steps_q3", "turns_n", "turns_med", "有效轮次trace",
           "冗余单元", "意图漂移单元", "低效单元", "正例合计",
           "冗余每百步", "意图每百步", "低效每百步", "正例每百步",
           "RQ1_TP", "RQ1_FP", "RQ1_FN", "RQ1_TN", "RQ1_R3",
           "Precision", "Recall", "F1"]
    for index, title in enumerate(hdr, start=1):
        ws.cell(row=4, column=index, value=title)
    theme.set_hdr(ws, 4, len(hdr))

    det1q = f"'{ref['det1']}'"
    d1, last = 2, ref["det_last"]
    colno = ref["H"]

    def rng(name: str) -> str:
        letter = get_column_letter(colno[name])
        return f"{det1q}!{letter}{d1}:{letter}{last}"

    def countifs(name: str, sub: str) -> str:
        return f'=COUNTIFS({rng("task_sub")},"{sub}",{rng(name)},">=1")'

    def sumifs(name: str, sub: str) -> str:
        return f'=SUMIFS({rng(name)},{rng("task_sub")},"{sub}")'

    p4map = {(d["任务大类"], d["任务小类"]): d for d in payload["p4_tasks"]}
    row = 5
    for big, sub in cb.TASK_ORDER:
        data = p4map[(big, sub)]
        ws.cell(row=row, column=1, value=big)
        ws.cell(row=row, column=2, value=sub)
        ws.cell(row=row, column=3,
                value=f'=COUNTIFS({rng("task_sub")},"{sub}")')
        ws.cell(row=row, column=4, value=sumifs("steps", sub))
        ws.cell(row=row, column=5, value=data["steps_med"])
        ws.cell(row=row, column=6, value=data["steps_q1"])
        ws.cell(row=row, column=7, value=data["steps_q3"])
        ws.cell(row=row, column=8, value=data["turns_n"])
        ws.cell(row=row, column=9, value=data["turns_med"])
        ws.cell(row=row, column=10,
                value=countifs("user_turns_true", sub))
        for col, name in ((11, "pos_redundancy"), (12, "pos_intent"),
                          (13, "pos_ineff"), (14, "pos_units_all")):
            ws.cell(row=row, column=col, value=sumifs(name, sub))
        for col, src in ((15, "K"), (16, "L"), (17, "M"), (18, "N")):
            ws.cell(row=row, column=col,
                    value=f"=IFERROR({src}{row}/D{row}*100,0)")
        for col, name in ((19, "rq1_tp"), (20, "rq1_fp_total"),
                          (21, "rq1_fn"), (22, "rq1_tn"), (23, "rq1_r3")):
            ws.cell(row=row, column=col, value=sumifs(name, sub))
        ws.cell(row=row, column=24,
                value=f"=IFERROR(S{row}/(S{row}+T{row}),0)")
        ws.cell(row=row, column=25,
                value=f"=IFERROR(S{row}/(S{row}+U{row}),0)")
        ws.cell(row=row, column=26,
                value=f"=IFERROR(2*X{row}*Y{row}/(X{row}+Y{row}),0)")
        theme.fmt(ws, row, list(range(3, 9)) + list(range(11, 24)), "#,##0")
        theme.fmt(ws, row, range(15, 19), "0.0")
        theme.fmt(ws, row, (24, 25, 26), "0.00%")
        theme.style_row(ws, row, len(hdr),
                        fill=(theme.zebra_fill if (row - 5) % 2
                              else theme.white_fill))
        row += 1
    last_data = row - 1

    subtotal_specs = [
        ("代码小计", "代码类", payload["p4_code_sub"]),
        ("办公小计", "通用办公类", payload["p4_off_sub"]),
        ("全部合计", None, payload["p4_total"]),
    ]
    for name, big, data in subtotal_specs:
        ws.cell(row=row, column=1, value="小计" if big else "合计")
        ws.cell(row=row, column=2, value=name)
        if big:
            ws.cell(row=row, column=3,
                    value=f'=COUNTIF({rng("task_big")},"{big}")')
            ws.cell(row=row, column=4,
                    value=f'=SUMIF({rng("task_big")},"{big}",'
                          f'{rng("steps")})')
            ws.cell(row=row, column=10,
                    value=f'=COUNTIFS({rng("task_big")},"{big}",'
                          f'{rng("user_turns_true")},">=1")')
            for col, pos_name in ((11, "pos_redundancy"),
                                  (12, "pos_intent"),
                                  (13, "pos_ineff"),
                                  (14, "pos_units_all")):
                ws.cell(row=row, column=col,
                        value=f'=SUMIF({rng("task_big")},"{big}",'
                              f'{rng(pos_name)})')
            leaf_rows = [rr for rr, (b, _) in enumerate(cb.TASK_ORDER, start=5)
                         if b == big]
            for col, src in ((19, "S"), (20, "T"), (21, "U"),
                             (22, "V"), (23, "W")):
                ws.cell(row=row, column=col,
                        value="=" + "+".join(f"{src}{rr}"
                                             for rr in leaf_rows))
        else:
            ws.cell(row=row, column=3, value=f"=SUM(C5:C{last_data})")
            ws.cell(row=row, column=4, value=f"=SUM(D5:D{last_data})")
            ws.cell(row=row, column=10, value=f"=SUM(J5:J{last_data})")
            for col, letter in ((11, "K"), (12, "L"), (13, "M"), (14, "N"),
                                (19, "S"), (20, "T"), (21, "U"), (22, "V"),
                                (23, "W")):
                ws.cell(row=row, column=col,
                        value=f"=SUM({letter}5:{letter}{last_data})")
        ws.cell(row=row, column=5, value=data["steps_med"])
        ws.cell(row=row, column=6, value=data["steps_q1"])
        ws.cell(row=row, column=7, value=data["steps_q3"])
        ws.cell(row=row, column=8, value=data["turns_n"])
        ws.cell(row=row, column=9, value=data["turns_med"])
        for col, src in ((15, "K"), (16, "L"), (17, "M"), (18, "N")):
            ws.cell(row=row, column=col,
                    value=f"=IFERROR({src}{row}/D{row}*100,0)")
        ws.cell(row=row, column=24,
                value=f"=IFERROR(S{row}/(S{row}+T{row}),0)")
        ws.cell(row=row, column=25,
                value=f"=IFERROR(S{row}/(S{row}+U{row}),0)")
        ws.cell(row=row, column=26,
                value=f"=IFERROR(2*X{row}*Y{row}/(X{row}+Y{row}),0)")
        theme.fmt(ws, row, list(range(3, 9)) + list(range(11, 24)), "#,##0")
        theme.fmt(ws, row, range(15, 19), "0.0")
        theme.fmt(ws, row, (24, 25, 26), "0.00%")
        theme.style_row(ws, row, len(hdr),
                        fill=theme.sub_fill if big else theme.tot_fill,
                        font=theme.bold_font)
        row += 1
    theme.autofit(ws, freeze="A5", maxw=26)


# ---------------------------------------------------------------------------
# Sheet 6: 03_图结构与运行态
# ---------------------------------------------------------------------------

def _build_graph_sheet(wb, payload: dict, theme, ref: dict) -> None:
    ws = wb.create_sheet(GRAPH_SHEET)
    theme.title(
        ws, "P5 — 图结构与运行态",
        "计数/占比为 COUNTIFS/SUMIFS 公式；dep/consume/coaccess/retry 中位数为"
        "静态核对值。")
    hdr = ["范围", "n_traces", "dep_chain_med", "consume_med", "coaccess_med",
           "retry_med", "fail_traces", "fail_pct", "fail_events",
           "compact_after_traces", "compact_after_pct", "interrupt_traces",
           "interrupt_pct", "interrupt_events", "dispatch_traces",
           "dispatch_pct", "dispatch_events", "subagent_traces",
           "bg_traces", "bg_pct", "bg_events"]
    for index, title in enumerate(hdr, start=1):
        ws.cell(row=4, column=index, value=title)
    theme.set_hdr(ws, 4, len(hdr))

    det1q = f"'{ref['det1']}'"
    d1, last = 2, ref["det_last"]
    colno = ref["H"]
    big_ref = f"{det1q}!{get_column_letter(colno['task_big'])}{d1}:" \
              f"{get_column_letter(colno['task_big'])}{last}"

    def col_rng(name: str) -> str:
        letter = get_column_letter(colno[name])
        return f"{det1q}!{letter}{d1}:{letter}{last}"

    def count(name: str, big: str | None, criteria: str) -> str:
        if big:
            return (f'=COUNTIFS({big_ref},"{big}",'
                    f'{col_rng(name)},{criteria})')
        return f"=COUNTIF({col_rng(name)},{criteria})"

    def total(name: str, big: str | None) -> str:
        if big:
            return f'=SUMIF({big_ref},"{big}",{col_rng(name)})'
        return f"=SUM({col_rng(name)})"

    p5 = payload["p5_summary"]
    row = 5
    for scope_name, big in (("ALL", None), ("代码类", "代码类"),
                            ("通用办公类", "通用办公类")):
        data = p5[scope_name]
        ws.cell(row=row, column=1, value=scope_name)
        if big:
            ws.cell(row=row, column=2, value=f'=COUNTIF({big_ref},"{big}")')
        else:
            ws.cell(row=row, column=2, value=f"=COUNTA({det1q}!A{d1}:A{last})")
        ws.cell(row=row, column=3, value=data["dep_chain_med"])
        ws.cell(row=row, column=4, value=data["consume_med"])
        ws.cell(row=row, column=5, value=data["coaccess_med"])
        ws.cell(row=row, column=6, value=data["retry_med"])
        ws.cell(row=row, column=7,
                value=count("tool_fail_cnt", big, '">0"'))
        ws.cell(row=row, column=9, value=total("tool_fail_cnt", big))
        ws.cell(row=row, column=10,
                value=count("is_after_compact", big, "1"))
        ws.cell(row=row, column=12,
                value=count("user_interrupt_cnt", big, '">0"'))
        ws.cell(row=row, column=14,
                value=total("user_interrupt_cnt", big))
        ws.cell(row=row, column=15,
                value=count("subagent_dispatch_cnt", big, '">0"'))
        ws.cell(row=row, column=17,
                value=total("subagent_dispatch_cnt", big))
        ws.cell(row=row, column=18,
                value=count("is_subagent_trace", big, "1"))
        ws.cell(row=row, column=19,
                value=count("bg_complete_cnt", big, '">0"'))
        ws.cell(row=row, column=21, value=total("bg_complete_cnt", big))
        ws.cell(row=row, column=8, value=f"=IFERROR(G{row}/B{row},0)")
        ws.cell(row=row, column=11, value=f"=IFERROR(J{row}/B{row},0)")
        ws.cell(row=row, column=13, value=f"=IFERROR(L{row}/B{row},0)")
        ws.cell(row=row, column=16, value=f"=IFERROR(O{row}/B{row},0)")
        ws.cell(row=row, column=20, value=f"=IFERROR(S{row}/B{row},0)")
        theme.fmt(ws, row, (2, 7, 9, 10, 12, 14, 15, 17, 18, 19, 21),
                  "#,##0")
        theme.fmt(ws, row, (3, 4, 5, 6), "0.0")
        theme.fmt(ws, row, (8, 11, 13, 16, 20), "0.0%")
        fill = theme.sub_fill if big else theme.tot_fill
        theme.style_row(ws, row, len(hdr), fill=fill,
                        font=theme.bold_font if big or scope_name == "ALL"
                        else None)
        row += 1

    row += 1
    ws.cell(row=row, column=1, value="分任务 dep_chain_max 中位数"
            ).font = theme.bold_font
    row += 1
    for index, title in enumerate(["任务大类", "任务小类", "trace数", "dep_med",
                                   "dep_q1", "dep_q3"], start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, 6)
    row += 1
    dep_first = row
    for data in payload["p5_task_deps"]:
        stats = cb.summary_stats([float(x) for x in data["dep_vals"]])
        ws.cell(row=row, column=1, value=data["任务大类"])
        ws.cell(row=row, column=2, value=data["任务小类"])
        ws.cell(row=row, column=3,
                value=f'=COUNTIFS({col_rng("task_sub")},'
                      f'"{data["任务小类"]}")')
        ws.cell(row=row, column=4, value=stats["median"])
        ws.cell(row=row, column=5, value=stats["q1"])
        ws.cell(row=row, column=6, value=stats["q3"])
        theme.fmt(ws, row, (4, 5, 6), "0.0")
        theme.style_row(ws, row, 6,
                        fill=(theme.zebra_fill if (row - dep_first) % 2
                              else theme.white_fill))
        row += 1
    theme.autofit(ws, freeze="A5", maxw=22)


# ---------------------------------------------------------------------------
# Sheet 7: 04_11款Harness构成与RQ1
# ---------------------------------------------------------------------------

def _build_harness_sheet(wb, payload: dict, detail: dict, theme,
                         ref: dict) -> None:
    ws = wb.create_sheet(HARNESS_SHEET)
    theme.title(
        ws, "P6/P11 — 11 款 Harness 构成与 RQ1",
        "trace/步数/正例/RQ1 均为 COUNTIFS/SUMIFS；触发小类数=13 个小类"
        "是否出现的非数组公式求和；模型旗舰行为静态核对值。")
    hdr = ["harness", "trace数", "总步数", "冗余单元", "意图漂移单元",
           "低效单元", "正例合计", "正例每百步", "冗余每百步",
           "意图每百步", "低效每百步", "触发小类数_out13",
           "RQ1_TP", "RQ1_FP", "RQ1_FN", "Precision", "Recall", "F1"]
    for index, title in enumerate(hdr, start=1):
        ws.cell(row=4, column=index, value=title)
    theme.set_hdr(ws, 4, len(hdr))

    det1q = f"'{ref['det1']}'"
    d1, last = 2, ref["det_last"]
    colno = ref["H"]
    harness_rng = (f"{det1q}!{get_column_letter(colno['harness'])}{d1}:"
                   f"{get_column_letter(colno['harness'])}{last}")

    def sumif(name: str, harness: str) -> str:
        letter = get_column_letter(colno[name])
        return (f'=SUMIF({harness_rng},"{harness}",'
                f'{det1q}!{letter}{d1}:{letter}{last})')

    def sumifs_rq1(name: str, harness: str) -> str:
        letter = get_column_letter(colno[name])
        return (f'=SUMIFS({det1q}!{letter}{d1}:{letter}{last},'
                f'{harness_rng},"{harness}")')

    sub_cols = [get_column_letter(colno[f"sub_{sid}"])
                for sid, *_ in cb.SUBTYPES_13]
    harnesses = sorted({
        cb.canonical_harness(meta["harness"])
        for meta in detail["meta_by_key"].values()
    })
    row = 5
    h_first = row
    for harness in harnesses:
        ws.cell(row=row, column=1, value=harness)
        ws.cell(row=row, column=2, value=f'=COUNTIF({harness_rng},"{harness}")')
        ws.cell(row=row, column=3, value=sumif("steps", harness))
        ws.cell(row=row, column=4, value=sumif("pos_redundancy", harness))
        ws.cell(row=row, column=5, value=sumif("pos_intent", harness))
        ws.cell(row=row, column=6, value=sumif("pos_ineff", harness))
        ws.cell(row=row, column=7, value=sumif("pos_units_all", harness))
        for col, src in ((8, "G"), (9, "D"), (10, "E"), (11, "F")):
            ws.cell(row=row, column=col,
                    value=f"=IFERROR({src}{row}/C{row}*100,0)")
        terms = [
            f'(COUNTIFS({harness_rng},"{harness}",'
            f'{det1q}!{col}{d1}:{col}{last},1)>0)'
            for col in sub_cols
        ]
        ws.cell(row=row, column=12, value="=" + "+".join(terms))
        ws.cell(row=row, column=13, value=sumifs_rq1("rq1_tp", harness))
        ws.cell(row=row, column=14, value=sumifs_rq1("rq1_fp_total", harness))
        ws.cell(row=row, column=15, value=sumifs_rq1("rq1_fn", harness))
        ws.cell(row=row, column=16, value=f"=IFERROR(M{row}/(M{row}+N{row}),0)")
        ws.cell(row=row, column=17, value=f"=IFERROR(M{row}/(M{row}+O{row}),0)")
        ws.cell(row=row, column=18,
                value=f"=IFERROR(2*P{row}*Q{row}/(P{row}+Q{row}),0)")
        theme.fmt(ws, row, (2, 3, 4, 5, 6, 7, 12, 13, 14, 15), "#,##0")
        theme.fmt(ws, row, range(8, 12), "0.00")
        theme.fmt(ws, row, (16, 17, 18), "0.00%")
        theme.style_row(ws, row, len(hdr),
                        fill=(theme.zebra_fill if (row - 5) % 2
                              else theme.white_fill))
        row += 1
    h_last = row - 1

    ws.cell(row=row, column=1, value="合计")
    for letter in "BCDEFG":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{h_first}:{letter}{h_last})")
    for col, src in ((8, "G"), (9, "D"), (10, "E"), (11, "F")):
        ws.cell(row=row, column=col,
                value=f"=IFERROR({src}{row}/C{row}*100,0)")
    ws.cell(row=row, column=12,
            value="=" + "+".join(
                f'(COUNTIF({det1q}!{col}{d1}:{col}{last},1)>0)'
                for col in sub_cols))
    for letter in "MNO":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{h_first}:{letter}{h_last})")
    ws.cell(row=row, column=16, value=f"=IFERROR(M{row}/(M{row}+N{row}),0)")
    ws.cell(row=row, column=17, value=f"=IFERROR(M{row}/(M{row}+O{row}),0)")
    ws.cell(row=row, column=18,
            value=f"=IFERROR(2*P{row}*Q{row}/(P{row}+Q{row}),0)")
    theme.fmt(ws, row, (2, 3, 4, 5, 6, 7, 12, 13, 14, 15), "#,##0")
    theme.fmt(ws, row, range(8, 12), "0.00")
    theme.fmt(ws, row, (16, 17, 18), "0.00%")
    theme.style_row(ws, row, len(hdr), fill=theme.tot_fill,
                    font=theme.bold_font)
    row += 1

    row += 1
    ws.cell(row=row, column=1, value="模型家族与最新旗舰（静态核对值）"
            ).font = theme.bold_font
    row += 1
    for index, title in enumerate(["类别", "名称", "trace数", "总步数",
                                   "总正例每百步", "触发小类数_out13"],
                                  start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, 6)
    row += 1
    model_first = row
    for data in payload["p6_models"]:
        ws.cell(row=row, column=1, value=data["类别"])
        ws.cell(row=row, column=2, value=data["名称"])
        ws.cell(row=row, column=3, value=data["trace数"])
        ws.cell(row=row, column=4, value=data["总步数"])
        ws.cell(row=row, column=5, value=data["总正例每百步"])
        ws.cell(row=row, column=6, value=data["触发小类数_out13"])
        theme.style_row(ws, row, 6,
                        fill=(theme.zebra_fill if (row - model_first) % 2
                              else theme.white_fill))
        row += 1
    theme.autofit(ws, freeze="A5", maxw=26)


# ---------------------------------------------------------------------------
# Sheet 8: 05_6类操作与误漏报三桶
# ---------------------------------------------------------------------------

def _build_ops_buckets_sheet(wb, payload: dict, detail: dict, theme,
                             ref: dict) -> None:
    ws = wb.create_sheet(OPS_BUCKETS_SHEET)
    theme.title(
        ws, "P9/P12/P14 — 6 类操作与误漏报三桶 + 73 条审计",
        "操作表引用 明细_13小类与操作_底层 B 表；三桶引用 A 表大类/小类行；"
        "审计 FPR 引用 D 表。")
    det2q = f"'{ref['det2']}'"

    # --- operation table ---------------------------------------------------
    ws.cell(row=4, column=1, value="6 类操作 RQ1").font = theme.bold_font
    hdr = ["操作类型", "TP", "FP基础", "审计追加FP", "FP合计", "FN", "TN",
           "R3", "Precision", "Recall", "F1"]
    for index, title in enumerate(hdr, start=1):
        ws.cell(row=5, column=index, value=title)
    theme.set_hdr(ws, 5, len(hdr))
    op_rows_first = 6
    row = op_rows_first
    for offset in range(ref["op_first"], ref["op_last"] + 1):
        ws.cell(row=row, column=1, value=f"={det2q}!A{offset}")
        for letter in "BCDEFGH":
            ws.cell(row=row, column=ord(letter) - 64,
                    value=f"={det2q}!{letter}{offset}")
        ws.cell(row=row, column=5, value=f"=C{row}+D{row}")
        _write_prf(ws, row, tp=f"B{row}", fp=f"E{row}", fn=f"F{row}",
                   p="I", r="J", f1="K")
        theme.style_row(ws, row, len(hdr),
                        fill=(theme.zebra_fill if (row - op_rows_first) % 2
                              else theme.white_fill))
        theme.fmt(ws, row, range(2, 9), "#,##0")
        theme.fmt(ws, row, (9, 10, 11), "0.00%")
        row += 1
    op_rows_last = row - 1

    ws.cell(row=row, column=1, value="合计")
    for letter in "BCDEFGH":
        ws.cell(row=row, column=ord(letter) - 64,
                value=f"=SUM({letter}{op_rows_first}:{letter}{op_rows_last})")
    ws.cell(row=row, column=5, value=f"=C{row}+D{row}")
    _write_prf(ws, row, tp=f"B{row}", fp=f"E{row}", fn=f"F{row}",
               p="I", r="J", f1="K")
    theme.fmt(ws, row, range(2, 9), "#,##0")
    theme.fmt(ws, row, (9, 10, 11), "0.00%")
    theme.style_row(ws, row, len(hdr), fill=theme.tot_fill,
                    font=theme.bold_font)
    row += 1

    # --- FP three buckets ---------------------------------------------------
    row += 1
    ws.cell(row=row, column=1, value="FP 三桶").font = theme.bold_font
    row += 1
    for index, title in enumerate(["桶", "计数", "占比", "说明"], start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, 4)
    row += 1
    fp_total_ref = f"{det2q}!J{ref['total_row']}"
    ineff_fam = ref["fam_last"]
    intent_fam = ref["fam_last"] - 1
    red_fam = ref["fam_last"] - 2

    def srow(offset: int) -> int:
        return ref["sub_first"] + offset

    fp_buckets = [
        ("bucket1_低效大类FP合计", f"={det2q}!J{ineff_fam}",
         "含 cross_sub_fp 与 ineff_yx_fp"),
        ("bucket2_冗余1.1+1.2",
         f"={det2q}!J{srow(0)}+{det2q}!J{srow(1)}",
         "重复执行+写入没变化"),
        ("bucket3_冗余1.3-1.5+意图2.1-2.3",
         f"={det2q}!J{srow(2)}+{det2q}!J{srow(3)}+"
         f"{det2q}!J{srow(4)}+{det2q}!J{srow(5)}+"
         f"{det2q}!J{srow(6)}+{det2q}!J{srow(7)}",
         "失败重试+前提失效+产出未用 + 意图漂移3类"),
    ]
    fp_first = row
    for index, (name, formula, note) in enumerate(fp_buckets):
        ws.cell(row=row, column=1, value=name)
        ws.cell(row=row, column=2, value=formula)
        ws.cell(row=row, column=3,
                value=f"=IFERROR(B{row}/{fp_total_ref},0)")
        ws.cell(row=row, column=4, value=note).font = theme.note_font
        theme.fmt(ws, row, (2,), "#,##0")
        theme.fmt(ws, row, (3,), "0.0%")
        theme.style_row(ws, row, 4,
                        fill=(theme.zebra_fill if index % 2
                              else theme.white_fill))
        row += 1
    ws.cell(row=row, column=1, value="FP合计校验").font = theme.bold_font
    ws.cell(row=row, column=2, value=f"=SUM(B{fp_first}:B{fp_first + 2})")
    ws.cell(row=row, column=3,
            value=f"=IFERROR(B{row}/{fp_total_ref},0)")
    ws.cell(row=row, column=4,
            value=f"应={payload['totals']['rq1_fp']}").font = theme.note_font
    theme.fmt(ws, row, (2,), "#,##0")
    theme.fmt(ws, row, (3,), "0.0%")
    theme.style_row(ws, row, 4, fill=theme.tot_fill, font=theme.bold_font)
    row += 2

    # --- FN three buckets ---------------------------------------------------
    ws.cell(row=row, column=1, value="FN 三桶").font = theme.bold_font
    row += 1
    for index, title in enumerate(["桶", "计数", "占比", "说明"], start=1):
        ws.cell(row=row, column=index, value=title)
    theme.set_hdr(ws, row, 4)
    row += 1
    fn_total_ref = f"{det2q}!K{ref['total_row']}"
    fn_buckets = [
        ("bucket1_冗余FN", f"={det2q}!K{red_fam}", "冗余大类 FN 合计"),
        ("bucket2_意图FN", f"={det2q}!K{intent_fam}", "意图漂移 FN 合计"),
        ("bucket3_低效FN", f"={det2q}!K{ineff_fam}", "低效 FN 合计"),
    ]
    fn_first = row
    for index, (name, formula, note) in enumerate(fn_buckets):
        ws.cell(row=row, column=1, value=name)
        ws.cell(row=row, column=2, value=formula)
        ws.cell(row=row, column=3,
                value=f"=IFERROR(B{row}/{fn_total_ref},0)")
        ws.cell(row=row, column=4, value=note).font = theme.note_font
        theme.fmt(ws, row, (2,), "#,##0")
        theme.fmt(ws, row, (3,), "0.0%")
        theme.style_row(ws, row, 4,
                        fill=(theme.zebra_fill if index % 2
                              else theme.white_fill))
        row += 1
    ws.cell(row=row, column=1, value="FN合计校验").font = theme.bold_font
    ws.cell(row=row, column=2, value=f"=SUM(B{fn_first}:B{fn_first + 2})")
    ws.cell(row=row, column=3,
            value=f"=IFERROR(B{row}/{fn_total_ref},0)")
    ws.cell(row=row, column=4,
            value=f"应={payload['totals']['rq1_fn']}").font = theme.note_font
    theme.fmt(ws, row, (2,), "#,##0")
    theme.fmt(ws, row, (3,), "0.0%")
    theme.style_row(ws, row, 4, fill=theme.tot_fill, font=theme.bold_font)
    row += 2

    # --- audit FPR block ----------------------------------------------------
    ws.cell(row=row, column=1, value="73 条审计 FPR").font = theme.bold_font
    row += 1
    audit_first = ref["audit_first"]
    audit_labels = [
        "审计总行数", "范围内行数", "计入FP合计", "审计确认FP率",
        "GENUINE_FP(范围内)", "BORDERLINE_KEEP_FP(范围内)",
        "TRUE_INTENT_POSITIVE_UNADJUDICATED(范围内)",
    ]
    if detail["adj_rows"]:
        adj_first, adj_last = ref["adj_first"], ref["adj_last"]
        arows = [
            (audit_labels[0], f"={det2q}!B{audit_first}"),
            (audit_labels[1], f"={det2q}!B{audit_first + 1}"),
            (audit_labels[2], f"={det2q}!B{audit_first + 5}"),
            (audit_labels[3], f"={det2q}!B{audit_first + 6}"),
            (audit_labels[4],
             f"=COUNTIFS({det2q}!G{adj_first}:G{adj_last},1,"
             f'{det2q}!F{adj_first}:F{adj_last},"GENUINE_FP")'),
            (audit_labels[5],
             f"=COUNTIFS({det2q}!G{adj_first}:G{adj_last},1,"
             f'{det2q}!F{adj_first}:F{adj_last},"BORDERLINE_KEEP_FP")'),
            (audit_labels[6],
             f"=COUNTIFS({det2q}!G{adj_first}:G{adj_last},1,"
             f'{det2q}!F{adj_first}:F{adj_last},'
             '"TRUE_INTENT_POSITIVE_UNADJUDICATED")'),
        ]
    else:
        arows = [(label, 0) for label in audit_labels]
    for label, value in arows:
        ws.cell(row=row, column=1, value=label).font = theme.bold_font
        cell = ws.cell(row=row, column=2, value=value)
        cell.number_format = ("0.00%" if label == "审计确认FP率" else "#,##0")
        row += 1
    theme.autofit(ws, freeze="A5", maxw=40)


# ---------------------------------------------------------------------------
# Workbook assembly.
# ---------------------------------------------------------------------------

def build_workbook(payload: dict, detail: dict, out_xlsx: Path) -> Path:
    """Write the 8-sheet formula workbook and return its path."""
    theme = _ExcelTheme()
    wb = Workbook()
    ref: dict = {"det1": DETAIL_SHEET}

    ref.update(_build_detail_sheet(wb, detail, theme))
    ref.update(_build_ops_sheet(wb, payload, detail, theme, ref))
    _build_overview_sheet(wb, payload, theme, ref)
    _build_subtypes_sheet(wb, payload, theme, ref)
    _build_tasks_sheet(wb, payload, theme, ref)
    _build_graph_sheet(wb, payload, theme, ref)
    _build_harness_sheet(wb, payload, detail, theme, ref)
    _build_ops_buckets_sheet(wb, payload, detail, theme, ref)

    out_xlsx = Path(out_xlsx)
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    return out_xlsx


# ---------------------------------------------------------------------------
# Excel COM recalculation.
# ---------------------------------------------------------------------------

def recalc_excel(path: Path) -> None:
    """Recalculate and save ``path`` through Windows Excel COM."""
    try:
        import win32com.client
    except ImportError:
        raise RuntimeError(
            "Excel COM recalculation requires pywin32 and Microsoft Excel "
            "on Windows") from None
    excel = win32com.client.DispatchEx("Excel.Application")
    excel.Visible = False
    excel.DisplayAlerts = False
    try:
        workbook = excel.Workbooks.Open(str(path))
        excel.CalculateFullRebuild()
        workbook.Save()
        workbook.Close(False)
    finally:
        excel.Quit()


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the shared benchmark flags plus the workbook-only flags."""
    extra_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra_parser.add_argument("--out-xlsx", required=True,
                              help="output workbook path")
    extra_parser.add_argument(
        "--recalc", action=argparse.BooleanOptionalAction, default=False,
        help="recalculate formulas through Windows Excel COM")
    extra, rest = extra_parser.parse_known_args(argv)
    args = cb.parse_args(rest)
    args.out_xlsx = Path(extra.out_xlsx)
    args.recalc = extra.recalc
    return args


def resolve_inputs(args: argparse.Namespace) -> dict:
    """Resolve inputs, with the staged-bundle unit-op-map fallback."""
    paths = cb.resolve_inputs(args)
    root = Path(args.data_dir) if args.data_dir else None
    unit_op_map = root / "tables" / "unit_operation_map_842.tsv" \
        if root is not None else None
    if (
        unit_op_map is not None
        and unit_op_map.is_file()
        and args.traces_dir is None
        and paths["traces_dir"] is None
        and args.unit_op_map is None
        and args.normalized_index is None
    ):
        paths["unit_op_map"] = unit_op_map
        paths["normalized_index"] = None
    return paths


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = resolve_inputs(args)
    if paths["verify"] and paths["adjudication"] is None:
        raise SystemExit("canonical verification needs --adjudication")
    if (paths["verify"] and paths["normalized_index"] is None
            and paths["unit_op_map"] is None):
        raise SystemExit("canonical verification needs --normalized-index")

    payload = cb.compute_benchmark(
        paths["manifest"], paths["labels"], paths["units"],
        paths["adjudication"], paths["metadata"], paths["normalized_index"],
        paths["traces_dir"], paths["unit_op_map"],
        verify_canonical=paths["verify"],
    )
    detail = compute_seg_detail(paths)
    build_workbook(payload, detail, args.out_xlsx)

    if paths["out_json"]:
        import json

        paths["out_json"].parent.mkdir(parents=True, exist_ok=True)
        paths["out_json"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.recalc:
        recalc_excel(args.out_xlsx)

    totals = payload["totals"]
    print(
        f"traces={totals['traces']} harnesses="
        f"{len(payload['p11_harnesses'])} "
        f"TP={totals['rq1_tp']} FP={totals['rq1_fp']} "
        f"FN={totals['rq1_fn']} -> {args.out_xlsx}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
