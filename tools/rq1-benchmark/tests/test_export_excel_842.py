# -*- coding: utf-8 -*-
"""Offline tests for the 8-sheet formula workbook exporter.

The synthetic 3-clean-trace corpus from ``test_benchmark_842`` is reused as
the data dir; the tests check sheet order, every formula range (dynamic
``det_last`` instead of ``9999``), the empty-adjudication degradation path and
the missing-pywin32 error path.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import export_excel_842 as ex  # noqa: E402
from test_benchmark_842 import (  # noqa: E402
    ADJ_COLS,
    CALL_ENTRIES,
    build_corpus,
    write_tsv,
)

SHEETS = [
    "明细_842条Trace",
    "明细_13小类与操作_底层",
    "00_口径说明与总览",
    "01_13小类GT与RQ1",
    "02_11类任务规模与RQ1",
    "03_图结构与运行态",
    "04_11款Harness构成与RQ1",
    "05_6类操作与误漏报三桶",
]
ERROR_TOKENS = ("#REF!", "#NAME?", "#VALUE!", "#DIV/0!", "#N/A", "#NUM!")
_RANGE_RE = re.compile(r"([A-Z]+)(\d+):([A-Z]+)(\d+)")


def assert_no_error_tokens(wb) -> None:
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value
                if isinstance(value, str) and value.startswith(ERROR_TOKENS):
                    raise AssertionError(
                        f"error token {value!r} at {ws.title}!{cell.coordinate}")


def assert_no_inverted_ranges(wb) -> None:
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value
                if not (isinstance(value, str) and value.startswith("=")):
                    continue
                for _c1, r1, _c2, r2 in _RANGE_RE.findall(value):
                    assert int(r1) <= int(r2), (
                        f"inverted range at {ws.title}!{cell.coordinate}: "
                        f"{value}")


def _formulas(ws) -> list[str]:
    return [cell.value for row in ws.iter_rows() for cell in row
            if isinstance(cell.value, str) and cell.value.startswith("=")]


def _run_export(tmp_path: Path, extra: list[str] | None = None) -> Path:
    out_xlsx = tmp_path / "out-xlsx" / "Benchmark与RQ1底表.xlsx"
    argv = ["--data-dir", str(tmp_path), "--out-xlsx", str(out_xlsx),
            "--allow-subset"]
    if extra:
        argv.extend(extra)
    assert ex.main(argv) == 0
    return out_xlsx


# ---------------------------------------------------------------------------
# Full synthetic corpus.
# ---------------------------------------------------------------------------

def test_export_excel_all_8_sheets_and_formulas(tmp_path):
    build_corpus(tmp_path)
    out_xlsx = _run_export(tmp_path)
    assert out_xlsx.is_file()

    wb = load_workbook(out_xlsx)
    assert wb.sheetnames == SHEETS

    # --- 明细_842条Trace ---------------------------------------------------
    ws = wb["明细_842条Trace"]
    headers = [cell.value for cell in ws[1]]
    assert len(headers) == 53
    assert headers[0] == "trace_id" and headers[-1] == "rq1_r3"
    assert [ws.cell(row=r, column=1).value
            for r in (2, 3, 4)] == ["T1", "T2", "T3"]
    assert ws.max_row == 4
    col = {name: i + 1 for i, name in enumerate(headers)}
    sums = {
        name: sum(ws.cell(row=r, column=col[name]).value or 0
                  for r in (2, 3, 4))
        for name in ("rq1_tp", "rq1_fp_total", "rq1_fn")
    }
    assert sums == {"rq1_tp": 5, "rq1_fp_total": 6, "rq1_fn": 3}

    # --- 00_口径说明与总览 ------------------------------------------------
    ws0 = wb["00_口径说明与总览"]
    assert ws0["B11"].value == "=COUNTA('明细_842条Trace'!A2:A4)"
    assert ws0["B18"].value == (
        '=COUNTIF(\'明细_842条Trace\'!J2:J4,">=1")')
    for cell in ("B26", "B27", "B28"):
        assert ws0[cell].value.startswith("=IFERROR("), cell

    # --- 01_13小类GT与RQ1 -------------------------------------------------
    ws1 = wb["01_13小类GT与RQ1"]
    assert [ws1.cell(row=r, column=1).value for r in (5, 17)] == [
        "='明细_13小类与操作_底层'!A6",
        "='明细_13小类与操作_底层'!A18",
    ]
    assert ws1["A18"].value.startswith("=")  # first family subtotal
    assert ws1["A21"].value == "13小类简单加和(含重叠/未含未注明与yx)"
    assert ws1["E21"].value == "=SUM(E5:E17)"
    assert ws1["A22"].value == "合计-去重(全集口径)"
    assert "明细_13小类与操作_底层'!E22" in ws1["E22"].value
    assert "明细_13小类与操作_底层'!F22" in ws1["F22"].value
    assert ws1["G22"].value == "=SUM(G18:G20)"

    # --- 02 / 03: dynamic det_last, no 9999 -------------------------------
    ws2 = wb["02_11类任务规模与RQ1"]
    formulas2 = _formulas(ws2)
    assert formulas2 and all("9999" not in f for f in formulas2)
    assert ws2["C5"].value == '=COUNTIFS(\'明细_842条Trace\'!F2:F4,"功能开发")'
    assert [ws2.cell(row=r, column=2).value for r in range(5, 16)] == [
        "功能开发", "缺陷修复", "重构与性能优化", "测试",
        "构建、部署与环境配置", "文档与注释维护", "代码理解与审查",
        "文档撰写与编辑", "信息检索与调研", "数据处理与分析", "咨询与指导",
    ]
    assert [ws2.cell(row=r, column=2).value
            for r in (16, 17, 18)] == ["代码小计", "办公小计", "全部合计"]

    ws3 = wb["03_图结构与运行态"]
    formulas3 = _formulas(ws3)
    assert formulas3 and all("9999" not in f for f in formulas3)
    assert ws3["B5"].value == "=COUNTA('明细_842条Trace'!A2:A4)"
    assert ws3["B6"].value == "=COUNTIF('明细_842条Trace'!E2:E4,\"代码类\")"
    dep_rows = [r for r in range(1, ws3.max_row + 1)
                if ws3.cell(row=r, column=1).value in ("代码类", "通用办公类")
                and ws3.cell(row=r, column=2).value in (
                    "构建、部署与环境配置", "咨询与指导", "文档撰写与编辑")]
    assert len(dep_rows) == 3  # 11 per-task rows all present (spot check)

    # --- 04_11款Harness构成与RQ1 ------------------------------------------
    ws4 = wb["04_11款Harness构成与RQ1"]
    assert [ws4.cell(row=r, column=1).value for r in (5, 6, 7)] == [
        "Antigravity", "Claude Code", "GitHub Copilot"]
    assert ws4["A8"].value == "合计"
    assert ws4["B8"].value == "=SUM(B5:B7)"
    assert all("9999" not in f for f in _formulas(ws4))

    # --- 05_6类操作与误漏报三桶 -------------------------------------------
    ws5 = wb["05_6类操作与误漏报三桶"]
    for row in range(6, 12):
        for letter in "BCDEFGH":
            assert ws5[f"{letter}{row}"].value, (letter, row)
        assert ws5[f"E{row}"].value == f"=C{row}+D{row}"
    assert ws5["A12"].value == "合计"
    assert ws5["B12"].value == "=SUM(B6:B11)"
    assert ws5["E12"].value == "=C12+D12"
    labels5 = [ws5.cell(row=r, column=1).value
               for r in range(1, ws5.max_row + 1)]
    assert "FP 三桶" in labels5 and "FN 三桶" in labels5
    assert "FP合计校验" in labels5 and "FN合计校验" in labels5

    # 7 audit rows referencing the detail sheet's adj_first:adj_last range.
    ws2d = wb["明细_13小类与操作_底层"]
    adj_hdr = next(r for r in range(1, ws2d.max_row + 1)
                   if ws2d.cell(row=r, column=1).value == "uid")
    adj_first, adj_last = adj_hdr + 1, adj_hdr + 4
    audit_start = next(r for r in range(1, ws5.max_row + 1)
                       if ws5.cell(row=r, column=1).value == "审计总行数")
    assert audit_start + 6 <= ws5.max_row
    genuine = ws5.cell(row=audit_start + 4, column=2).value
    assert f"G{adj_first}:G{adj_last}" in genuine
    assert f"F{adj_first}:F{adj_last}" in genuine
    assert "GENUINE_FP" in genuine

    assert_no_error_tokens(wb)
    assert_no_inverted_ranges(wb)


def test_export_excel_unit_op_map_without_traces_dir(tmp_path):
    build_corpus(tmp_path)
    shutil.rmtree(tmp_path / "traces")
    (tmp_path / "normalized-index.json").unlink()
    rows = [
        {"unit": call_id, "operation": operation, "tool_name_raw": raw}
        for entries in CALL_ENTRIES.values()
        for call_id, operation, raw in entries
    ]
    write_tsv(tmp_path / "tables" / "unit_operation_map_842.tsv",
              ["unit", "operation", "tool_name_raw"], rows)

    out_xlsx = _run_export(tmp_path)
    assert out_xlsx.is_file()
    wb = load_workbook(out_xlsx)
    assert wb.sheetnames == SHEETS
    # The fallback map feeds the operation sheet rather than an empty map.
    ws = wb["明细_842条Trace"]
    assert ws.max_row == 4
    assert_no_error_tokens(wb)
    assert_no_inverted_ranges(wb)


def test_export_excel_empty_adjudication_and_recalc_missing_com(
        tmp_path, monkeypatch):
    build_corpus(tmp_path)
    empty_adj = tmp_path / "empty_adjudication.tsv"
    write_tsv(empty_adj, ADJ_COLS, [])

    out_xlsx = _run_export(tmp_path, ["--adjudication", str(empty_adj)])
    assert out_xlsx.is_file()
    wb = load_workbook(out_xlsx)

    ws2d = wb["明细_13小类与操作_底层"]
    summary_start = next(r for r in range(1, ws2d.max_row + 1)
                         if ws2d.cell(row=r, column=1).value == "审计汇总")
    assert [ws2d.cell(row=summary_start + 1 + i, column=2).value
            for i in range(7)] == [0] * 7

    ws5 = wb["05_6类操作与误漏报三桶"]
    audit_start = next(r for r in range(1, ws5.max_row + 1)
                       if ws5.cell(row=r, column=1).value == "审计总行数")
    assert [ws5.cell(row=audit_start + i, column=2).value
            for i in range(7)] == [0] * 7
    assert_no_error_tokens(wb)
    assert_no_inverted_ranges(wb)

    monkeypatch.setitem(sys.modules, "win32com", None)
    monkeypatch.setitem(sys.modules, "win32com.client", None)
    with pytest.raises(RuntimeError, match="pywin32 and Microsoft Excel"):
        ex.recalc_excel(out_xlsx)
