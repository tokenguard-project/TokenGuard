# -*- coding: utf-8 -*-
"""Canonical 842-trace / 11-harness / 13-subtype benchmark recompute.

This is a clean, self-contained consolidation of the closing v3.3 evaluation
math: it reads the release tables (manifest, labels, units, adjudication,
trace metadata and the normalized trace index) and reproduces the statistical
tables (P3-P7) and RQ1 tables (P8-P15) on the 842 positive traces / 11
harnesses / 13 subtypes corpus.

No local absolute path is baked in: every input comes from ``--data-dir`` or
from an explicit override flag.

Canonical corpus (used for the hard verification gate)::

    traces = 842          steps = 132200        harnesses = 11
    pos_units_unique = 11617
    TP = 10997            FP = 335              FN = 492
    P = 97.04             R = 95.72             F1 = 96.38

Run ``--allow-subset`` (or ``--no-verify-closing-assertions``) to compute the
same tables on a synthetic/subset corpus without the canonical gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical schema: 11 harnesses, 11 task types, 13 active subtypes.
# ---------------------------------------------------------------------------

# Aliases used by the release tables; every value is one of the clean 11.
HARNESS_CANON = {
    "Antigravity": "Antigravity",
    "Claude Code": "Claude Code",
    "Codex": "Codex",
    "Copilot": "GitHub Copilot",
    "Copilot CLI": "GitHub Copilot",
    "Copilot IDE": "GitHub Copilot",
    "GitHub Copilot": "GitHub Copilot",
    "Cursor": "Cursor",
    "Cursor IDE": "Cursor",
    "DSH": "DeepSeek Harness",
    "DeepSeek Harness": "DeepSeek Harness",
    "MiMo": "MiMo Code",
    "MiMo Code": "MiMo Code",
    "OpenCode": "OpenCode",
    "Pi": "Pi",
    "WorkBuddy": "WorkBuddy",
    "ZCode": "ZCode",
}
CLEAN_HARNESSES = frozenset(HARNESS_CANON.values())
HARNESS_COUNT = 11

# Harnesses that must never enter the clean corpus.  They are recognised only
# so the pipeline can drop them explicitly; they are NOT part of the schema.
EXCLUDED_HARNESSES = frozenset({"SpecStory", "SpecStory (IDE not recorded)"})

TASK_ORDER = [
    ("代码类", "功能开发"),
    ("代码类", "缺陷修复"),
    ("代码类", "重构与性能优化"),
    ("代码类", "测试"),
    ("代码类", "构建、部署与环境配置"),
    ("代码类", "文档与注释维护"),
    ("代码类", "代码理解与审查"),
    ("通用办公类", "文档撰写与编辑"),
    ("通用办公类", "信息检索与调研"),
    ("通用办公类", "数据处理与分析"),
    ("通用办公类", "咨询与指导"),
]

SUBTYPES_13 = [
    ("1.1", "重复执行", "冗余", "redundancy", "A.1"),
    ("1.2", "写入没变化", "冗余", "redundancy", "B.1"),
    ("1.3", "失败后重试", "冗余", "redundancy", "C.1"),
    ("1.4", "前提早已不满足", "冗余", "redundancy", "C.2"),
    ("1.5", "产出没被用上", "冗余", "redundancy", "D.1"),
    ("2.1", "做了没被要求的事", "意图漂移", "intent", "E.1"),
    ("2.2", "违背用户明确的要求", "意图漂移", "intent", "E.2"),
    ("2.3", "用户只是问 Agent 就动手", "意图漂移", "intent", "E.3"),
    ("3.1", "绕道", "低效", "ineff", "F.4"),
    ("3.2", "过度拆分", "低效", "ineff", "F.2"),
    ("3.3", "声称完成未核实", "低效", "ineff", "F.6"),
    ("3.5", "过度获取", "低效", "ineff", "F.1"),
    ("3.7", "subagent 过度派发", "低效", "ineff", "F.3"),
]
SRC_TO_NEW = {(fam, src): nid for nid, _, _, fam, src in SUBTYPES_13}

# Pure A.2 / F.5 labels are outside the locked 13-subtype schema.
EXCLUDED_TYPES = frozenset({("ineff", "A.2"), ("ineff", "F.5"), ("redundancy", "A.2")})
# Result rows that the closing scorer emits for excluded/withdrawn units.
EXCLUDED_RESULTS = frozenset({"EXCLUDED_A2", "EXCLUDED_F5", "F7"})

# Adjudication prediction kinds -> intent subtype.
PRED_TO_SUB = {
    "intent_beyond:v1": "2.1",
    "intent_violation:v1": "2.2",
    "intent_reply_only:v1": "2.3",
}
ADJUDICATED_FP_VERDICTS = frozenset({"GENUINE_FP", "BORDERLINE_KEEP_FP"})

OP_READ = {"file_read", "read_only_query", "notebook_read"}
OP_SEARCH = {"search", "list_files", "remote_search", "remote_fetch",
             "semantic_search", "tool_discovery", "remote_read"}
OP_WRITE = {"file_edit", "file_write", "patch", "apply_patch_registered",
            "edit_registered", "write_file_registered", "file_delete",
            "directory_create"}
OP_EXEC = {"shell_command", "code_execution", "shell_registered", "run_tests",
           "notebook_run", "compound_tool", "lint_check"}

OP_BUCKETS = ["执行命令", "写入", "读文件", "搜索", "其他工具", "Agent 回复"]

FAMILY_ROWS = [
    ("ineff", "低效（5 类：3.1–3.3, 3.5, 3.7）"),
    ("redundancy", "冗余（5 类：1.1–1.5）"),
    ("intent", "意图漂移（3 类：2.1–2.3）"),
]

# Hard gate for the canonical corpus.
CANONICAL_842 = {
    "traces": 842,
    "steps": 132200,
    "harnesses": 11,
    "pos_units_unique": 11617,
    "tp": 10997,
    "fp": 335,
    "fn": 492,
    "p": 97.04,
    "r": 95.72,
    "f1": 96.38,
    "adjudicated_fp": 41,
}


# ---------------------------------------------------------------------------
# Small pure helpers.
# ---------------------------------------------------------------------------

def read_tsv(path: Path) -> list[dict]:
    """Read a UTF-8-sig tab-separated table."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path: Path) -> list[dict]:
    """Read a UTF-8-sig comma-separated table."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def canonical_harness(raw: str) -> str:
    """Return the canonical clean-11 harness name for ``raw``.

    Unknown harnesses and the excluded ones raise a clear ``ValueError``: the
    clean schema must never silently absorb a stray harness.
    """
    if raw in EXCLUDED_HARNESSES:
        raise ValueError(
            f"harness {raw!r} is excluded from the clean corpus "
            f"(expected one of {sorted(CLEAN_HARNESSES)})"
        )
    try:
        return HARNESS_CANON[raw]
    except KeyError:
        raise ValueError(
            f"unknown harness {raw!r}; the clean schema keeps exactly "
            f"{HARNESS_COUNT} harnesses: {sorted(CLEAN_HARNESSES)}"
        ) from None


def canonical_subtype(family: str, code: str) -> str:
    """Map a source label type to its 13-subtype id, rejecting A.2 / F.5."""
    if (family, code) in EXCLUDED_TYPES:
        raise ValueError(f"source type {family}/{code} is excluded from the 13-subtype schema")
    try:
        return SRC_TO_NEW[(family, code)]
    except KeyError:
        raise ValueError(f"source type {family}/{code} is not one of the 13 active subtypes") from None


def classify_op(op: str, raw: str, unit_kind: str) -> str:
    """Bucket a tool call into one of the six operation table rows."""
    if not op:
        return "Agent 回复"
    if op in OP_READ:
        return "读文件"
    if op in OP_SEARCH:
        return "搜索"
    if op in OP_WRITE:
        return "写入"
    if op in OP_EXEC:
        return "执行命令"
    if op == "generic_tool":
        rl = (raw or "").lower()
        if rl in ("replace", "replace_match"):
            return "写入"
        if any(k in rl for k in ("exec", "repl", "playwright", "process", "sql")):
            return "执行命令"
        if any(k in rl for k in ("find", "search", "grep")):
            return "搜索"
        return "其他工具"
    return "其他工具"


def summary_stats(vals: list[float]) -> dict:
    """Mean / sd / quartiles with linear interpolation (matches the deck)."""
    if not vals:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "min": 0.0,
                "q1": 0.0, "median": 0.0, "q3": 0.0, "max": 0.0}
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    sd = statistics.stdev(s) if n > 1 else 0.0

    def pct(p: float) -> float:
        if n == 1:
            return float(s[0])
        k = (n - 1) * p
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        return float(s[lo] + (k - lo) * (s[hi] - s[lo]))

    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "min": round(float(s[0]), 4),
        "q1": round(pct(0.25), 4),
        "median": round(pct(0.5), 4),
        "q3": round(pct(0.75), 4),
        "max": round(float(s[-1]), 4),
    }


def calc_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision / recall / F1 in percent (0..100), rounded to 2 decimals."""
    p = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 2), round(r, 2), round(f1, 2)


def read_offsets(path: Path, locations: list) -> list[dict]:
    """Read JSON records at ``(offset, size, seq)`` locations of a jsonl file."""
    out = []
    if not locations:
        return out
    with Path(path).open("rb") as stream:
        for offset, size, _ in locations:
            stream.seek(offset)
            out.append(json.loads(stream.read(size)))
    return out


def resolve_events_path(events_path: str, traces_dir: Path | None) -> Path:
    """Resolve an absolute upstream path or a path relative to ``--traces-dir``."""
    p = Path(events_path)
    if p.is_absolute():
        return p
    if traces_dir is None:
        raise ValueError(
            f"relative events_path {events_path!r} needs --traces-dir "
            f"(an unpacked trace root)"
        )
    return Path(traces_dir) / p


# ---------------------------------------------------------------------------
# Input loading.
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> dict[tuple[str, str], dict]:
    """In-scope manifest rows keyed by ``(trace_id, segment)``."""
    return {
        (r["trace_id"], r["segment"]): r
        for r in read_tsv(path)
        if r.get("in_scope") == "1"
    }


def load_positive_sets(labels_path: Path, manifest: dict) -> dict:
    """Aggregate label positives under the 13-subtype schema.

    Returns per-segment / global sets for all positives, per family and per
    subtype, plus the redundancy "未注明" units.
    """
    pos_by_seg_sub = defaultdict(lambda: defaultdict(set))
    pos_by_seg_fam = defaultdict(lambda: defaultdict(set))
    pos_by_seg_all = defaultdict(set)
    pos_global_sub = defaultdict(set)
    pos_global_fam = defaultdict(set)
    pos_global_all = set()
    red_unann = set()

    for r in read_tsv(labels_path):
        k = (r["trace_id"], r["segment"])
        if k not in manifest or r.get("y") != "1":
            continue
        fam = r["family"]
        types = [x.strip() for x in r["type"].split(",") if x.strip()]
        kept = [tp for tp in types if (fam, tp) not in EXCLUDED_TYPES]
        if not kept:
            continue
        ukey = (r["trace_id"], r["segment"], r["unit"])
        pos_global_all.add(ukey)
        pos_by_seg_all[k].add(r["unit"])
        pos_global_fam[fam].add(ukey)
        pos_by_seg_fam[k][fam].add(r["unit"])
        for tp in kept:
            if (fam, tp) in SRC_TO_NEW:
                nid = SRC_TO_NEW[(fam, tp)]
                pos_global_sub[nid].add(ukey)
                pos_by_seg_sub[k][nid].add(r["unit"])
            elif fam == "redundancy" and tp == "未注明":
                red_unann.add(ukey)
            else:
                raise ValueError(f"unexpected positive label type: {fam} {tp}")

    return {
        "by_seg_sub": pos_by_seg_sub,
        "by_seg_fam": pos_by_seg_fam,
        "by_seg_all": pos_by_seg_all,
        "global_sub": pos_global_sub,
        "global_fam": pos_global_fam,
        "global_all": pos_global_all,
        "red_unann": red_unann,
    }


def load_metadata(path: Path, keys: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """Metadata rows keyed by segment, restricted to ``keys``."""
    meta = {}
    for m in read_csv(path):
        k = (m["trace_id"], m["segment"])
        if k in keys:
            meta[k] = m
    missing = keys - set(meta)
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"metadata is missing {len(missing)} expected segments, e.g. {sample}")
    return meta


def map_segment_harness(unit_rows: list[dict]) -> dict[tuple[str, str], str]:
    """Raw harness per ``(trace_id, segment)`` from the scorer's units table.

    The units table is the authoritative scope table: filtering the positive
    segments by its harness column is what removes non-clean harnesses before
    the metadata table is ever consulted.
    """
    out = {}
    for r in unit_rows:
        out.setdefault((r["trace_id"], r["segment"]), r["harness"])
    return out


def split_clean_segments(pos_segs: set[tuple[str, str]],
                         harness_by_seg: dict[tuple[str, str], str]) -> tuple[set, dict]:
    """Drop excluded harnesses from the positive set; reject unknown harnesses."""
    clean = set()
    excluded = Counter()
    for k in pos_segs:
        raw = harness_by_seg.get(k)
        if raw is None:
            raise ValueError(f"no units row for positive segment {k!r}; cannot resolve its harness")
        if raw in EXCLUDED_HARNESSES:
            excluded[raw] += 1
            continue
        canonical_harness(raw)  # validates; returns the canonical name elsewhere
        clean.add(k)
    return clean, dict(excluded)


def build_records(clean_segs: set[tuple[str, str]],
                  meta: dict[tuple[str, str], dict],
                  positives: dict) -> list[dict]:
    """Build the per-trace records used by every table."""
    clean_global_all = {
        uk for uk in positives["global_all"] if (uk[0], uk[1]) in clean_segs
    }
    clean_global_fam = defaultdict(set)
    for fam, us in positives["global_fam"].items():
        clean_global_fam[fam] = {uk for uk in us if (uk[0], uk[1]) in clean_segs}
    for fam in ("redundancy", "intent", "ineff"):
        clean_global_fam[fam]  # ensure the three family keys exist
    clean_global_sub = defaultdict(set)
    for nid, us in positives["global_sub"].items():
        clean_global_sub[nid] = {uk for uk in us if (uk[0], uk[1]) in clean_segs}
    for nid, _, _, _, _ in SUBTYPES_13:
        clean_global_sub[nid]  # ensure all 13 subtype keys exist
    clean_unann = {uk for uk in positives["red_unann"] if (uk[0], uk[1]) in clean_segs}

    by_seg_all = defaultdict(set)
    by_seg_fam = defaultdict(lambda: defaultdict(set))
    by_seg_sub = defaultdict(lambda: defaultdict(set))
    for uk in clean_global_all:
        by_seg_all[(uk[0], uk[1])].add(uk[2])
    for fam, us in clean_global_fam.items():
        for uk in us:
            by_seg_fam[(uk[0], uk[1])][fam].add(uk[2])
    for nid, us in clean_global_sub.items():
        for uk in us:
            by_seg_sub[(uk[0], uk[1])][nid].add(uk[2])

    records = []
    for k in sorted(clean_segs):
        m = meta[k]
        records.append({
            "trace_id": m["trace_id"], "segment": int(m["segment"]),
            "harness": canonical_harness(m["harness"]),
            "task_big": m["task_big"], "task_sub": m["task_sub"],
            "steps": int(m["steps"]), "user_turns_true": int(m["user_turns_true"]),
            "model_family": m["model_family"], "model_version": m["model_version"],
            "is_after_compact": int(m["is_after_compact"]),
            "is_subagent_trace": int(m["is_subagent_trace"]),
            "dep_chain_max": int(m["dep_chain_max"]),
            "consume_edges": int(m["consume_edges"]),
            "retry_edges": int(m["retry_edges"]),
            "coaccess_edges": int(m["coaccess_edges"]),
            "tool_fail_cnt": int(m["tool_fail_cnt"]),
            "user_interrupt_cnt": int(m["user_interrupt_cnt"]),
            "subagent_dispatch_cnt": int(m["subagent_dispatch_cnt"]),
            "bg_complete_cnt": int(m["bg_complete_cnt"]),
            "pos_units_all": len(by_seg_all.get(k, set())),
            "pos_redundancy": len(by_seg_fam[k].get("redundancy", set())),
            "pos_intent": len(by_seg_fam[k].get("intent", set())),
            "pos_ineff": len(by_seg_fam[k].get("ineff", set())),
            "triggered_subtypes": ";".join(sorted(by_seg_sub[k].keys())),
        })

    return records, clean_global_all, clean_global_fam, clean_global_sub, clean_unann


def load_call_op_map(normalized_index: Path | None, trace_ids: set[str],
                     traces_dir: Path | None, unit_op_map: Path | None) -> dict:
    """Map unit id -> (operation, tool_name_raw) from call maps and/or a TSV."""
    call_op_map: dict[str, tuple[str, str]] = {}
    if unit_op_map is not None:
        for r in read_tsv(unit_op_map):
            call_op_map[r["unit"]] = (r.get("operation", ""), r.get("tool_name_raw", ""))
    if normalized_index is None:
        return call_op_map

    idx_data = json.loads(Path(normalized_index).read_text(encoding="utf-8"))["index"]
    for tid in sorted(trace_ids):
        if tid not in idx_data:
            raise ValueError(f"normalized index has no entry for trace {tid!r}")
        rec = idx_data[tid]
        events_path = resolve_events_path(rec["events_path"], traces_dir)
        call_map = events_path.with_name("call_map.jsonl")
        if call_map.exists():
            for d in read_offsets(call_map, rec.get("call_map", [])):
                call_op_map[d["call_id"]] = (
                    d.get("operation", ""), d.get("tool_name_raw", ""),
                )
    return call_op_map


def load_units(path: Path) -> list[dict]:
    """In-scope unit rows from the closing scorer."""
    return [r for r in read_tsv(path) if r.get("in_scope") == "1"]


def select_adjudicated_fps(adj_rows: list[dict],
                           scope_segs: set[tuple[str, str]]) -> list[dict]:
    """Keep only audited FP verdicts inside scope (not TRUE_*_UNADJUDICATED)."""
    return [
        r for r in adj_rows
        if (r["trace_id"], r["segment"]) in scope_segs
        and r.get("verdict") in ADJUDICATED_FP_VERDICTS
    ]


# ---------------------------------------------------------------------------
# RQ1 evaluation over the clean scope.
# ---------------------------------------------------------------------------

def eval_scope(scope_segs: set[tuple[str, str]], unit_rows_all: list[dict],
               trace_records: list[dict], call_op_map: dict) -> dict:
    """Score family / harness / op / task / subtype counters for ``scope_segs``."""
    red_pos_traces = {
        r["trace_id"] for r in unit_rows_all
        if (r["trace_id"], r["segment"]) in scope_segs
        and r["family"] == "redundancy" and r["result"] in ("TP", "FN")
    }
    seg_task_map = {
        (r["trace_id"], str(r["segment"])): (r["task_big"], r["task_sub"])
        for r in trace_records
    }

    fam_stats = defaultdict(Counter)
    har_stats = defaultdict(Counter)
    har_fam_stats = defaultdict(lambda: defaultdict(Counter))
    op_stats = defaultdict(Counter)
    task_stats = defaultdict(Counter)
    sub_stats = defaultdict(Counter)
    sub_fp_harness = defaultdict(Counter)
    sub_fn_harness = defaultdict(Counter)
    op_fn_examples = defaultdict(Counter)
    r3_total = 0
    tn_total = 0
    cross_sub_fp = 0
    ineff_yx_fp = 0

    for r in unit_rows_all:
        k = (r["trace_id"], r["segment"])
        if k not in scope_segs:
            continue
        fam = r["family"]
        res = r["result"]
        if res in EXCLUDED_RESULTS:
            continue
        if fam == "redundancy":
            if r["type"] == "A.2":
                continue
            if not (r["part"] == "原有" or r["trace_id"] in red_pos_traces or res == "未判"):
                continue

        h = canonical_harness(r["harness"])
        op, raw = call_op_map.get(r["unit"], ("", ""))
        bkt = classify_op(op, raw, r["unit_kind"])
        _, tsub = seg_task_map[k]

        if res in ("TP", "FP", "FN", "TN", "R3", "未判", "遮罩", "x"):
            fam_stats[fam][res] += 1
            har_stats[h][res] += 1
            har_fam_stats[h][fam][res] += 1
            op_stats[bkt][res] += 1
            task_stats[tsub][res] += 1
            if res == "TN":
                tn_total += 1
            elif res == "R3":
                r3_total += 1

        if fam == "ineff" and res == "FN" and r["pred_types"].strip():
            fam_stats[fam]["FP"] += 1
            har_stats[h]["FP"] += 1
            har_fam_stats[h][fam]["FP"] += 1
            op_stats[bkt]["FP"] += 1
            task_stats[tsub]["FP"] += 1
            cross_sub_fp += 1

        if res == "FN" and bkt == "读文件":
            op_fn_examples["read"][h] += 1

        # Subtype metrics: exact match with score.tsv single_type (ineff),
        # unit (redundancy) and r3first (intent).
        if fam == "ineff":
            lbls = [x.strip() for x in (r["label_types"] or r["type"]).split(",")
                    if x.strip() and x.strip() not in ("A.2", "F.5", "?(no hit)")]
            preds = [x.strip() for x in r["pred_types"].split(",")
                     if x.strip() and x.strip() not in ("A.2", "F.5")]
            if res == "TP" and len(lbls) == 1:
                nid = SRC_TO_NEW[(fam, lbls[0])]
                sub_stats[nid]["TP"] += 1
            elif res == "FN" and len(lbls) == 1:
                nid = SRC_TO_NEW[(fam, lbls[0])]
                sub_stats[nid]["FN"] += 1
                sub_fn_harness[nid][h] += 1
            if res == "FP":
                if r["y"] == "0" and len(preds) == 1 and (fam, preds[0]) in SRC_TO_NEW:
                    nid = SRC_TO_NEW[(fam, preds[0])]
                    sub_stats[nid]["FP"] += 1
                    sub_fp_harness[nid][h] += 1
                elif r["y"] == "x":
                    ineff_yx_fp += 1
            elif res == "FN" and preds:
                for pt in preds:
                    if (fam, pt) in SRC_TO_NEW:
                        nid = SRC_TO_NEW[(fam, pt)]
                        sub_stats[nid]["FP"] += 1
                        sub_fp_harness[nid][h] += 1
                        break
        elif fam == "redundancy":
            src_tp = r["type"]
            if (fam, src_tp) in SRC_TO_NEW:
                nid = SRC_TO_NEW[(fam, src_tp)]
                if res in ("TP", "FN"):
                    sub_stats[nid][res] += 1
                    if res == "FN":
                        sub_fn_harness[nid][h] += 1
            if res == "FP":
                preds = [x.strip() for x in r["pred_types"].split(",") if x.strip()]
                for pt in preds:
                    if (fam, pt) in SRC_TO_NEW:
                        nid = SRC_TO_NEW[(fam, pt)]
                        sub_stats[nid]["FP"] += 1
                        sub_fp_harness[nid][h] += 1
                        break
        elif fam == "intent":
            src_tp = r["type"]
            if (fam, src_tp) in SRC_TO_NEW:
                nid = SRC_TO_NEW[(fam, src_tp)]
                if res in ("TP", "FN"):
                    sub_stats[nid][res] += 1
                    if res == "FN":
                        sub_fn_harness[nid][h] += 1

    return {
        "fam_stats": fam_stats, "har_stats": har_stats,
        "har_fam_stats": har_fam_stats, "op_stats": op_stats,
        "task_stats": task_stats, "sub_stats": sub_stats,
        "sub_fp_harness": sub_fp_harness, "sub_fn_harness": sub_fn_harness,
        "op_fn_examples": op_fn_examples, "r3_total": r3_total,
        "tn_total": tn_total, "cross_sub_fp": cross_sub_fp,
        "ineff_yx_fp": ineff_yx_fp,
    }


# ---------------------------------------------------------------------------
# Table builders.
# ---------------------------------------------------------------------------

def build_task_row(label_big: str, label_sub: str, recs: list[dict]) -> dict:
    """One P4 task-distribution row."""
    st_s = summary_stats([float(r["steps"]) for r in recs])
    nz_t = [float(r["user_turns_true"]) for r in recs if r["user_turns_true"] >= 1]
    st_t = summary_stats(nz_t)
    out = {
        "任务大类": label_big, "任务小类": label_sub, "trace数": len(recs),
        "总步数": sum(r["steps"] for r in recs),
        "steps_med": st_s["median"], "steps_q1": st_s["q1"], "steps_q3": st_s["q3"],
        "turns_n": st_t["n"], "turns_med": st_t["median"],
        "turns_q1": st_t["q1"], "turns_q3": st_t["q3"],
        "redundancy_units": sum(r["pos_redundancy"] for r in recs),
        "intent_units": sum(r["pos_intent"] for r in recs),
        "ineff_units": sum(r["pos_ineff"] for r in recs),
        "all_units": sum(r["pos_units_all"] for r in recs),
    }
    for key, fld in [("red", "pos_redundancy"), ("int", "pos_intent"), ("ine", "pos_ineff")]:
        pos_vals = [float(r[fld]) for r in recs if r[fld] > 0]
        out[f"{key}_pct"] = round(len(pos_vals) / len(recs) * 100, 1) if recs else 0.0
        out[f"{key}_med"] = summary_stats(pos_vals)["median"] if pos_vals else 0.0
    return out


def p10_gaps(scope_segs: set[tuple[str, str]], unit_rows_all: list[dict],
             red_pos_traces: set[str]) -> Counter:
    """Count TP/FN/FP units that eval_scope intentionally leaves out of sub_stats."""
    gaps = Counter()
    for r in unit_rows_all:
        k = (r["trace_id"], r["segment"])
        if k not in scope_segs:
            continue
        fam, res = r["family"], r["result"]
        if res in EXCLUDED_RESULTS:
            continue
        if fam == "redundancy":
            if r["type"] == "A.2":
                continue
            if not (r["part"] == "原有" or r["trace_id"] in red_pos_traces or res == "未判"):
                continue
        if fam == "ineff":
            lbls = [x.strip() for x in (r["label_types"] or r["type"]).split(",")
                    if x.strip() and x.strip() not in ("A.2", "F.5", "?(no hit)")]
            preds = [x.strip() for x in r["pred_types"].split(",")
                     if x.strip() and x.strip() not in ("A.2", "F.5")]
            if res in ("TP", "FN") and len(lbls) != 1:
                gaps[f"ineff_{res}"] += 1
            if res == "FP":
                if not (r["y"] == "0" and len(preds) == 1 and (fam, preds[0]) in SRC_TO_NEW):
                    if r["y"] != "x":
                        gaps["ineff_FP"] += 1
        else:
            if res in ("TP", "FN") and (fam, r["type"]) not in SRC_TO_NEW:
                gaps[f"{fam}_{res}"] += 1
            if fam == "redundancy" and res == "FP":
                preds = [x.strip() for x in r["pred_types"].split(",") if x.strip()]
                if not any((fam, pt) in SRC_TO_NEW for pt in preds):
                    gaps["redundancy_FP"] += 1
            if fam == "intent" and res == "FP":
                # eval_scope never attributes intent FPs to subtypes.
                gaps["intent_FP"] += 1
    return gaps


def build_buckets(p8_fam: list[dict], p10_subtypes: list[dict],
                  tot_fp: int, tot_fn: int, yx_fp: int) -> tuple[dict, dict]:
    """P12 FP / P14 FN three-bucket breakdown, generated from P8/P10 rows."""
    fam = {r["fam"]: r for r in p8_fam}
    sub = {r["id"]: r for r in p10_subtypes}

    def pct(n: int, denom: int) -> float:
        return round(n / denom * 100, 1) if denom else 0.0

    fp_b1 = fam["ineff"]["FP"]
    fp_b2 = sub["1.1"]["FP"] + sub["1.2"]["FP"]
    fp_b3_red = sub["1.3"]["FP"] + sub["1.4"]["FP"] + sub["1.5"]["FP"]
    fp_b3_int = sum(sub[c]["FP"] for c in ("2.1", "2.2", "2.3"))
    fp_b3 = fp_b3_red + fp_b3_int
    p12 = {
        "total_fp": tot_fp,
        "bucket1_ineff": {
            "label": "低效大类 FP 合计",
            "count": fp_b1, "pct": pct(fp_b1, tot_fp),
            "subtypes": {c: {"fp": sub[c]["FP"], "pct": pct(sub[c]["FP"], tot_fp)}
                         for c in ("3.1", "3.2", "3.5", "3.3")},
            "note": (f"其中 5 小类单计 "
                     f"{sum(sub[c]['FP'] for c in ('3.1', '3.2', '3.3', '3.5', '3.7'))} 例，"
                     f"另有 ineff_yx_fp={yx_fp} 例多标 FP"),
        },
        "bucket2_redundancy_11_12": {
            "label": "冗余 1.1 + 1.2 FP 合计",
            "count": fp_b2, "pct": pct(fp_b2, tot_fp),
            "subtypes": {c: {"fp": sub[c]["FP"], "pct": pct(sub[c]["FP"], tot_fp)}
                         for c in ("1.1", "1.2")},
        },
        "bucket3_redundancy_13_15_intent": {
            "label": "冗余 1.3 + 1.4 + 1.5 FP 与意图漂移 2.1-2.3 FP 合计",
            "count": fp_b3, "pct": pct(fp_b3, tot_fp),
            "redundancy_count": fp_b3_red, "redundancy_pct": pct(fp_b3_red, tot_fp),
            "intent_count": fp_b3_int, "intent_pct": pct(fp_b3_int, tot_fp),
            "subtypes": {
                **{c: {"fp": sub[c]["FP"], "pct": pct(sub[c]["FP"], tot_fp)}
                   for c in ("1.3", "1.4", "1.5")},
                **{c: {"fp": sub[c]["FP"], "pct": pct(sub[c]["FP"], tot_fp)}
                   for c in ("2.1", "2.2", "2.3")},
            },
        },
        "bucket_sum": fp_b1 + fp_b2 + fp_b3,
    }

    fn_b1 = fam["redundancy"]["FN"]
    fn_b2 = fam["intent"]["FN"]
    fn_b3 = fam["ineff"]["FN"]
    fn_b1_parts = sum(sub[c]["FN"] for c in ("1.1", "1.2", "1.3", "1.4", "1.5"))
    other_12_13_15 = sub["1.5"]["FN"] + sub["1.2"]["FN"] + sub["1.3"]["FN"]
    other_32_33_35_37 = sub["3.5"]["FN"] + sub["3.2"]["FN"] + sub["3.3"]["FN"] + sub["3.7"]["FN"]
    p14 = {
        "total_fn": tot_fn,
        "bucket1_redundancy": {
            "label": "冗余大类 FN 合计",
            "count": fn_b1, "pct": pct(fn_b1, tot_fn),
            "subtypes": {c: {"fn": sub[c]["FN"], "pct": pct(sub[c]["FN"], tot_fn)}
                         for c in ("1.4", "1.1")},
            "other_12_13_15": {"fn": other_12_13_15, "pct": pct(other_12_13_15, tot_fn)},
            "unassigned_fn": fn_b1 - fn_b1_parts,
            "note": f"另有 {fn_b1 - fn_b1_parts} 例冗余 FN 未细分小类（多标/未注明）",
        },
        "bucket2_intent": {
            "label": "意图漂移大类 FN 合计",
            "count": fn_b2, "pct": pct(fn_b2, tot_fn),
            "subtypes": {c: {"fn": sub[c]["FN"], "pct": pct(sub[c]["FN"], tot_fn)}
                         for c in ("2.1", "2.2", "2.3")},
        },
        "bucket3_ineff": {
            "label": "低效大类 FN 合计",
            "count": fn_b3, "pct": pct(fn_b3, tot_fn),
            "subtypes": {"3.1": {"fn": sub["3.1"]["FN"], "pct": pct(sub["3.1"]["FN"], tot_fn)}},
            "other_32_33_35_37": {"fn": other_32_33_35_37, "pct": pct(other_32_33_35_37, tot_fn)},
        },
        "bucket_sum": fn_b1 + fn_b2 + fn_b3,
    }
    return p12, p14


def top_subtypes_from_comp(p7_comp: dict, harnesses: list[str]) -> list[dict]:
    """Most frequent subtype per family for each harness."""
    out = []
    for h in harnesses:
        row = {"harness": h}
        for fkey, codes in [
            ("redundancy", ["1.1", "1.2", "1.3", "1.4", "1.5"]),
            ("intent", ["2.1", "2.2", "2.3"]),
            ("ineff", ["3.1", "3.2", "3.3", "3.5", "3.7"]),
        ]:
            raw = p7_comp.get(h, {}).get(f"{fkey}_raw", {})
            tot = sum(raw.get(c, 0) for c in codes)
            if tot:
                best = max(codes, key=lambda c: (raw.get(c, 0), -codes.index(c)))
                row[f"top_{fkey}"] = best
                row[f"top_{fkey}_share"] = round(raw.get(best, 0) / tot * 100, 1)
            else:
                row[f"top_{fkey}"] = "—"
                row[f"top_{fkey}_share"] = 0.0
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Main computation.
# ---------------------------------------------------------------------------

def compute_benchmark(manifest_path: Path, labels_path: Path, units_path: Path,
                      adjudication_path: Path | None, metadata_path: Path,
                      normalized_index: Path | None, traces_dir: Path | None,
                      unit_op_map: Path | None = None,
                      *, verify_canonical: bool = True) -> dict:
    """Compute the full P3-P15 payload.

    ``verify_canonical`` toggles the hard 842/11/13 gate only; internal
    cross-table invariants are always computed and reported.
    """
    manifest = load_manifest(manifest_path)
    positives = load_positive_sets(labels_path, manifest)
    pos_segs = set(positives["by_seg_all"])
    unit_rows_all = load_units(units_path)
    harness_by_seg = map_segment_harness(unit_rows_all)
    clean_segs, excluded_harnesses = split_clean_segments(pos_segs, harness_by_seg)
    meta = load_metadata(metadata_path, clean_segs)

    records, clean_global_all, clean_global_fam, clean_global_sub, clean_unann = \
        build_records(clean_segs, meta, positives)

    harness_set = {r["harness"] for r in records}
    if not harness_set <= CLEAN_HARNESSES:
        raise ValueError(f"non-clean harness in records: {sorted(harness_set - CLEAN_HARNESSES)}")

    total_steps = sum(r["steps"] for r in records)
    code_recs = [r for r in records if r["task_big"] == "代码类"]
    off_recs = [r for r in records if r["task_big"] == "通用办公类"]
    all_steps_st = summary_stats([float(r["steps"]) for r in records])
    all_turns_st = summary_stats([float(r["user_turns_true"]) for r in records
                                  if r["user_turns_true"] >= 1])

    # --- P3 subtypes -------------------------------------------------------
    p3_subtypes = []
    for nid, name, nat, fam, src in SUBTYPES_13:
        us = clean_global_sub[nid]
        trs = {(t, s) for t, s, _ in us}
        p3_subtypes.append({
            "id": nid, "name": name, "family_cn": nat, "family": fam,
            "source_type": src, "traces": len(trs), "units": len(us),
        })
    p3_family_subtotals = []
    for fam, label in [("redundancy", "冗余"), ("intent", "意图漂移"), ("ineff", "低效")]:
        us = clean_global_fam[fam]
        p3_family_subtotals.append({
            "family": fam, "family_cn": label,
            "traces": len({(t, s) for t, s, _ in us}), "units": len(us),
        })
    p3_dedup = {"label": "合计（去重）", "traces": len(records), "units": len(clean_global_all)}

    # --- P4 task distribution ---------------------------------------------
    p4_tasks = [build_task_row(b, s, [r for r in records if r["task_sub"] == s])
                for b, s in TASK_ORDER]
    p4_code_sub = build_task_row("代码小计", "代码小计", code_recs)
    p4_off_sub = build_task_row("办公小计", "办公小计", off_recs)
    p4_total = build_task_row("合计", "合计", records)

    # --- P5 graph / runtime -----------------------------------------------
    p5_summary = {}
    for scope_name, recs in [("ALL", records), ("代码类", code_recs), ("通用办公类", off_recs)]:
        n = len(recs)
        fail_tr = [r for r in recs if r["tool_fail_cnt"] > 0]
        int_tr = [r for r in recs if r["user_interrupt_cnt"] > 0]
        cmp_tr = [r for r in recs if r["is_after_compact"] == 1]
        sub_tr = [r for r in recs if r["is_subagent_trace"] == 1]
        disp_tr = [r for r in recs if r["subagent_dispatch_cnt"] > 0]
        bg_tr = [r for r in recs if r["bg_complete_cnt"] > 0]

        def pct(cnt: int) -> float:
            return round(cnt / n * 100, 1) if n else 0.0

        p5_summary[scope_name] = {
            "n_traces": n,
            "dep_chain_med": summary_stats([float(r["dep_chain_max"]) for r in recs])["median"],
            "consume_med": summary_stats([float(r["consume_edges"]) for r in recs])["median"],
            "coaccess_med": summary_stats([float(r["coaccess_edges"]) for r in recs])["median"],
            "retry_med": summary_stats([float(r["retry_edges"]) for r in recs])["median"],
            "fail_traces": len(fail_tr), "fail_pct": pct(len(fail_tr)),
            "fail_events": sum(r["tool_fail_cnt"] for r in recs),
            "compact_after_traces": len(cmp_tr), "compact_after_pct": pct(len(cmp_tr)),
            "interrupt_traces": len(int_tr), "interrupt_pct": pct(len(int_tr)),
            "interrupt_events": sum(r["user_interrupt_cnt"] for r in recs),
            "dispatch_traces": len(disp_tr), "dispatch_pct": pct(len(disp_tr)),
            "dispatch_events": sum(r["subagent_dispatch_cnt"] for r in recs),
            "subagent_traces": len(sub_tr),
            "bg_traces": len(bg_tr), "bg_pct": pct(len(bg_tr)),
            "bg_events": sum(r["bg_complete_cnt"] for r in recs),
        }
    p5_task_deps = [
        {"任务大类": b, "任务小类": s,
         "dep_vals": [r["dep_chain_max"] for r in records if r["task_sub"] == s]}
        for b, s in TASK_ORDER
    ]

    # --- P6 harness / model ------------------------------------------------
    harness_order = sorted(
        harness_set,
        key=lambda h: (-sum(1 for r in records if r["harness"] == h), h),
    )
    p6_harnesses = []
    for h in harness_order:
        recs = [r for r in records if r["harness"] == h]
        st = sum(r["steps"] for r in recs)
        ru = sum(r["pos_redundancy"] for r in recs)
        iu = sum(r["pos_intent"] for r in recs)
        nu = sum(r["pos_ineff"] for r in recs)
        au = sum(r["pos_units_all"] for r in recs)
        trig = {x for r in recs if r["triggered_subtypes"]
                for x in r["triggered_subtypes"].split(";")}
        p6_harnesses.append({
            "名称": h, "trace数": len(recs), "总步数": st,
            "冗余单元": ru, "意图漂移单元": iu, "低效单元": nu, "总正例单元": au,
            "总正例每百步": round(au / st * 100, 2) if st else 0.0,
            "冗余每百步": round(ru / st * 100, 2) if st else 0.0,
            "意图漂移每百步": round(iu / st * 100, 2) if st else 0.0,
            "低效每百步": round(nu / st * 100, 2) if st else 0.0,
            "触发小类数_out13": len(trig),
        })

    def match_flagship_latest(r: dict) -> list[str]:
        mv, mf, out = r["model_version"].lower(), r["model_family"], []
        if mf == "Claude" and any(t in mv for t in
                                  ("claude-sonnet-5", "claude-opus-5", "claude-fable-5")):
            out.append("Claude 5 / 5.5 系")
        if mf == "GPT" and "gpt-6" in mv:
            out.append("GPT-6 系")
        if mf == "Gemini" and "gemini-4" in mv:
            out.append("Gemini 4 系")
        if mf == "Gemini" and ("gemini-3.8" in mv or "gemini-4" in mv):
            out.append("Gemini 3.8 / 4 系")
        if mf == "DeepSeek" and "v4.1" in mv:
            out.append("DeepSeek V4.1")
        if mf == "GLM" and "glm-5.3" in mv:
            out.append("GLM 5.3 系")
        return out

    p6_models = []
    for mf in ["Claude", "GPT", "Gemini", "DeepSeek", "GLM"]:
        recs = [r for r in records if r["model_family"] == mf]
        st, au = sum(r["steps"] for r in recs), sum(r["pos_units_all"] for r in recs)
        trig = {x for r in recs if r["triggered_subtypes"]
                for x in r["triggered_subtypes"].split(";")}
        p6_models.append({
            "类别": "家族", "名称": mf, "trace数": len(recs), "总步数": st,
            "总正例每百步": round(au / st * 100, 2) if st else 0.0,
            "触发小类数_out13": len(trig),
        })
    fbins = defaultdict(list)
    for r in records:
        for fg in match_flagship_latest(r):
            fbins[fg].append(r)
    for fg in ["GLM 5.3 系", "DeepSeek V4.1", "Claude 5 / 5.5 系",
               "Gemini 3.8 / 4 系", "Gemini 4 系", "GPT-6 系"]:
        recs = fbins[fg]
        st, au = sum(r["steps"] for r in recs), sum(r["pos_units_all"] for r in recs)
        trig = {x for r in recs if r["triggered_subtypes"]
                for x in r["triggered_subtypes"].split(";")}
        p6_models.append({
            "类别": "最新旗舰", "名称": fg, "trace数": len(recs), "总步数": st,
            "总正例每百步": round(au / st * 100, 2) if st else 0.0,
            "触发小类数_out13": len(trig),
        })

    # --- P7 composition / controlled comparison ---------------------------
    h_sub_counts = defaultdict(Counter)
    seg_to_h = {(r["trace_id"], str(r["segment"])): r["harness"] for r in records}
    seg_sub_units = defaultdict(Counter)
    for nid, _, _, _, _ in SUBTYPES_13:
        for tid, seg, _ in clean_global_sub[nid]:
            h_sub_counts[seg_to_h[(tid, seg)]][nid] += 1
            seg_sub_units[(tid, seg)][nid] += 1

    p7_comp = {}
    for h in harness_order:
        p7_comp[h] = {}
        for fkey, codes in [
            ("redundancy", ["1.1", "1.2", "1.3", "1.4", "1.5"]),
            ("intent", ["2.1", "2.2", "2.3"]),
            ("ineff", ["3.1", "3.2", "3.3", "3.5", "3.7"]),
        ]:
            tot = sum(h_sub_counts[h][c] for c in codes)
            p7_comp[h][fkey] = {
                c: (round(h_sub_counts[h][c] / tot * 100, 1) if tot else 0.0)
                for c in codes
            }
            p7_comp[h][f"{fkey}_raw"] = {c: h_sub_counts[h][c] for c in codes}

    p7_ctrl = {}
    for mf, hs in [("Claude", ["Cursor", "GitHub Copilot", "Claude Code"]),
                   ("GPT", ["Pi", "Codex", "Cursor"])]:
        for h in hs:
            recs = [r for r in records if r["model_family"] == mf and r["harness"] == h]
            ine_cnt = Counter({
                c: sum(seg_sub_units[(r["trace_id"], str(r["segment"]))][c] for r in recs)
                for c in ["3.1", "3.2", "3.3", "3.5", "3.7"]
            })
            tot_i = sum(ine_cnt.values())
            has_33 = sum(1 for r in recs
                         if seg_sub_units[(r["trace_id"], str(r["segment"]))]["3.3"] > 0)
            p7_ctrl[f"{mf}|{h}"] = {
                "n": len(recs), "has_33": has_33,
                "pct_33": round(has_33 / len(recs) * 100, 1) if recs else 0.0,
                "ine_shares": {
                    c: (round(ine_cnt[c] / tot_i * 100, 1) if tot_i else 0.0)
                    for c in ["3.1", "3.2", "3.3", "3.5", "3.7"]
                },
            }
    for h, mfs in [("ZCode", ["DeepSeek", "GLM"]),
                   ("Pi", ["Claude", "GPT", "Gemini"]),
                   ("Cursor", ["Claude", "GPT"])]:
        for mf in mfs:
            recs = [r for r in records if r["model_family"] == mf and r["harness"] == h]
            ine_cnt = Counter({
                c: sum(seg_sub_units[(r["trace_id"], str(r["segment"]))][c] for r in recs)
                for c in ["3.1", "3.2", "3.3", "3.5", "3.7"]
            })
            tot_i = sum(ine_cnt.values())
            p7_ctrl[f"{h}|{mf}"] = {
                "n": len(recs),
                "ine_shares": {
                    c: (round(ine_cnt[c] / tot_i * 100, 1) if tot_i else 0.0)
                    for c in ["3.1", "3.2", "3.3", "3.5", "3.7"]
                },
            }
    p7_top_subtypes = top_subtypes_from_comp(p7_comp, harness_order)
    top_21_count = sum(1 for r in p7_top_subtypes if r["top_intent"] == "2.1")

    # --- RQ1 scope ---------------------------------------------------------
    call_op_map = load_call_op_map(
        normalized_index, {r["trace_id"] for r in records}, traces_dir, unit_op_map,
    )
    adj_rows = read_tsv(adjudication_path) if adjudication_path else []
    fp_adj = select_adjudicated_fps(adj_rows, clean_segs)

    res = eval_scope(clean_segs, unit_rows_all, records, call_op_map)
    fam_stats = res["fam_stats"]
    tot_tp = sum(c["TP"] for c in fam_stats.values())
    base_tot_fp = sum(c["FP"] for c in fam_stats.values())
    tot_fn = sum(c["FN"] for c in fam_stats.values())
    tot_fp = base_tot_fp + len(fp_adj)

    # Adjudicated FPs are attributed to task / op / subtype / harness tables.
    add_big, add_task, add_op, add_sub, add_har = (
        Counter(), Counter(), Counter(), Counter(), Counter()
    )
    for r in fp_adj:
        m = meta[(r["trace_id"], r["segment"])]
        add_big[m["task_big"]] += 1
        add_task[m["task_sub"]] += 1
        add_har[canonical_harness(m["harness"])] += 1
        uk = "reply" if r["unit"].startswith("model:") else "tool"
        op, raw = call_op_map.get(r["unit"], ("", ""))
        add_op[classify_op(op, raw, uk)] += 1
        try:
            add_sub[PRED_TO_SUB[r["pred_kind"]]] += 1
        except KeyError:
            raise ValueError(
                f"adjudication row {r.get('uid', '')!r} has unknown pred_kind "
                f"{r.get('pred_kind')!r}"
            ) from None

    # --- P8 ----------------------------------------------------------------
    p8_fam = []
    for fam, label in FAMILY_ROWS:
        c = fam_stats[fam]
        delta = len(fp_adj) if fam == "intent" else 0
        p, rv, f1 = calc_prf(c["TP"], c["FP"] + delta, c["FN"])
        p8_fam.append({
            "大类": label, "fam": fam, "TP": c["TP"], "FP": c["FP"] + delta,
            "FN": c["FN"], "P": p, "R": rv, "F1": f1,
        })

    # --- P9 tasks / ops ----------------------------------------------------
    task_stats = res["task_stats"]
    p9_tasks = []
    for big, sub in TASK_ORDER:
        c = task_stats[sub]
        fp = c["FP"] + add_task.get(sub, 0)
        p, rv, f1 = calc_prf(c["TP"], fp, c["FN"])
        tr_n = sum(1 for r in records if r["task_sub"] == sub)
        p9_tasks.append({
            "大类": big, "任务类型": sub, "trace数": tr_n,
            "TP": c["TP"], "FP": fp, "FN": c["FN"],
            "TN": c["TN"], "R3": c["R3"], "P": p, "R": rv, "F1": f1,
        })
    for name, tr_n, subs, big in [
        ("代码小计", len(code_recs), [s for b, s in TASK_ORDER if b == "代码类"], "代码类"),
        ("办公小计", len(off_recs), [s for b, s in TASK_ORDER if b == "通用办公类"], "通用办公类"),
        ("全部合计", len(records), [s for _, s in TASK_ORDER], None),
    ]:
        tp = sum(task_stats[s]["TP"] for s in subs)
        fp = sum(task_stats[s]["FP"] for s in subs) + (
            len(fp_adj) if big is None else add_big[big]
        )
        fn = sum(task_stats[s]["FN"] for s in subs)
        p, rv, f1 = calc_prf(tp, fp, fn)
        p9_tasks.append({
            "大类": name, "任务类型": name, "trace数": tr_n,
            "TP": tp, "FP": fp, "FN": fn, "P": p, "R": rv, "F1": f1,
        })

    p8_task_big = {}
    for row in p9_tasks:
        key = {"代码小计": "代码类", "办公小计": "办公类", "全部合计": "合计"}.get(row["任务类型"])
        if key:
            p8_task_big[key] = {k: row[k] for k in ("TP", "FP", "FN", "P", "R", "F1")}

    op_stats = res["op_stats"]
    p9_ops = []
    for bkt in OP_BUCKETS:
        c = op_stats[bkt]
        fp = c["FP"] + add_op.get(bkt, 0)
        p, rv, f1 = calc_prf(c["TP"], fp, c["FN"])
        p9_ops.append({
            "操作类型": bkt, "TP": c["TP"], "FP": fp, "FN": c["FN"],
            "TN": c["TN"], "R3": c["R3"], "P": p, "R": rv, "F1": f1,
        })

    # --- P10 subtypes ------------------------------------------------------
    sub_stats = res["sub_stats"]
    p10_subtypes = []
    for nid, name, nat, fam, src in SUBTYPES_13:
        c = sub_stats[nid]
        delta = add_sub.get(nid, 0)
        fb = dict(res["sub_fp_harness"][nid].most_common())
        for r in fp_adj:
            if PRED_TO_SUB[r["pred_kind"]] == nid:
                hn = canonical_harness(meta[(r["trace_id"], r["segment"])]["harness"])
                fb[hn] = fb.get(hn, 0) + 1
        fb = {k: fb[k] for k in sorted(fb, key=lambda x: (-fb[x], x))}
        fnb = dict(res["sub_fn_harness"][nid].most_common())
        p, rv, f1 = calc_prf(c["TP"], c["FP"] + delta, c["FN"])
        p10_subtypes.append({
            "id": nid, "name": name, "family_cn": nat, "family": fam, "src": src,
            "TP": c["TP"], "FP": c["FP"] + delta, "FN": c["FN"],
            "P": p, "R": rv, "F1": f1,
            "fp_by_harness": fb, "fn_by_harness": fnb,
        })

    # --- P11 harnesses -----------------------------------------------------
    har_stats = res["har_stats"]
    har_fam_stats = res["har_fam_stats"]
    p11_harnesses = []
    for h in harness_order:
        c = har_stats[h]
        delta = add_har.get(h, 0)
        p, rv, f1 = calc_prf(c["TP"], c["FP"] + delta, c["FN"])
        se = har_fam_stats[h]["ineff"]
        sr = har_fam_stats[h]["redundancy"]
        si = har_fam_stats[h]["intent"]
        p11_harnesses.append({
            "harness": h, "traces": sum(1 for r in records if r["harness"] == h),
            "TP": c["TP"], "FP": c["FP"] + delta, "FN": c["FN"],
            "P_pct": p, "R_pct": rv, "F1_pct": f1,
            "ine_F1": calc_prf(se["TP"], se["FP"], se["FN"])[2],
            "red_F1": calc_prf(sr["TP"], sr["FP"], sr["FN"])[2],
            "int_R": calc_prf(si["TP"], si["FP"], si["FN"])[1],
            "red_FP": sr["FP"], "red_FN": sr["FN"],
            "ine_FP": se["FP"], "ine_FN": se["FN"],
            "int_FN": si["FN"], "int_FP": si["FP"] + delta,
        })

    # --- P9 derived --------------------------------------------------------
    p9_derived_tasks = []
    for row in p4_tasks:
        all_units = row["all_units"]
        p9_derived_tasks.append({
            "任务类型": row["任务小类"],
            "ineff_share_of_all_units_pct":
                round(row["ineff_units"] / all_units * 100, 1) if all_units else 0.0,
            "red_plus_intent_share_of_all_units_pct":
                round((row["redundancy_units"] + row["intent_units"]) / all_units * 100, 1)
                if all_units else 0.0,
        })
    ops_by_name = {d["操作类型"]: d for d in p9_ops}
    p9_derived = {
        "tasks": p9_derived_tasks,
        "write_exec_share_of_tp_pct":
            round((ops_by_name["写入"]["TP"] + ops_by_name["执行命令"]["TP"]) / tot_tp * 100, 2)
            if tot_tp else 0.0,
    }

    # --- P12 / P14 ---------------------------------------------------------
    p12_fp_buckets, p14_fn_buckets = build_buckets(
        p8_fam, p10_subtypes, tot_fp, tot_fn, res["ineff_yx_fp"],
    )

    tot_p, tot_r, tot_f1 = calc_prf(tot_tp, tot_fp, tot_fn)

    totals = {
        "traces": len(records), "steps": total_steps,
        "code_traces": len(code_recs), "office_traces": len(off_recs),
        "pos_traces": len(records), "pos_units_unique": len(clean_global_all),
        "red_traces": len({(t, s) for t, s, _ in clean_global_fam["redundancy"]}),
        "red_units": len(clean_global_fam["redundancy"]),
        "int_traces": len({(t, s) for t, s, _ in clean_global_fam["intent"]}),
        "int_units": len(clean_global_fam["intent"]),
        "ine_traces": len({(t, s) for t, s, _ in clean_global_fam["ineff"]}),
        "ine_units": len(clean_global_fam["ineff"]),
        "cross_fam_overlap": (
            len(clean_global_fam["redundancy"])
            + len(clean_global_fam["intent"])
            + len(clean_global_fam["ineff"])
            - len(clean_global_all)
        ),
        "red_unann": len(clean_unann),
        "steps_med": all_steps_st["median"],
        "steps_q1": all_steps_st["q1"], "steps_q3": all_steps_st["q3"],
        "turns_valid": all_turns_st["n"],
        "turns_zero": len(records) - all_turns_st["n"],
        "turns_med": all_turns_st["median"],
        "turns_q1": all_turns_st["q1"], "turns_q3": all_turns_st["q3"],
        "rq1_tp": tot_tp, "rq1_fp": tot_fp, "rq1_fn": tot_fn,
        "rq1_tn": res["tn_total"],
        "rq1_p": tot_p, "rq1_r": tot_r, "rq1_f1": tot_f1,
        "rq1_r3": res["r3_total"],
        "rq1_cross_sub_fp": res["cross_sub_fp"],
        "rq1_ineff_yx_fp": res["ineff_yx_fp"],
        "rq1_fp_base": base_tot_fp,
        "rq1_fp_adjudicated_added": len(fp_adj),
    }

    # --- Cross-table validation -------------------------------------------
    validation = build_validation(
        totals, records, p4_tasks, p4_total, p6_harnesses, p11_harnesses,
        p8_fam, p8_task_big, p9_tasks, p9_ops, p10_subtypes, res, fam_stats,
        clean_segs, unit_rows_all, clean_global_all, p12_fp_buckets, p14_fn_buckets,
        harness_set, excluded_harnesses, len(fp_adj),
    )

    # --- P10 reconciliation detail ----------------------------------------
    red_pos_traces = {r["trace_id"] for r in unit_rows_all
                      if r["family"] == "redundancy" and r["result"] in ("TP", "FN")}
    gaps = p10_gaps(clean_segs, unit_rows_all, red_pos_traces)
    p10_tp = sum(r["TP"] for r in p10_subtypes)
    p10_fp = sum(r["FP"] for r in p10_subtypes)
    p10_fn = sum(r["FN"] for r in p10_subtypes)
    p10_reconciliation = {
        "tp_sum": p10_tp, "fp_sum": p10_fp, "fn_sum": p10_fn,
        "tp_gap": gaps["redundancy_TP"] + gaps["ineff_TP"] + gaps["intent_TP"],
        "fn_gap": gaps["redundancy_FN"] + gaps["ineff_FN"] + gaps["intent_FN"],
        "fp_gap": gaps["ineff_FP"] + gaps["redundancy_FP"] + fam_stats["intent"]["FP"],
        "ineff_yx_fp": res["ineff_yx_fp"],
        "gap_detail": dict(gaps),
    }

    payload = {
        "totals": totals,
        "p3_subtypes": p3_subtypes,
        "p3_family_subtotals": p3_family_subtotals,
        "p3_dedup": p3_dedup,
        "p4_tasks": p4_tasks, "p4_code_sub": p4_code_sub,
        "p4_off_sub": p4_off_sub, "p4_total": p4_total,
        "p5_summary": p5_summary, "p5_task_deps": p5_task_deps,
        "p6_harnesses": p6_harnesses, "p6_models": p6_models,
        "p7_comp": p7_comp, "p7_ctrl": p7_ctrl,
        "p7_top_subtypes": p7_top_subtypes,
        "p7_top_21_intent_harness_count": top_21_count,
        "p8_fam": p8_fam, "p8_task_big": p8_task_big,
        "p9_tasks": p9_tasks, "p9_ops": p9_ops, "p9_derived": p9_derived,
        "p10_subtypes": p10_subtypes, "p11_harnesses": p11_harnesses,
        "p12_fp_buckets": p12_fp_buckets, "p14_fn_buckets": p14_fn_buckets,
        "op_fn_read": dict(res["op_fn_examples"]["read"]),
        "p10_reconciliation": p10_reconciliation,
        "validation": validation,
        "excluded_harnesses": excluded_harnesses,
        "trace_records_light": [
            {"task_big": r["task_big"], "task_sub": r["task_sub"],
             "steps": r["steps"], "user_turns_true": r["user_turns_true"]}
            for r in records
        ],
    }

    if verify_canonical:
        assert_canonical(payload, len(fp_adj))

    return payload


def build_validation(totals: dict, records: list[dict], p4_tasks: list[dict],
                     p4_total: dict, p6_harnesses: list[dict],
                     p11_harnesses: list[dict], p8_fam: list[dict],
                     p8_task_big: dict, p9_tasks: list[dict], p9_ops: list[dict],
                     p10_subtypes: list[dict], res: dict, fam_stats: dict,
                     clean_segs: set, unit_rows_all: list[dict],
                     clean_global_all: set, p12: dict, p14: dict,
                     harness_set: set, excluded_harnesses: dict,
                     adjudicated_fp: int) -> dict:
    """Internal cross-table invariants plus the canonical expected values."""
    total_steps = totals["steps"]

    trace_sums = {
        "p4_tasks": sum(t["trace数"] for t in p4_tasks),
        "clean_records": len(records),
        "p6_harnesses": sum(h["trace数"] for h in p6_harnesses),
        "p11_harnesses": sum(h["traces"] for h in p11_harnesses),
    }

    def prf_tuple(rows: list[dict]) -> tuple[int, int, int]:
        return (sum(r["TP"] for r in rows), sum(r["FP"] for r in rows),
                sum(r["FN"] for r in rows))

    p8_tuple = prf_tuple(p8_fam)
    leaf_p9 = [r for r in p9_tasks if r["任务类型"] not in ("代码小计", "办公小计", "全部合计")]
    p9_leaf_tuple = prf_tuple(leaf_p9)
    p9_ops_tuple = prf_tuple(p9_ops)
    p11_tuple = prf_tuple(p11_harnesses)
    big_tuple = (p8_task_big["合计"]["TP"], p8_task_big["合计"]["FP"],
                 p8_task_big["合计"]["FN"])
    totals_tuple = (totals["rq1_tp"], totals["rq1_fp"], totals["rq1_fn"])

    red_pos_traces = {r["trace_id"] for r in unit_rows_all
                      if r["family"] == "redundancy" and r["result"] in ("TP", "FN")}
    gaps = p10_gaps(clean_segs, unit_rows_all, red_pos_traces)
    p10_tp = sum(r["TP"] for r in p10_subtypes)
    p10_fp = sum(r["FP"] for r in p10_subtypes)
    p10_fn = sum(r["FN"] for r in p10_subtypes)
    tp_gap = gaps["redundancy_TP"] + gaps["ineff_TP"] + gaps["intent_TP"]
    fn_gap = gaps["redundancy_FN"] + gaps["ineff_FN"] + gaps["intent_FN"]
    fp_gap = gaps["ineff_FP"] + gaps["redundancy_FP"] + fam_stats["intent"]["FP"]

    validation = {
        "trace_sums_consistent": len(set(trace_sums.values())) == 1,
        "p4_units_match_dedup": p4_total["all_units"] == len(clean_global_all),
        "cross_table_tp_fp_fn_equal": len(
            {p8_tuple, p9_leaf_tuple, p9_ops_tuple, p11_tuple, big_tuple, totals_tuple}
        ) == 1,
        "p8_task_big_matches_leaf": big_tuple == p9_leaf_tuple,
        "p10_tp_reconciled": p10_tp + tp_gap == totals["rq1_tp"],
        "p10_fn_reconciled": p10_fn + fn_gap == totals["rq1_fn"],
        "p10_fp_plus_yx_equals_total":
            p10_fp + res["ineff_yx_fp"] == totals["rq1_fp"],
        "p10_fp_reconciled":
            p10_fp + res["ineff_yx_fp"] + fp_gap == totals["rq1_fp"],
        "p12_buckets_sum_to_fp": p12["bucket_sum"] == totals["rq1_fp"],
        "p14_buckets_sum_to_fn": p14["bucket_sum"] == totals["rq1_fn"],
        "p12_bucket_pct_sum_100": abs(sum(
            p12[k]["pct"] for k in
            ("bucket1_ineff", "bucket2_redundancy_11_12",
             "bucket3_redundancy_13_15_intent")
        ) - 100.0) <= 0.2,
        "p14_bucket_pct_sum_100": abs(sum(
            p14[k]["pct"] for k in
            ("bucket1_redundancy", "bucket2_intent", "bucket3_ineff")
        ) - 100.0) <= 0.2,
        "excluded_harnesses_only_known": set(excluded_harnesses) <= EXCLUDED_HARNESSES,
    }
    validation["all_passed"] = all(validation.values())

    validation.update({
        "harness_count_11": len(harness_set) == HARNESS_COUNT,
        "no_specstory_in_records": not (harness_set & EXCLUDED_HARNESSES),
        "traces_842": totals["traces"] == CANONICAL_842["traces"],
        "steps_132200": totals["steps"] == CANONICAL_842["steps"],
        "harness_values_unique_11": len({r["harness"] for r in p11_harnesses}) == HARNESS_COUNT,
        "canonical_traces_842": totals["traces"] == CANONICAL_842["traces"],
        "canonical_steps_132200": totals["steps"] == CANONICAL_842["steps"],
        "canonical_harness_count_11": len(harness_set) == CANONICAL_842["harnesses"],
        "canonical_pos_units_unique_11617":
            totals["pos_units_unique"] == CANONICAL_842["pos_units_unique"],
        "canonical_tp_10997": totals["rq1_tp"] == CANONICAL_842["tp"],
        "canonical_fp_335": totals["rq1_fp"] == CANONICAL_842["fp"],
        "canonical_fn_492": totals["rq1_fn"] == CANONICAL_842["fn"],
        "canonical_p_97_04": totals["rq1_p"] == CANONICAL_842["p"],
        "canonical_r_95_72": totals["rq1_r"] == CANONICAL_842["r"],
        "canonical_f1_96_38": totals["rq1_f1"] == CANONICAL_842["f1"],
        "canonical_adjudicated_fp_41": adjudicated_fp == CANONICAL_842["adjudicated_fp"],
    })
    validation["canonical_all_passed"] = all(
        v for k, v in validation.items()
        if k not in ("all_passed", "canonical_all_passed")
        and k not in _INTERNAL_VALIDATION_KEYS
    )
    return validation


_INTERNAL_VALIDATION_KEYS = frozenset({
    "trace_sums_consistent", "p4_units_match_dedup", "cross_table_tp_fp_fn_equal",
    "p8_task_big_matches_leaf", "p10_tp_reconciled", "p10_fn_reconciled",
    "p10_fp_plus_yx_equals_total", "p10_fp_reconciled",
    "p12_buckets_sum_to_fp", "p14_buckets_sum_to_fn",
    "p12_bucket_pct_sum_100", "p14_bucket_pct_sum_100",
    "excluded_harnesses_only_known", "all_passed", "canonical_all_passed",
})


def assert_canonical(payload: dict, adjudicated_fp: int) -> None:
    """Raise with a readable list of failures if the canonical 842 gate fails."""
    validation = payload["validation"]
    failures = [k for k, v in validation.items()
                if k not in ("all_passed", "canonical_all_passed") and not v]
    totals = payload["totals"]
    if failures:
        raise AssertionError(
            "canonical 842 verification failed: "
            + ", ".join(failures)
            + " | totals="
            + json.dumps({k: totals[k] for k in
                          ("traces", "steps", "pos_units_unique", "rq1_tp",
                           "rq1_fp", "rq1_fn", "rq1_p", "rq1_r", "rq1_f1")},
                         ensure_ascii=False)
            + f" | adjudicated_fp={adjudicated_fp}"
        )


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Recompute the canonical 842-trace / 11-harness / "
                    "13-subtype closing v3.3 benchmark tables.",
    )
    ap.add_argument("--data-dir",
                    help="root with release/{manifest,labels,normalized-index}, "
                         "score/{units,adjudication_73}, "
                         "tables/trace_metadata_842.csv, optional traces/")
    ap.add_argument("--manifest", help="override: release manifest.tsv")
    ap.add_argument("--labels", help="override: labels_closing_v2.tsv")
    ap.add_argument("--units", help="override: score units.tsv")
    ap.add_argument("--adjudication", help="override: adjudication_73.tsv")
    ap.add_argument("--metadata", help="override: trace metadata CSV")
    ap.add_argument("--normalized-index", help="override: normalized-index.json")
    ap.add_argument("--traces-dir",
                    help="unpacked trace root for relative events_path values")
    ap.add_argument("--unit-op-map",
                    help="optional TSV unit,operation,tool_name_raw precomputed map")
    ap.add_argument("--out-json", help="write the full payload JSON here")
    ap.add_argument("--out-tables-dir", help="optional directory for CSV exports")
    ap.add_argument("--verify-closing-assertions",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="hard canonical gate (default: on unless --allow-subset)")
    ap.add_argument("--allow-subset", action="store_true",
                    help="compute synthetic/subset inputs without the 842 gate")
    return ap.parse_args(argv)


def resolve_inputs(args: argparse.Namespace) -> dict:
    """Resolve ``--data-dir`` defaults and explicit overrides."""
    root = Path(args.data_dir) if args.data_dir else None

    def pick(explicit: str | None, rel: str, *, required: bool) -> Path | None:
        if explicit:
            path = Path(explicit)
            if not path.exists():
                raise SystemExit(f"input not found: {path}")
            return path
        if root is not None:
            path = root / rel
            if path.exists():
                return path
            if required:
                raise SystemExit(f"input not found: {path}")
            return None
        if required:
            raise SystemExit(
                f"missing required input {rel}: pass --data-dir or an explicit flag"
            )
        return None

    traces_dir = Path(args.traces_dir) if args.traces_dir else None
    if traces_dir is None and root is not None and (root / "traces").is_dir():
        traces_dir = root / "traces"

    return {
        "manifest": pick(args.manifest, "release/manifest.tsv", required=True),
        "labels": pick(args.labels, "release/labels.tsv", required=True),
        "units": pick(args.units, "score/units.tsv", required=True),
        "adjudication": pick(args.adjudication, "score/adjudication_73.tsv", required=False),
        "metadata": pick(args.metadata, "tables/trace_metadata_842.csv", required=True),
        "normalized_index": pick(args.normalized_index, "release/normalized-index.json",
                                 required=False),
        "traces_dir": traces_dir,
        "unit_op_map": Path(args.unit_op_map) if args.unit_op_map else None,
        "out_json": Path(args.out_json) if args.out_json else None,
        "out_tables_dir": Path(args.out_tables_dir) if args.out_tables_dir else None,
        "allow_subset": args.allow_subset,
        "verify": (args.verify_closing_assertions
                   if args.verify_closing_assertions is not None
                   else not args.allow_subset),
    }


def export_tables(payload: dict, out_dir: Path) -> list[Path]:
    """Write the five flat result tables as UTF-8 CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(name: str, rows: list[dict], fields: list[str]) -> Path:
        path = out_dir / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore", restval="",
                               lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return path

    written = [
        write("p8_fam.csv", payload["p8_fam"],
              ["大类", "fam", "TP", "FP", "FN", "P", "R", "F1"]),
        write("p9_tasks.csv", payload["p9_tasks"],
              ["大类", "任务类型", "trace数", "TP", "FP", "FN", "TN", "R3",
               "P", "R", "F1"]),
        write("p9_ops.csv", payload["p9_ops"],
              ["操作类型", "TP", "FP", "FN", "TN", "R3", "P", "R", "F1"]),
        write("p10_subtypes.csv", payload["p10_subtypes"],
              ["id", "name", "family_cn", "family", "src", "TP", "FP", "FN",
               "P", "R", "F1"]),
        write("p11_harnesses.csv", payload["p11_harnesses"],
              ["harness", "traces", "TP", "FP", "FN", "P_pct", "R_pct",
               "F1_pct", "ine_F1", "red_F1", "int_R", "red_FP", "red_FN",
               "ine_FP", "ine_FN", "int_FN", "int_FP"]),
    ]
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = resolve_inputs(args)
    if paths["verify"] and paths["adjudication"] is None:
        raise SystemExit("canonical verification needs --adjudication")
    if paths["verify"] and paths["normalized_index"] is None and paths["unit_op_map"] is None:
        raise SystemExit("canonical verification needs --normalized-index")

    payload = compute_benchmark(
        paths["manifest"], paths["labels"], paths["units"], paths["adjudication"],
        paths["metadata"], paths["normalized_index"], paths["traces_dir"],
        paths["unit_op_map"], verify_canonical=paths["verify"],
    )

    if paths["out_json"]:
        paths["out_json"].parent.mkdir(parents=True, exist_ok=True)
        paths["out_json"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    if paths["out_tables_dir"]:
        export_tables(payload, paths["out_tables_dir"])

    totals = payload["totals"]
    print(
        f"traces={totals['traces']} steps={totals['steps']} "
        f"harnesses={len(payload['p11_harnesses'])} "
        f"pos_units={totals['pos_units_unique']}"
    )
    print(
        f"TP={totals['rq1_tp']} FP={totals['rq1_fp']} FN={totals['rq1_fn']} "
        f"P={totals['rq1_p']} R={totals['rq1_r']} F1={totals['rq1_f1']}"
    )
    if paths["out_json"]:
        print(f"wrote {paths['out_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
