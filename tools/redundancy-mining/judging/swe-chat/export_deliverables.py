"""Turn the judged library into collaborator-ready deliverables.

Read-only over judgments.sqlite, scoped to one prompt_hash so rows from
retired protocols never mix in. Writes five files under <out>/deliverables:
redundant_segments.csv / borderline_segments.csv / session_rollup.csv /
summary.json / README.md. The main set = segments both passes confirmed,
C1, non-trivial, with overlapping member_turns; per window, each pass-1
candidate pairs with the pass-2 candidate of largest turn intersection
(empty intersection fails, ties go to the smaller seg_index, each pass-2
candidate pairs once). No product imports, no network, pure stdlib.

Usage::

    py -3.13 export_deliverables.py [--out DIR] [--hash H] [--dest DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"
CURRENT_HASH = "e7f4cd61a7c71cbe"
KAPPA_MIN_GRID = (0, 200, 1000, 5000)
PROTOCOL_DOC = "SWE-chat/冗余定义与判定协议.md"
MAX_RENDERED_EVENTS = 34

# CSV column order for the segment files (borderline appends only_pass).
MAIN_COLUMNS = ("window_id", "window_kind", "session_id", "repo_id", "agent", "model_stamp",
                "first_timestamp", "last_timestamp", "span_start", "span_end", "member_turns",
                "R", "R_pass2", "r_disputed", "turn_jaccard", "B", "C", "D", "demand_reason",
                "harm_cooccurred", "kappa_emit", "kappa_carry", "kappa_carry_cost_1_0",
                "kappa_carry_cost_0_1", "n_after", "origin_node", "mechanism", "evidence",
                "evidence_turns", "missing_evidence", "gate_flags", "matches_raw_trace")
ROLLUP_COLUMNS = ("session_id", "repo_id", "agent", "model_stamp", "n_windows_in_domain",
                  "n_windows_with_redundancy", "n_segments", "kappa_emit_total",
                  "kappa_carry_total", "first_timestamp", "last_timestamp", "R_counts")
JSON_ARRAY_FIELDS = ("member_turns", "evidence_turns", "missing_evidence", "gate_flags")

def _loads(text, default):
    """JSON-array columns are stored as compact JSON text; NULL means absent."""
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default

def _pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    r = p * (len(vals) - 1)
    lo = int(r)
    if lo >= len(vals) - 1:
        return vals[-1]
    return vals[lo] + (vals[lo + 1] - vals[lo]) * (r - lo)

def _jaccard(a, b):
    if not a and not b:
        return None
    return len(a & b) / len(a | b)

def _dist(rows, field):
    return dict(Counter(r[field] if r[field] is not None else "null" for r in rows))

def _rate(n, d):
    return {"n": n, "d": d, "rate": round(n / d, 4) if d else None}

def _pct_str(x):
    return "N/A" if x is None else f"{x * 100:.1f}%"

def load_segments(conn, h) -> list[dict]:
    """Every stored segment for the hash, window_kind joined in from cohort."""
    kinds = dict(conn.execute("SELECT window_id, window_kind FROM cohort"))
    cur = conn.execute("SELECT * FROM segment WHERE prompt_hash=?"
                       " ORDER BY window_id, pass_no, seg_index", (h,))
    cols = [d[0] for d in cur.description]
    segs = [dict(zip(cols, row)) for row in cur.fetchall()]
    for s in segs:
        s["window_kind"] = kinds.get(s["window_id"], "")
    return segs

def _candidates(rows):
    return [r for r in rows if r["status"] == "confirmed" and r["C"] == "C1" and not r["trivial"]]

def _pair_window(pass_rows):
    """Pair a window's pass-1/pass-2 candidates. Returns (pairs, only1, only2)."""
    a_list = _candidates(pass_rows.get(1, []))
    b_list = _candidates(pass_rows.get(2, []))
    used_a, used_b, pairs = set(), set(), []
    for ia, a in enumerate(a_list):
        a_turns = set(_loads(a["member_turns"], []))
        best, best_score = None, 0
        for ib, b in enumerate(b_list):
            if ib in used_b:
                continue
            score = len(a_turns & set(_loads(b["member_turns"], [])))
            # b_list is seg_index-ordered, so a tie keeps the earlier b.
            if score and (best is None or score > best_score):
                best, best_score = ib, score
        if best is None:
            continue
        used_a.add(ia)
        used_b.add(best)
        pairs.append((a, b_list[best]))
    only1 = [a for ia, a in enumerate(a_list) if ia not in used_a]
    only2 = [b for ib, b in enumerate(b_list) if ib not in used_b]
    return pairs, only1, only2

def _pair_row(a, b):
    """Main-set row: pass-1 fields plus the pass-2 comparison."""
    row = dict(a)
    row["r_disputed"] = 1 if a["R"] != b["R"] else 0
    row["R_pass2"] = b["R"] if a["R"] != b["R"] else ""
    row["turn_jaccard"] = _jaccard(set(_loads(a["member_turns"], [])),
                                   set(_loads(b["member_turns"], [])))
    return row

def _borderline_row(seg, only_pass):
    row = dict(seg)
    row.update({"R_pass2": "", "r_disputed": "", "turn_jaccard": "", "only_pass": only_pass})
    return row

def _csv_values(row, columns):
    """One dict as a CSV row: JSON arrays to ';'-joined text, bare newlines in free text to spaces."""
    out = []
    for f in columns:
        v = row.get(f)
        if f in JSON_ARRAY_FIELDS:
            out.append(";".join(str(x) for x in _loads(v, [])))
        elif isinstance(v, str) and ("\n" in v or "\r" in v):
            out.append(v.replace("\r", " ").replace("\n", " "))
        elif v is None:
            out.append("")
        else:
            out.append(v)
    return out

def write_csv(path, columns, rows) -> int:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow(_csv_values(r, columns))
    return len(rows)

def build_rollup(conn, main_rows) -> list[dict]:
    """One row per session holding >= 1 main-set segment, kappa_carry_total desc."""
    by_session = {}
    for r in main_rows:
        by_session.setdefault(r["session_id"], []).append(r)
    rows = []
    for sid, rs in by_session.items():
        n_in_domain = conn.execute("SELECT COUNT(*) FROM cohort WHERE session_id=? AND in_domain=1",
                                   (sid,)).fetchone()[0]
        r_counts = Counter(r["R"] or "null" for r in rs)
        rows.append({
            "session_id": sid,
            "repo_id": rs[0]["repo_id"] or "",
            "agent": rs[0]["agent"] or "",
            "model_stamp": rs[0]["model_stamp"] or "",
            "n_windows_in_domain": n_in_domain,
            "n_windows_with_redundancy": len({r["window_id"] for r in rs}),
            "n_segments": len(rs),
            "kappa_emit_total": round(sum(r["kappa_emit"] or 0 for r in rs), 4),
            "kappa_carry_total": round(sum(r["kappa_carry"] or 0 for r in rs), 4),
            "first_timestamp": min((r["first_timestamp"] for r in rs if r["first_timestamp"]), default=""),
            "last_timestamp": max((r["last_timestamp"] for r in rs if r["last_timestamp"]), default=""),
            "R_counts": ";".join(f"{k}={v}" for k, v in sorted(r_counts.items())),
        })
    rows.sort(key=lambda r: r["kappa_carry_total"], reverse=True)
    return rows

def build_summary(conn, h, main_rows, borderline, segs, db_path) -> dict:
    domain = dict(conn.execute("SELECT window_id, window_kind FROM cohort WHERE in_domain=1"))
    n_domain = len(domain)
    judged = {}
    for w, p in conn.execute("SELECT window_id, pass_no FROM judgment_call WHERE prompt_hash=?", (h,)):
        if w in domain:
            judged.setdefault(w, set()).add(p)
    both = {w for w, ps in judged.items() if ps >= {1, 2}}
    flagged = {s["window_id"] for s in segs if s["status"] in ("confirmed", "undecidable")}
    upper = {w for w in both if w in flagged}
    # Windows, not segments. 108 windows hold more than one main-set segment,
    # so counting segments over a window denominator read 5.56% where the
    # window-level rate is 4.70%.
    main_windows = {r["window_id"] for r in main_rows}
    main_by_kind = Counter(domain.get(w, "?") for w in main_windows)
    main_segments_by_kind = Counter(r["window_kind"] or "?" for r in main_rows)
    both_by_kind = Counter(domain.get(w, "?") for w in both)
    judged_by_kind = Counter(domain.get(w, "?") for w in judged)
    upper_by_kind = Counter(domain.get(w, "?") for w in upper)

    coverage = {
        "domain_windows": n_domain,
        "domain_by_kind": dict(Counter(domain.values())),
        "windows_judged": len(judged),
        "judged_by_kind": dict(judged_by_kind),
        "windows_both_passes": len(both),
        "both_by_kind": dict(both_by_kind),
        "complete": len(both) == n_domain,
        # A count plus a sample. The full list is 10k 64-char ids on a partial
        # run, which made summary.json 764 KB of window ids and nothing else.
        "windows_missing_count": n_domain - len(both),
        "windows_missing_sample": sorted(set(domain) - both)[:20],
    }

    # Both bounds are window rates: a window counts once however many segments
    # it holds. Lower = in the main set; upper = either pass called any segment
    # confirmed or undecidable, so it carries every R0 and is very loose.
    redundancy_rate = {"unit": "windows"}
    for k in ("candidate", "control"):
        d = both_by_kind.get(k, 0)
        redundancy_rate[k] = {
            "lower": _rate(main_by_kind.get(k, 0), d),
            "upper": _rate(upper_by_kind.get(k, 0), d),
            "main_set_segments": main_segments_by_kind.get(k, 0),
        }

    axes = {
        "R": _dist(main_rows, "R"),
        "C": _dist(main_rows, "C"),
        "D": _dist(main_rows, "D"),
        "demand_reason": _dist(main_rows, "demand_reason"),
        "origin_node": dict(Counter((r["origin_node"] or "null")[:40] for r in main_rows)),
    }

    emit = [r["kappa_emit"] for r in main_rows if r["kappa_emit"] is not None]
    carry = [r["kappa_carry"] for r in main_rows if r["kappa_carry"] is not None]
    totals = [(r["kappa_emit"] or 0) + (r["kappa_carry"] or 0) for r in main_rows]
    n = len(main_rows)
    kappa = {
        "kappa_emit_median": _pct(emit, 0.5),
        "kappa_emit_p90": _pct(emit, 0.9),
        "kappa_emit_max": max(emit) if emit else None,
        "kappa_emit_sum": round(sum(emit), 4),
        "kappa_carry_median": _pct(carry, 0.5),
        "kappa_carry_p90": _pct(carry, 0.9),
        "kappa_carry_max": max(carry) if carry else None,
        "kappa_carry_sum": round(sum(carry), 4),
        "kappa_min_sensitivity": {str(k): {
            "share_below": round(sum(1 for t in totals if t < k) / n, 4) if n else None,
            "segments_remaining": sum(1 for t in totals if t >= k)}
            for k in KAPPA_MIN_GRID},
    }

    n_disputed = sum(1 for r in main_rows if r["r_disputed"])
    jaccards = [r["turn_jaccard"] for r in main_rows if r["turn_jaccard"] is not None]
    disputes = {
        "r_disputed": n_disputed,
        "r_disputed_share": round(n_disputed / n, 4) if n else None,
        "turn_jaccard_median": _pct(jaccards, 0.5),
        "borderline_segments": len(borderline),
    }

    flags = Counter()
    for r in main_rows:
        for f in _loads(r["gate_flags"], []):
            flags[f] += 1
    raw = [r["matches_raw_trace"] for r in main_rows if r["matches_raw_trace"] is not None]
    gates = {
        "segments_total": n,
        "gate_flag_counts": dict(flags),
        "gate_flag_shares": {k: round(v / n, 4) for k, v in flags.items()} if n else {},
        "matches_raw_trace_share": round(sum(raw) / len(raw), 4) if raw else None,
    }
    # Segments machine check 7 removed. They are gone from main_rows by then --
    # the gate sets status='undecidable' -- so without this the deliverable
    # would not say that anything had been taken out. R_before_gate is NULL on
    # every row the gate did not touch, and absent entirely if it never ran.
    if any(c[1] == "R_before_gate" for c in conn.execute("PRAGMA table_info(segment)")):
        removed = conn.execute(
            "SELECT R_before_gate, COUNT(*) FROM segment WHERE prompt_hash=?"
            " AND R_before_gate IS NOT NULL GROUP BY 1", (h,)).fetchall()
        gates["contradiction_gate"] = {
            "applied": True,
            "segments_removed": sum(c for _r, c in removed),
            "removed_by_original_R": {r: c for r, c in removed},
        }
    else:
        gates["contradiction_gate"] = {"applied": False, "segments_removed": 0}

    protocol = sorted({row[0] for row in conn.execute(
        "SELECT DISTINCT protocol_version FROM judgment_call"
        " WHERE prompt_hash=? AND protocol_version IS NOT NULL", (h,))})

    return {
        "prompt_hash": h,
        "protocol_version": protocol[0] if len(protocol) == 1 else (protocol or None),
        "generated_from": str(db_path),
        "coverage": coverage,
        "redundancy_rate": redundancy_rate,
        "axes": axes,
        "kappa": kappa,
        "disputes": disputes,
        "gates": gates,
        "volume": {
            "segments_stored": len(segs),
            "undecidable_share": (round(sum(1 for s in segs if s["status"] == "undecidable")
                                        / len(segs), 4) if segs else None),
        },
    }

def build_readme(summary, db_path) -> str:
    cov = summary["coverage"]
    dom = cov["domain_by_kind"]
    h = summary["prompt_hash"]
    return f"""# SWE-chat 冗余判定交付物

从判定库 `{summary["generated_from"]}` 导出的合作者交付物：判定域 {cov["domain_windows"]} 个窗口
（candidate {dom.get("candidate", 0)} / control {dom.get("control", 0)}），每窗两次独立判定
（pass 1 温度 0.0 / pass 2 温度 0.3）。判定协议见 `{PROTOCOL_DOC}`。

**主交付集** = 两判都 `confirmed` ∧ `C1` ∧ 非 trivial ∧ `member_turns` 有交集（交集最大者配对、
`seg_index` 小的优先、空交集不配对）。R 不一致仍进主集，标 `r_disputed`。

## 主要结果

**冗余率按窗口计**（一个窗口无论含几个段都只计一次）：

| | 下界（主交付集） | 上界（任一判 confirmed 或 undecidable） | 主交付集段数 |
|---|---:|---:|---:|
| candidate（负反馈邻域） | **{_pct_str(summary["redundancy_rate"]["candidate"]["lower"]["rate"])}**（{summary["redundancy_rate"]["candidate"]["lower"]["n"]}/{summary["redundancy_rate"]["candidate"]["lower"]["d"]}） | {_pct_str(summary["redundancy_rate"]["candidate"]["upper"]["rate"])} | {summary["redundancy_rate"]["candidate"]["main_set_segments"]} |
| control（背景对照） | **{_pct_str(summary["redundancy_rate"]["control"]["lower"]["rate"])}**（{summary["redundancy_rate"]["control"]["lower"]["n"]}/{summary["redundancy_rate"]["control"]["lower"]["d"]}） | {_pct_str(summary["redundancy_rate"]["control"]["upper"]["rate"])} | {summary["redundancy_rate"]["control"]["main_set_segments"]} |

下界是**保守口径**：证据不足一律判不可判定，不判冗余。上界含全部 R0，很松，只作区间上沿。

## 产物

- `redundant_segments.csv` 主交付集，一行一段，按 `kappa_carry` 降序；字段取 pass 1，附 pass 2 比对。
- `borderline_segments.csv` 只被一判命中的段，标 `only_pass`（1/2），不进主集。
- `session_rollup.csv` 会话级汇总（含 ≥1 主交付集段的会话），按 `kappa_carry_total` 降序。
- `summary.json` 覆盖率、冗余率上下界、四轴分布、κ_min 敏感性、争议与门控。
- `README.md` 本文件。
- `morphology.csv` 每段的形态标签（由 `morphology.py` 另行生成，须先跑完本脚本）。

## 字段（redundant_segments.csv）

| 字段 | 含义 |
|---|---|
| `window_id` / `window_kind` / `session_id` / `repo_id` / `agent` / `model_stamp` | 窗口 ID（candidate/control）、会话、仓库、harness、模型戳 |
| `span_start` / `span_end` / `member_turns` | 段的可读起止 turn 与成员 turn 清单（分号分隔） |
| `R` | 冗余类别：R1 无效果 / R2 效果未被消费 / R3 产物未入交付 / R4 交付但不在目标内；R0 与 R4_undecidable 不可判定 |
| `C` | 归责主体：C1 agent 自身 / C2 需求侧 / C3 环境或框架（主口径只取 C1） |
| `D` | 后果：D1 纯消耗 / D2 挤占 / D3 污染（D3 须有证据链） |
| `kappa_emit` / `kappa_carry` | 成本轴：κ_emit = 段发射成本（≈ wasted_tokens）；κ_carry = κ_emit × n_after（携带成本） |
| `R_pass2` / `r_disputed` / `turn_jaccard` | 两判 R 是否不一致、pass 2 的 R、两判 member_turns 的 Jaccard |
| `gate_flags` / `matches_raw_trace` | 机检标记；evidence 能否回溯到原始 trace |

## 复核 SQL（连库须带 prompt_hash 过滤）

```sql
-- 1. 查某会话的所有段
SELECT * FROM segment WHERE prompt_hash='{h}' AND session_id='<session_id>';
-- 2. 按 R 类统计
SELECT R, COUNT(*) n FROM segment WHERE prompt_hash='{h}' GROUP BY R ORDER BY n DESC;
-- 3. κ_carry 最大的 20 个段
SELECT window_id, session_id, span_start, span_end, kappa_carry
FROM segment WHERE prompt_hash='{h}' AND kappa_carry IS NOT NULL
ORDER BY kappa_carry DESC LIMIT 20;
```

## 限制

- 同模型双判一致率 ≠ 人际 κ：双判测稳定性不测正确性（正确性由协议 §8 校准集给出）。
- R0 / `R4_undecidable` 占比 {_pct_str(summary["volume"]["undecidable_share"])}；R0 > 30% 触发协议复审。
- 渲染截断（≤{MAX_RENDERED_EVENTS} 事件，保头 14 + 保尾 18 + 全部 user_prompt）的信息损失：主交付集 {_pct_str(summary["gates"]["matches_raw_trace_share"])} 的 evidence 可回溯原始 trace。
- 对照臂样本量：{dom.get("control", 0)} 窗，只回答「负反馈邻域之外是否同样普遍」。
- 机检 7（判官自述与坐标矛盾）已移除 {summary["gates"]["contradiction_gate"]["segments_removed"]} 条段
  （`applied={summary["gates"]["contradiction_gate"]["applied"]}`）。这类段两判会同时判错，合取门拦不住，
  只能靠文本自洽性检出；被移除的原 R 保留在 `segment.R_before_gate`，可复算。
- **R 轴分布不可照面值使用**：实测 R1 占 confirmed 段约九成，其中包含本应记为 R2（产物未被消费）
  或 R3（产物未入交付）的段——判官倾向把 R1 当作"浪费"的统称。二值结论（冗余/非冗余）不受影响。
"""

def build(conn, h, dest, db_path):
    segs = load_segments(conn, h)
    per = {}
    for s in segs:
        per.setdefault(s["window_id"], {}).setdefault(s["pass_no"], []).append(s)

    main_rows, borderline = [], []
    for w, pass_rows in per.items():
        pairs, only1, only2 = _pair_window(pass_rows)
        main_rows.extend(_pair_row(a, b) for a, b in pairs)
        borderline.extend(_borderline_row(s, 1) for s in only1)
        borderline.extend(_borderline_row(s, 2) for s in only2)

    main_rows.sort(key=lambda r: r["kappa_carry"] if r["kappa_carry"] is not None else float("-inf"),
                   reverse=True)
    summary = build_summary(conn, h, main_rows, borderline, segs, db_path)
    dest.mkdir(parents=True, exist_ok=True)
    counts = {
        "redundant_segments.csv": write_csv(dest / "redundant_segments.csv", MAIN_COLUMNS, main_rows),
        "borderline_segments.csv": write_csv(dest / "borderline_segments.csv",
                                             MAIN_COLUMNS + ("only_pass",), borderline),
        "session_rollup.csv": write_csv(dest / "session_rollup.csv",
                                        ROLLUP_COLUMNS, build_rollup(conn, main_rows)),
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with open(dest / "summary.json", "w", encoding="utf-8") as f:
        f.write(summary_text)
    counts["summary.json"] = summary_text.count("\n")
    readme_text = build_readme(summary, db_path)
    with open(dest / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_text)
    counts["README.md"] = readme_text.count("\n")
    return counts, summary

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="directory holding judgments.sqlite")
    ap.add_argument("--hash", default=CURRENT_HASH, help="prompt_hash to scope every query to")
    ap.add_argument("--dest", default=None, help="deliverable output dir (default <out>/deliverables)")
    args = ap.parse_args(argv)
    # CJK output + GBK Windows console would raise UnicodeEncodeError mid-print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(args.out)
    db_path = out_dir / JUDGMENTS_DB
    dest = Path(args.dest) if args.dest else out_dir / "deliverables"
    conn = sqlite3.connect("file:" + db_path.as_posix() + "?mode=ro", uri=True)
    try:
        counts, summary = build(conn, args.hash, dest, db_path)
    finally:
        conn.close()
    print(json.dumps({"dest": str(dest), "prompt_hash": summary["prompt_hash"],
                      "written": counts}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
