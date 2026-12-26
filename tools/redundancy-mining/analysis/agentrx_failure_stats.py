"""Recompute every number cited in agentrx-redundancy-failure.md.

Read-only reporting script over an AgentRx recall bundle produced by
``mining/agentrx/agentrx_miner.py``. It never writes to the bundle: the
database is opened with ``mode=ro``.

Usage:
    python agentrx_failure_stats.py --bundle-dir <dir containing candidates.sqlite>
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
from collections import Counter
from pathlib import Path

INDEPENDENT_RULES = (
    "S1.repeated_step_content",
    "S2.repeated_tool_call",
    "S3.repeated_delegation",
    "S4.tool_error",
    "S5.self_correction_text",
    "S6.ledger_in_loop",
    "S7.ledger_no_progress",
    "S8.user_pushback",
)
REPEAT_RULES = (
    "S1.repeated_step_content",
    "S2.repeated_tool_call",
    "S3.repeated_delegation",
)
LOOP_KEYWORD_SQL = (
    "lower(step_reason) LIKE '%loop%' OR lower(step_reason) LIKE '%repeat%' "
    "OR lower(step_reason) LIKE '%again%' OR lower(step_reason) LIKE '% same %'"
)


def connect_readonly(bundle_dir: Path) -> sqlite3.Connection:
    db_path = bundle_dir / "candidates.sqlite"
    if not db_path.is_file():
        raise SystemExit(f"candidates.sqlite not found in {bundle_dir}")
    uri = "file:" + db_path.resolve().as_posix() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def section(title: str) -> None:
    print(f"\n===== {title} =====")


def run(conn: sqlite3.Connection) -> None:
    def rows(query: str, *args: object) -> list[sqlite3.Row]:
        return conn.execute(query, args).fetchall()

    section("规模")
    for table in ("trajectory", "event", "window", "signal_hit", "failure_annotation"):
        print(table, rows(f"SELECT COUNT(*) c FROM {table}")[0]["c"])

    section("根因类别 (is_root_cause=1, 按 split)")
    for r in rows(
        """SELECT f.failure_category cat, t.split, COUNT(*) n
           FROM failure_annotation f JOIN trajectory t USING(trajectory_id)
           WHERE f.is_root_cause=1 GROUP BY cat, t.split ORDER BY n DESC, cat"""
    ):
        print(f"{r['n']:3d}  {r['split']:12s}  {r['cat']}")

    section("全部 failure 类别 (n=334)")
    for r in rows(
        """SELECT failure_category cat, COUNT(*) n, SUM(is_root_cause) rc
           FROM failure_annotation GROUP BY cat ORDER BY n DESC, cat"""
    ):
        print(f"{r['n']:3d} (root {r['rc']:2d})  {r['cat']}")

    section("窗口内 independent 信号分布")
    win = rows(
        """SELECT w.window_id, w.trajectory_id, w.split, w.end_step, w.event_count,
           (SELECT COUNT(*) FROM signal_hit s WHERE s.trajectory_id=w.trajectory_id
              AND s.step_index BETWEEN w.start_step AND w.end_step
              AND s.signal_origin='independent_script') hits,
           (SELECT COUNT(*) FROM failure_annotation f WHERE f.trajectory_id=w.trajectory_id
              AND f.step_index < w.end_step AND f.is_root_cause=0) early_fail
           FROM "window" w"""
    )
    hist = Counter(min(r["hits"], 5) for r in win)
    print("independent hits 0/1/2/3/4/5+ 的窗口数:", [hist.get(i, 0) for i in range(6)])
    print(
        "有更早(根因前) failure 标注的窗口:",
        sum(1 for r in win if r["early_fail"] > 0),
        "/ 更早 failure 总数:",
        sum(r["early_fail"] for r in win),
    )
    for split in sorted({r["split"] for r in win}):
        sub = [r for r in win if r["split"] == split]
        print(
            f"  {split}: {len(sub)} 窗, in-window independent 共 {sum(r['hits'] for r in sub)}, "
            f"零信号窗 {sum(1 for r in sub if r['hits'] == 0)}"
        )
    shape_a = [r for r in win if r["hits"] > 0 or r["early_fail"] > 0]
    print(
        f"Shape-A 候选 (根因前有独立信号或更早 failure): {len(shape_a)} 窗, "
        f"合计 {sum(r['end_step'] for r in shape_a)} 步"
    )
    print("-- in-window independent hits top 5 --")
    for r in sorted(win, key=lambda x: -x["hits"])[:5]:
        print(
            f"{r['hits']:2d} hits, early_fail {r['early_fail']}, "
            f"{r['event_count']:3d} steps, {r['split']:12s} {r['window_id']}"
        )

    section("根因前 vs 根因后的信号密度 (73 条已标注轨迹)")
    nsteps = {
        r["trajectory_id"]: r["n"]
        for r in rows("SELECT trajectory_id, COUNT(*) n FROM event GROUP BY trajectory_id")
    }
    pre_steps = sum(r["end_step"] for r in win)
    post_steps = sum(nsteps[r["trajectory_id"]] - r["end_step"] for r in win)
    print(f"步数: 根因前(含根因) {pre_steps}, 根因后 {post_steps}")
    for rule in ("A1.annotated_failure",) + INDEPENDENT_RULES:
        pre = rows(
            """SELECT COUNT(*) c FROM signal_hit s JOIN "window" w USING(trajectory_id)
               WHERE s.rule_id=? AND s.step_index<=w.end_step""",
            rule,
        )[0]["c"]
        post = rows(
            """SELECT COUNT(*) c FROM signal_hit s JOIN "window" w USING(trajectory_id)
               WHERE s.rule_id=? AND s.step_index>w.end_step""",
            rule,
        )[0]["c"]
        d_pre = pre / pre_steps * 100
        d_post = post / post_steps * 100
        ratio = "-" if pre == 0 else f"{d_post / d_pre:4.1f}x"
        print(
            f"{rule:28s} 前 {pre:3d} ({d_pre:5.2f}/百步)  "
            f"后 {post:3d} ({d_post:5.2f}/百步)  {ratio}"
        )

    section("ledger 口径: 每次编排器自评里打转/无进展的占比")
    ledger_counts = {
        r["ph"]: r["c"]
        for r in rows(
            """SELECT CASE WHEN e.step_index<=w.end_step THEN 'pre' ELSE 'post' END ph, COUNT(*) c
               FROM event e JOIN "window" w USING(trajectory_id)
               WHERE e.ledger_json IS NOT NULL GROUP BY ph"""
        )
    }
    for rule, label in (
        ("S6.ledger_in_loop", "is_in_loop=true"),
        ("S7.ledger_no_progress", "is_progress_being_made=false"),
    ):
        flags = {
            r["ph"]: r["c"]
            for r in rows(
                """SELECT CASE WHEN s.step_index<=w.end_step THEN 'pre' ELSE 'post' END ph,
                   COUNT(*) c
                   FROM signal_hit s JOIN "window" w USING(trajectory_id)
                   WHERE s.rule_id=? GROUP BY ph""",
                rule,
            )
        }
        pre_n = ledger_counts.get("pre", 0)
        post_n = ledger_counts.get("post", 0)
        print(
            f"{label:30s} 根因前 {flags.get('pre', 0):3d}/{pre_n} "
            f"({flags.get('pre', 0) / max(pre_n, 1) * 100:4.1f}%)  "
            f"根因后 {flags.get('post', 0):3d}/{post_n} "
            f"({flags.get('post', 0) / max(post_n, 1) * 100:4.1f}%)"
        )

    section("根因步之后烧掉的量")
    tok = rows(
        """SELECT e.trajectory_id,
           SUM(CASE WHEN e.step_index<=w.end_step THEN e.approx_tokens ELSE 0 END) pre,
           SUM(CASE WHEN e.step_index> w.end_step THEN e.approx_tokens ELSE 0 END) post
           FROM event e JOIN "window" w USING(trajectory_id) GROUP BY e.trajectory_id"""
    )
    shares = [r["post"] / (r["pre"] + r["post"]) for r in tok if (r["pre"] + r["post"]) > 0]
    tot_pre = sum(r["pre"] for r in tok)
    tot_post = sum(r["post"] for r in tok)
    print(
        f"根因后步数占比: {post_steps / (pre_steps + post_steps) * 100:.1f}% "
        f"({post_steps}/{pre_steps + post_steps})"
    )
    print(
        f"根因后 approx_tokens: 总体 {tot_post / (tot_pre + tot_post) * 100:.1f}% "
        f"({tot_post}/{tot_pre + tot_post}), 逐轨迹中位 {statistics.median(shares) * 100:.1f}%"
    )
    rel = sorted(r["end_step"] / nsteps[r["trajectory_id"]] for r in win)
    print(
        f"根因步相对位置: 中位 {statistics.median(rel) * 100:.0f}%, "
        f"P25 {rel[len(rel) // 4] * 100:.0f}%, P75 {rel[3 * len(rel) // 4] * 100:.0f}%"
    )

    section("首次自报打转/无进展在根因前还是后")
    for rule in ("S6.ledger_in_loop", "S7.ledger_no_progress"):
        firsts = rows(
            """SELECT MIN(s.step_index) m, w.end_step e
               FROM signal_hit s JOIN "window" w USING(trajectory_id)
               WHERE s.rule_id=? GROUP BY s.trajectory_id""",
            rule,
        )
        pre = sum(1 for r in firsts if r["m"] <= r["e"])
        print(
            f"{rule}: 出现在 {len(firsts)} 条已标注轨迹, "
            f"首次在根因前 {pre} / 根因后 {len(firsts) - pre}"
        )

    section("预算耗尽 (max time/rounds 标记)")
    marked = rows(
        """SELECT e.trajectory_id, w.end_step,
           MAX(CASE WHEN lower(e.content) LIKE '%max time%reached%' THEN 1 ELSE 0 END) mt,
           MAX(CASE WHEN lower(e.content) LIKE '%max rounds%reached%' THEN 1 ELSE 0 END) mr
           FROM event e JOIN "window" w USING(trajectory_id)
           GROUP BY e.trajectory_id HAVING mt=1 OR mr=1"""
    )
    print(f"已标注轨迹中带标记的: {len(marked)}")
    for r in marked:
        tid = r["trajectory_id"]
        spin = rows(
            """SELECT COUNT(*) c FROM signal_hit
               WHERE trajectory_id=? AND rule_id IN (?, ?) AND step_index>?""",
            tid,
            "S6.ledger_in_loop",
            "S7.ledger_no_progress",
            r["end_step"],
        )[0]["c"]
        cat = rows(
            "SELECT failure_category c FROM failure_annotation "
            "WHERE trajectory_id=? AND is_root_cause=1",
            tid,
        )[0]["c"]
        kind = "max_time" if r["mt"] else "max_rounds"
        print(
            f"  {tid}: {kind}, 根因步 {r['end_step']}/{nsteps[tid]}, "
            f"根因后自报打转 {spin} 次, [{cat}]"
        )
    print("未标注、以预算耗尽终止的轨迹:")
    for r in rows(
        """SELECT trajectory_id, terminal_state FROM trajectory
           WHERE terminal_state IN ('max_time_reached','max_rounds_reached')"""
    ):
        tid = r["trajectory_id"]
        sig = {
            x["rule_id"].split(".")[0]: x["c"]
            for x in rows(
                "SELECT rule_id, COUNT(*) c FROM signal_hit WHERE trajectory_id=? "
                "GROUP BY rule_id",
                tid,
            )
        }
        print(f"  {tid}: {r['terminal_state']}, {nsteps[tid]} steps, 信号 {sig}")

    section("根因步与冗余的直接交集")
    rc_repeat = rows(
        """SELECT COUNT(*) c FROM signal_hit s JOIN failure_annotation f
           ON f.trajectory_id=s.trajectory_id AND f.step_index=s.step_index
              AND f.is_root_cause=1
           WHERE s.rule_id IN (?, ?, ?)""",
        *REPEAT_RULES,
    )[0]["c"]
    print(f"根因步本身是重复动作 (S1/S2/S3 命中根因步): {rc_repeat}")
    kw_root = rows(
        f"SELECT COUNT(*) c FROM failure_annotation WHERE is_root_cause=1 AND ({LOOP_KEYWORD_SQL})"
    )[0]["c"]
    kw_all = rows(
        f"SELECT COUNT(*) c FROM failure_annotation WHERE {LOOP_KEYWORD_SQL}"
    )[0]["c"]
    print(f"根因描述含 loop/repeat/again/same 的: {kw_root}/73; 全部 failure 中: {kw_all}/334")

    section("根因后自报打转最多的轨迹 (top 5)")
    for r in rows(
        """SELECT s.trajectory_id, COUNT(*) flags, w.end_step, f.failure_category
           FROM signal_hit s JOIN "window" w USING(trajectory_id)
           JOIN failure_annotation f
             ON f.trajectory_id=s.trajectory_id AND f.is_root_cause=1
           WHERE s.rule_id IN (?, ?) AND s.step_index>w.end_step
           GROUP BY s.trajectory_id ORDER BY flags DESC, s.trajectory_id LIMIT 5""",
        "S6.ledger_in_loop",
        "S7.ledger_no_progress",
    ):
        tid = r["trajectory_id"]
        print(
            f"  {r['flags']:3d} 次, 根因步 {r['end_step']}/{nsteps[tid]}, "
            f"[{r['failure_category']}] {tid}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    conn = connect_readonly(args.bundle_dir)
    try:
        run(conn)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
