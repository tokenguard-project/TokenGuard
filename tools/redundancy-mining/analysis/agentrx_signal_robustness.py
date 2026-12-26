"""Signal-reliability tests for the AgentRx amplifier finding.

The finding is that redundancy signals densify after the annotated root
cause. Three things could manufacture it without any real effect:

  (a) keyword rules firing on irrelevant text (WebSurfer page dumps are
      most of the magentic corpus by volume)
  (b) backward-looking repeat rules hitting more often later in a
      trajectory purely because later steps have more predecessors to
      match against
  (c) the root-cause step being an LLM annotation — if annotators place
      it where behaviour visibly degrades, "post-root densification" is
      circular

This script measures all three: a hit-surface breakdown (a), a
position-fair repetition measure plus a per-decile density curve (b),
a permutation test on the root-cause location (b+c), a direct test of
whether the annotation is anchored on the orchestrator's own ledger
(c), and an outcome anchor that uses no annotation at all.

Read-only: the bundle is opened with mode=ro&immutable=1 so no -wal or
-shm sidecar is created next to a delivered database.

Usage:
    python agentrx_signal_robustness.py --bundle-dir <dir with candidates.sqlite>
"""

from __future__ import annotations

import argparse
import random
import sqlite3
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 20260803
PERMUTATIONS = 2000
LOOKBACKS = (3, 5, 10)
LOOP_RULE = "S6.ledger_in_loop"
NO_PROGRESS_RULE = "S7.ledger_no_progress"
RULES = (
    "A1.annotated_failure",
    "S1.repeated_step_content",
    "S3.repeated_delegation",
    "S4.tool_error",
    "S5.self_correction_text",
    LOOP_RULE,
    NO_PROGRESS_RULE,
)
BUDGET_SQL = (
    "lower(content) LIKE '%max time%reached%' OR lower(content) LIKE '%max rounds%reached%'"
)


def connect_readonly(bundle_dir: Path) -> sqlite3.Connection:
    db_path = bundle_dir / "candidates.sqlite"
    if not db_path.is_file():
        raise SystemExit(f"candidates.sqlite not found in {bundle_dir}")
    uri = "file:" + db_path.resolve().as_posix() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def normalize_text(value: str) -> str:
    """Same normalization the miner applies before comparing step bodies."""
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def local_repeat_steps(steps: dict[int, tuple[str, str]], lookback: int) -> set[int]:
    """Steps repeating a body seen within the previous `lookback` steps.

    Unlike S1, whose lookback is the whole prefix, this measure has a
    constant window, so its hit probability does not grow with position.
    """
    normalized = {i: normalize_text(body) for i, (_, body) in steps.items()}
    found: set[int] = set()
    for i in sorted(steps):
        text = normalized[i]
        if not text or text.startswith("next speaker"):
            continue
        if any(normalized.get(j) == text for j in range(max(1, i - lookback), i)):
            found.add(i)
    return found


def density_ratio(
    hits: dict[str, set[int]],
    trajectories: dict[str, dict[str, Any]],
    roots: dict[str, int],
) -> float:
    """Aggregate post/pre hits-per-step ratio under a given root assignment."""
    pre_hits = post_hits = pre_steps = post_steps = 0
    for tid, meta in trajectories.items():
        root = roots[tid]
        pre_steps += root
        post_steps += meta["n_steps"] - root
        for step in hits.get(tid, ()):
            if step <= root:
                pre_hits += 1
            else:
                post_hits += 1
    if not pre_steps or not post_steps or not pre_hits:
        return float("inf") if post_hits else float("nan")
    return (post_hits / post_steps) / (pre_hits / pre_steps)


def permuted_roots(
    trajectories: dict[str, dict[str, Any]], count: int
) -> list[dict[str, int]]:
    """Roots reassigned by shuffling relative positions between trajectories.

    Preserves every trajectory's length and hit pattern plus the overall
    distribution of split depths, so a surviving effect cannot be
    explained by "any split at a similar depth would do".
    """
    tids = sorted(trajectories)
    relatives = [trajectories[t]["root"] / trajectories[t]["n_steps"] for t in tids]
    rng = random.Random(SEED)
    out = []
    for _ in range(count):
        shuffled = list(relatives)
        rng.shuffle(shuffled)
        out.append(
            {
                t: min(max(1, round(rel * trajectories[t]["n_steps"])),
                       trajectories[t]["n_steps"] - 1)
                for t, rel in zip(tids, shuffled)
            }
        )
    return out


def permutation_report(
    label: str,
    signals: dict[str, dict[str, set[int]]],
    trajectories: dict[str, dict[str, Any]],
) -> None:
    roots = {t: meta["root"] for t, meta in trajectories.items()}
    perms = permuted_roots(trajectories, PERMUTATIONS)
    print(f"\n{label} (n={len(trajectories)} 轨迹, {PERMUTATIONS} 次置换, seed={SEED})")
    print(f"{'signal':30s} {'观测':>7s} {'零中位':>7s} {'零95%上界':>10s} {'p':>8s}  判定")
    for name, hits in signals.items():
        observed = density_ratio(hits, trajectories, roots)
        null = sorted(
            value
            for value in (density_ratio(hits, trajectories, p) for p in perms)
            if value == value and value != float("inf")
        )
        if not null or observed != observed:
            print(f"{name:30s} {'n/a':>7s}")
            continue
        upper = null[int(0.975 * (len(null) - 1))]
        p_value = (sum(1 for v in null if v >= observed) + 1) / (len(null) + 1)
        verdict = "显著" if p_value < 0.05 else ("边缘" if p_value < 0.10 else "位置即可解释")
        shown = f"{observed:7.2f}" if observed != float("inf") else f"{'inf':>7s}"
        print(
            f"{name:30s} {shown} {statistics.median(null):7.2f} "
            f"{upper:10.2f} {p_value:8.4f}  {verdict}"
        )


def mann_whitney_z(sample_a: list[float], sample_b: list[float]) -> tuple[float, float]:
    """Rank-sum statistic and normal approximation; avoids a scipy dependency."""
    pooled = sorted(sample_a + sample_b)

    def rank_of(value: float) -> float:
        low = pooled.index(value)
        high = len(pooled) - 1 - pooled[::-1].index(value)
        return (low + high) / 2 + 1

    n_a, n_b = len(sample_a), len(sample_b)
    u_a = sum(rank_of(v) for v in sample_a) - n_a * (n_a + 1) / 2
    mean = n_a * n_b / 2
    sd = (n_a * n_b * (n_a + n_b + 1) / 12) ** 0.5
    return u_a, (u_a - mean) / sd if sd else 0.0


def run(conn: sqlite3.Connection) -> None:
    def rows(query: str, *args: object) -> list[sqlite3.Row]:
        return conn.execute(query, args).fetchall()

    trajectories = {
        r["tid"]: {"split": r["split"], "root": r["root"], "n_steps": r["n"]}
        for r in rows(
            """SELECT w.trajectory_id tid, w.split, w.end_step root,
               (SELECT COUNT(*) FROM event e WHERE e.trajectory_id=w.trajectory_id) n
               FROM "window" w"""
        )
    }
    steps_by_traj: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)
    for r in rows("SELECT trajectory_id tid, step_index i, role_kind rk, content FROM event"):
        steps_by_traj[r["tid"]][r["i"]] = (r["rk"], r["content"] or "")

    signals: dict[str, dict[str, set[int]]] = {name: defaultdict(set) for name in RULES}
    for r in rows("SELECT rule_id, trajectory_id tid, step_index i FROM signal_hit"):
        if r["rule_id"] in signals and r["tid"] in trajectories:
            signals[r["rule_id"]][r["tid"]].add(r["i"])
    for lookback in LOOKBACKS:
        signals[f"LOCAL{lookback}.repeat_within_{lookback}"] = {
            tid: local_repeat_steps(steps_by_traj[tid], lookback) for tid in trajectories
        }

    section("(a) 命中落在什么角色/多长的正文上——误命中的表面积")
    role_totals = Counter(
        rk for tid in trajectories for rk, _ in steps_by_traj[tid].values()
    )
    print("已标注轨迹的 role_kind 全景: " + ", ".join(
        f"{rk}={c}" for rk, c in role_totals.most_common()
    ))
    for rule in ("S1.repeated_step_content", "S3.repeated_delegation",
                 "S4.tool_error", "S5.self_correction_text"):
        breakdown = rows(
            """SELECT e.role_kind rk, COUNT(*) c FROM signal_hit s
               JOIN event e ON e.trajectory_id=s.trajectory_id AND e.step_index=s.step_index
               JOIN "window" w ON w.trajectory_id=s.trajectory_id
               WHERE s.rule_id=? GROUP BY rk ORDER BY c DESC""",
            rule,
        )
        lengths = sorted(
            r["L"]
            for r in rows(
                """SELECT length(e.content) L FROM signal_hit s
                   JOIN event e ON e.trajectory_id=s.trajectory_id
                                AND e.step_index=s.step_index
                   JOIN "window" w ON w.trajectory_id=s.trajectory_id WHERE s.rule_id=?""",
                rule,
            )
        )
        print(f"\n{rule}: " + ", ".join(f"{r['rk']}={r['c']}" for r in breakdown))
        if lengths:
            long_hits = sum(1 for v in lengths if v > 5000)
            print(
                f"   命中步正文: 中位 {statistics.median(lengths):.0f} 字符, "
                f"max {lengths[-1]}, >5000 字符 {long_hits}/{len(lengths)}"
            )

    section("(b) 位置偏置：密度随轨迹位置的十档曲线 (次/百步)")
    decile_steps = [0] * 10
    for tid, meta in trajectories.items():
        for i in range(1, meta["n_steps"] + 1):
            decile_steps[min(9, int((i - 1) / meta["n_steps"] * 10))] += 1
    print(f"{'signal':30s} " + " ".join(f"d{i + 1:<4d}" for i in range(10)))
    for name, hits in signals.items():
        per_decile = [0] * 10
        for tid, meta in trajectories.items():
            for step in hits.get(tid, ()):
                per_decile[min(9, int((step - 1) / meta["n_steps"] * 10))] += 1
        print(f"{name:30s} " + " ".join(
            f"{per_decile[k] / decile_steps[k] * 100:5.1f}" for k in range(10)
        ))
    print("\nLOCAL* 用固定回看窗口，命中概率不随位置增长；S1 的回看是整个前缀，会增长。")

    section("(c) 置换检验：根因位置是否携带超出『越靠后越密』的信息")
    permutation_report("全部已标注轨迹", signals, trajectories)
    magentic = {t: m for t, m in trajectories.items() if m["split"] == "magentic_one"}
    permutation_report("仅 magentic（ledger 只在这一侧）", signals, magentic)

    section("(d) 标注是否锚在编排器自评上（循环论证的直接测试）")
    print("根因步落在的 role_kind: " + ", ".join(
        f"{r['rk']}={r['c']}"
        for r in rows(
            """SELECT e.role_kind rk, COUNT(*) c FROM failure_annotation f
               JOIN event e ON e.trajectory_id=f.trajectory_id AND e.step_index=f.step_index
               WHERE f.is_root_cause=1 GROUP BY rk ORDER BY c DESC"""
        )
    ))
    on_flag = rows(
        """SELECT COUNT(*) c FROM failure_annotation f JOIN signal_hit s
           ON s.trajectory_id=f.trajectory_id AND s.step_index=f.step_index
           WHERE f.is_root_cause=1 AND s.rule_id IN (?, ?)""",
        LOOP_RULE,
        NO_PROGRESS_RULE,
    )[0]["c"]
    with_ledger = rows(
        """SELECT COUNT(*) c FROM failure_annotation f JOIN event e
           ON e.trajectory_id=f.trajectory_id AND e.step_index=f.step_index
           WHERE f.is_root_cause=1 AND e.ledger_json IS NOT NULL"""
    )[0]["c"]
    print(f"根因步本身是 ledger 打转/无进展命中步: {on_flag}/{len(trajectories)}")
    print(f"根因步带 ledger 结构: {with_ledger}/{len(trajectories)}")
    distances = sorted(
        r["nxt"] - r["root"]
        for r in rows(
            """SELECT w.end_step root,
               (SELECT MIN(s.step_index) FROM signal_hit s
                WHERE s.trajectory_id=w.trajectory_id AND s.step_index>w.end_step
                AND s.rule_id=?) nxt FROM "window" w""",
            LOOP_RULE,
        )
        if r["nxt"]
    )
    if distances:
        print(
            f"根因到之后首次自报打转的距离: 中位 {statistics.median(distances):.0f} 步, "
            f"min {distances[0]}, max {distances[-1]}, "
            f"<=2 步的 {sum(1 for d in distances if d <= 2)}/{len(distances)}"
        )
    print("（若标注锚在自评上，根因步应大量落在 ledger 步、且距离应普遍很小。）")

    section("(e) 标注词表是否封闭")
    raw = rows(
        "SELECT failure_category_raw c, COUNT(*) n FROM failure_annotation "
        "GROUP BY c ORDER BY n DESC"
    )
    total = sum(r["n"] for r in raw)
    print(f"{total} 条 failure 只用了 {len(raw)} 个原始类别字符串:")
    for r in raw:
        print(f"   {r['n']:4d}  {r['c']}")
    print("\n自由文本 step_reason 不受词表约束，可作为独立证据。")

    section("(f) 零标注的结局锚点：magentic 内部，预算耗尽 vs 给出最终答案")
    runs = rows(
        f"""SELECT t.trajectory_id tid,
            (SELECT COUNT(*) FROM event e WHERE e.trajectory_id=t.trajectory_id) n,
            (SELECT COUNT(*) FROM event e WHERE e.trajectory_id=t.trajectory_id
             AND e.ledger_json IS NOT NULL) ledger_evals,
            (SELECT COUNT(*) FROM signal_hit s WHERE s.trajectory_id=t.trajectory_id
             AND s.rule_id='{LOOP_RULE}') loops,
            (SELECT MAX(CASE WHEN {BUDGET_SQL} THEN 1 ELSE 0 END)
             FROM event e WHERE e.trajectory_id=t.trajectory_id) budget,
            (SELECT MAX(CASE WHEN e.content LIKE '%FINAL ANSWER%' THEN 1 ELSE 0 END)
             FROM event e WHERE e.trajectory_id=t.trajectory_id) answered
            FROM trajectory t WHERE t.split='magentic_one'"""
    )
    died = [r for r in runs if r["budget"]]
    answered = [r for r in runs if not r["budget"] and r["answered"]]
    print(f"预算耗尽 {len(died)} 条 / 给出 FINAL ANSWER {len(answered)} 条 / "
          f"其它 {len(runs) - len(died) - len(answered)} 条")
    groups = {}
    for name, group in (("预算耗尽", died), ("给出最终答案", answered)):
        loops = sum(r["loops"] for r in group)
        evals = sum(r["ledger_evals"] for r in group)
        per_run = [r["loops"] / r["ledger_evals"] for r in group if r["ledger_evals"]]
        groups[name] = per_run
        lengths = sorted(r["n"] for r in group)
        print(
            f"\n{name} (n={len(group)}): ledger 自评 {evals} 次, 自报打转 {loops} 次 "
            f"= {loops / max(evals, 1) * 100:.1f}%"
        )
        print(
            f"   逐轨迹占比中位 {statistics.median(per_run) * 100:.1f}%; "
            f"步数中位 {statistics.median(lengths):.0f} (范围 {lengths[0]}-{lengths[-1]})"
        )
    u_stat, z = mann_whitney_z(groups["预算耗尽"], groups["给出最终答案"])
    print(f"\nMann-Whitney U={u_stat:.1f}, z={z:.2f} (单侧 z>1.64 → p<0.05)")
    print("注意：预算耗尽的轨迹本来就长得多，长度本身与结局共生，这个对比只作旁证。")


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
