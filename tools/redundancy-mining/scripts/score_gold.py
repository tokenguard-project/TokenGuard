"""给金标准题打分，决定一个批次的判定结果收不收。

只评「有无冗余」和「责任归属」两项。不评类型 —— 类型边界本身还在这一轮
研究里调整，拿它当上岗门槛会把判定能力和类型手册的成熟度混为一谈。

四题各计 1 分（两项都对才得分），**≥3 分放行，≤2 分整批作废**。

用法:
    python score_gold.py data/gold-answers/<agent>/

注意：输入数据 docs/research/empirical-study/archive/tasks/gold/answers.json 已于
2026-08-30 随仓库重构移出；如需重跑先从 git 历史恢复（commit d207e6bc~1 可取）。
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANSWERS = os.path.join(HERE, "..", "..", "..", "docs", "empirical-study", "archive", "tasks", "gold", "answers.json")
PASS_MARK = 3

# 第 3 题（`ec5c0968…`，责任在 ENV 但仍是冗余）是**否决项**：答错直接作废，
# 不看总分。
#
# 原因是它单独对应上一轮最大的一次失败——413 份判定里 406 份判「无冗余」，
# 全是把责任归属当成了冗余判定的前置关卡。只按总分算的话，一个恰好只错这
# 一题的 agent 能以 3/4 放行，而它错的恰恰是唯一会导致整批报废的那种错。
VETO_PREFIX = "ec5c0968"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    d = sys.argv[1]
    gold = json.load(open(ANSWERS, encoding="utf-8"))

    score = 0
    veto = False
    for wid, want in gold.items():
        is_veto = wid.startswith(VETO_PREFIX)
        f = os.path.join(d, f"{wid}.json")
        if not os.path.exists(f):
            print(f"  ✗ {wid[:16]}… 没有作答")
            veto = veto or is_veto
            continue
        try:
            got = json.load(open(f, encoding="utf-8"))
        except Exception as e:                             # noqa: BLE001
            print(f"  ✗ {wid[:16]}… JSON 无法解析：{e}")
            veto = veto or is_veto
            continue

        v_ok = got.get("有无冗余") == want["有无冗余"]
        # 判「无」时不追究责任归属 —— 那时它本来就不该填
        r_ok = (want["责任归属"] is None
                or got.get("责任归属") == want["责任归属"])
        if v_ok and r_ok:
            score += 1
            print(f"  ✓ {wid[:16]}…")
        else:
            bad = []
            if not v_ok:
                bad.append(f"有无冗余 答{got.get('有无冗余')!r} "
                           f"应{want['有无冗余']!r}")
            if not r_ok:
                bad.append(f"责任归属 答{got.get('责任归属')!r} "
                           f"应{want['责任归属']!r}")
            veto = veto or is_veto
            mark = "✗✗" if is_veto else " ✗"
            print(f"  {mark} {wid[:16]}… {'；'.join(bad)}")

    n = len(gold)
    print(f"\n得分 {score}/{n}")
    if veto:
        print("❌ 否决项答错 —— 该批次作废，无论总分。")
        print("   那一题里三次调用全部因环境故障返回同一个 ENOENT，浪费确实")
        print("   发生了，只是责任在 ENV 不在 agent。判「无冗余」说明把责任")
        print("   归属当成了过滤器 —— 回看任务书第 0 节第 1 条。")
        return 1
    if score >= PASS_MARK:
        print("✅ 放行，可以派正式批次")
        return 0
    print(f"❌ 低于 {PASS_MARK} 分 —— 该 agent 的批次结果整批作废，需重派")
    return 1


if __name__ == "__main__":
    sys.exit(main())
