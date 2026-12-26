"""分歧在哪：把重复判定拆开看，找出该重写判据的那几个类型。

数据来源是驱动脚本的一个副产品：每轮重新计算「还没判的」时，上一轮的输出
可能还没落盘，于是同一个窗口被派了两次。这些重复判定是**同一份任务书、
两个独立 agent 实例**的重测，正好用来测协议本身稳不稳。

要注意它是 κ 的**上界**：同模型、同任务书、同提示，换成真正独立的第二位
标注者只会更低。

κ 低不等于「模型不行」，更常见的是判据本身没说清。所以这里不只报 κ，还要
定位到**具体哪一对类型在互相串**——那才是能动手改的东西。

用法:
    python disagreement_analysis.py [--judgments data/judgments]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default="data/judgments")
    ap.add_argument("--show", type=int, default=6, help="每类分歧展示几个例子")
    args = ap.parse_args()

    by: dict[str, list] = collections.defaultdict(list)
    for f in glob.glob(os.path.join(args.judgments, "**", "*.json"),
                       recursive=True):
        try:
            by[os.path.basename(f)[:-5]].append(json.load(open(f, encoding="utf-8")))
        except Exception:                                  # noqa: BLE001
            continue
    pairs = [(v[0], v[1]) for v in by.values() if len(v) >= 2]
    if not pairs:
        print("没有重复判定，无法分析")
        return 1
    print(f"重测样本 {len(pairs)} 对\n")

    # 1. 有无冗余的分歧方向
    print("=== 1. 「有无冗余」分歧 ===")
    cm = collections.Counter((a.get("有无冗余"), b.get("有无冗余"))
                             for a, b in pairs)
    for (x, y), n in cm.most_common():
        tag = "" if x == y else "  ← 分歧"
        print(f"  A判{x!s:4s} / B判{y!s:4s}  {n:4d}{tag}")

    # 2. 类型层：哪两个类型在互相串
    #
    # 统计口径是「A 标了 X 而 B 没标 X，同时 B 标了 Y 而 A 没标 Y」——
    # 这样一对 (X, Y) 就是一次实际发生的混淆。无序化后合并计数。
    print("\n=== 2. 类型混淆（哪两个判据在互相串）===")
    both = [(a, b) for a, b in pairs
            if a.get("有无冗余") == "有" == b.get("有无冗余")]
    conf: collections.Counter = collections.Counter()
    miss: collections.Counter = collections.Counter()
    for a, b in both:
        sa, sb = set(a.get("类型") or []), set(b.get("类型") or [])
        only_a, only_b = sa - sb, sb - sa
        for x in only_a:
            for y in only_b:
                conf[tuple(sorted((x, y)))] += 1
        if not only_b:
            for x in only_a:
                miss[x] += 1
        if not only_a:
            for y in only_b:
                miss[y] += 1

    if conf:
        print(f"  {'类型 A':18s} {'类型 B':18s} 次数")
        for (x, y), n in conf.most_common(12):
            print(f"  {x:18s} {y:18s} {n:4d}")
    print("\n  单边漏标（一方标了、另一方什么都没标）:")
    for t, n in miss.most_common(8):
        print(f"    {t:18s} {n:3d} 次")

    # 3. 逐类型稳定性：标了的那些里，两边都标的占多少
    print("\n=== 3. 逐类型稳定性（两边都标 / 至少一边标）===")
    rows = []
    for a, b in both:
        sa, sb = set(a.get("类型") or []), set(b.get("类型") or [])
        for t in sa | sb:
            rows.append((t, t in sa and t in sb))
    agg: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for t, ok in rows:
        agg[t][1] += 1
        agg[t][0] += ok
    for t, (ok, tot) in sorted(agg.items(), key=lambda x: (x[1][0] / x[1][1], -x[1][1])):
        rate = ok / tot
        flag = "  ⚠️ 判据须重写" if rate < 0.34 and tot >= 3 else ""
        print(f"  {t:18s} {ok:3d}/{tot:3d} = {100*rate:3.0f}%{flag}")

    # 4. 分歧样例
    print(f"\n=== 4. 分歧样例（各 {args.show} 个）===")
    shown = 0
    for wid, v in by.items():
        if len(v) < 2 or shown >= args.show:
            continue
        a, b = v[0], v[1]
        if a.get("有无冗余") == b.get("有无冗余") and \
           set(a.get("类型") or []) == set(b.get("类型") or []):
            continue
        shown += 1
        print(f"\n  [{wid[:12]}…]")
        for name, p in (("A", a), ("B", b)):
            why = (p.get("责任理由") or p.get("理由") or "")[:90]
            print(f"    {name}: {p.get('有无冗余')} {p.get('类型') or ''} "
                  f"{p.get('责任归属') or ''}\n       {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
