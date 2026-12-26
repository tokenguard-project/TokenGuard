"""长度偏倚复核：阳性率和类型分布，会不会只是「长会话长什么样」？

为什么必须做这一步：第一轮判定按 `digest_chars` 降序装桶，agent 又普遍
提前收工，结果判掉的几乎全是长窗口——已判 368 个中位 11537 字符、截断率
39%，未判 632 个中位 4200、截断率 16%。在那份样本上，`EXC-DEPTH` 和
`EXC-GRAN` 排在类型分布最前面，但那很可能只是「长会话更容易绕圈」的同义
反复，而不是关于冗余的发现。

装桶顺序已改成固定种子随机打散，判完全部 1000 个窗口后偏倚自然消失。这个
脚本做两件事：

  1. 确认已判/未判两组的长度分布确实没有差异了（判完即自动成立）
  2. 按长度四分位分层，看阳性率和类型分布随长度怎么变

第 2 项即使偏倚消除了也要报：如果某个类型只在最长的那一档出现，那它就是
个与会话长度纠缠的类型，频次不能跨档比较，得在局限里写明。

用法:
    python bias_check.py [--judgments data/judgments]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def quartiles(vals: list[int]) -> list[float]:
    s = sorted(vals)
    return [s[int(q * len(s))] for q in (0.25, 0.5, 0.75)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default="data/judgments")
    ap.add_argument("--index", default="data/windows/_index.json")
    ap.add_argument("--validated", action="store_true",
                    help="只统计通过机器校验的判定（慢，但报告须用这个口径）")
    args = ap.parse_args()

    checker = None
    if args.validated:
        import sqlite3
        from validate_judgment import BUNDLE, load_bundle_window, validate
        bconn = sqlite3.connect(BUNDLE)
        bconn.row_factory = sqlite3.Row

        def checker(wid: str, p: dict) -> bool:            # noqa: F811
            lw = load_bundle_window(bconn, wid)
            return bool(lw) and validate(dict(p), *lw).ok

    idx = {m["window_id"]: m for m in json.load(open(args.index))}
    judged: dict[str, dict] = {}
    dropped = 0
    for f in glob.glob(os.path.join(args.judgments, "**", "*.json"),
                       recursive=True):
        if "作废" in f:
            continue
        wid = os.path.basename(f)[:-5]
        if wid in judged or wid not in idx:
            continue
        try:
            p = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        if checker and not checker(wid, p):
            dropped += 1
            continue
        judged[wid] = p
    if checker:
        print(f"（已剔除 {dropped} 份未通过机器校验的判定）")

    done = [m for w, m in idx.items() if w in judged]
    todo = [m for w, m in idx.items() if w not in judged]
    print(f"已判 {len(done)}｜未判 {len(todo)}｜总计 {len(idx)}")

    print("\n=== 1. 已判 / 未判的长度分布 ===")
    for name, g in (("已判", done), ("未判", todo)):
        if not g:
            print(f"  {name}：无")
            continue
        v = [m["digest_chars"] for m in g]
        tr = 100 * sum(m["truncated"] for m in g) / len(g)
        print(f"  {name} n={len(v):4d}  中位 {st.median(v):6.0f}  "
              f"均值 {st.mean(v):6.0f}  截断率 {tr:.0f}%")
    if todo and done:
        d = st.median([m["digest_chars"] for m in done])
        t = st.median([m["digest_chars"] for m in todo])
        ratio = max(d, t) / max(min(d, t), 1)
        verdict = ("✅ 两组长度相当，无选择偏倚" if ratio < 1.3 else
                   f"⚠️ 中位数相差 {ratio:.1f} 倍 —— 仍存在选择偏倚，"
                   f"当前结果只代表{'长' if d > t else '短'}窗口")
        print(f"  {verdict}")

    if not done:
        return 0

    print("\n=== 2. 按长度四分位分层 ===")
    cuts = quartiles([m["digest_chars"] for m in done])
    def bucket(c: int) -> int:
        return sum(c >= x for x in cuts)
    names = [f"Q1 <{cuts[0]:.0f}", f"Q2 {cuts[0]:.0f}–{cuts[1]:.0f}",
             f"Q3 {cuts[1]:.0f}–{cuts[2]:.0f}", f"Q4 >{cuts[2]:.0f}"]

    layers: dict[int, list[str]] = collections.defaultdict(list)
    for m in done:
        layers[bucket(m["digest_chars"])].append(m["window_id"])

    print(f"  {'分层':22s} {'n':>5s} {'阳性率':>8s}")
    rates = []
    for b in range(4):
        ws = layers[b]
        if not ws:
            continue
        pos = sum(judged[w].get("有无冗余") == "有" for w in ws)
        rates.append(100 * pos / len(ws))
        print(f"  {names[b]:22s} {len(ws):5d} {100*pos/len(ws):7.1f}%")
    if len(rates) >= 2:
        spread = max(rates) - min(rates)
        print(f"  最高与最低相差 {spread:.1f} 个百分点"
              + ("  ← 阳性率与窗口长度强相关，频次须分层报告"
                 if spread > 15 else "  ← 各层接近，可合并报频次"))

    print("\n=== 3. 类型在各层的分布（列=Q1..Q4）===")
    per: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    for b in range(4):
        for w in layers[b]:
            for t in (judged[w].get("类型") or []):
                per[t][b] += 1
    print(f"  {'类型':18s} {'Q1':>4s} {'Q2':>4s} {'Q3':>4s} {'Q4':>4s}   备注")
    for t, row in sorted(per.items(), key=lambda x: -sum(x[1])):
        note = ""
        nz = [i for i, v in enumerate(row) if v]
        if len(nz) == 1:
            note = f"⚠️ 只出现在 {names[nz[0]].split()[0]}，与长度纠缠"
        elif sum(row) >= 8 and row[3] >= 0.7 * sum(row):
            note = "⚠️ 七成以上集中在最长档"
        print(f"  {t:18s} {row[0]:4d} {row[1]:4d} {row[2]:4d} {row[3]:4d}   {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
