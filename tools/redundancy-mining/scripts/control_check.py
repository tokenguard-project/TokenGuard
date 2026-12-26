"""负对照检验：召回规则选出来的窗口，真的比对照窗口更容易含冗余吗？

如果 candidate 组和 control 组的阳性率差不多，那说明要么召回规则是噪声，
要么判定在乱标 —— 两种情况下整套结果都不能用。这是全流程唯一一个能从
外部验证「我们找到的确实是冗余」的检验。

对照组的性质（`candidates-1k.sqlite` 实测确认）：

  · 64 个窗口，**零信号** —— 15 条召回规则一条都没命中
  · 按 `repo + agent + 规模` 配对匹配，`size_distance` 多在 5% 以内
  · `code_survival_rate = 1.0`，即 agent 写的代码全部留在了最终产物里

## 为什么必须做配对分析，而不能只比两组的总阳性率

对照组的长度中位数落在候选组分布的**第 36 百分位**——它整体偏短。而实测
阳性率与窗口长度强相关（四分位分层：10.6% → 27.3% → 51.6% → 72.8%）。
两者叠加的后果是：**就算召回规则毫无效力，对照组的阳性率也会天然更低**，
低的那部分纯粹来自「对照窗口更短」。直接比总阳性率会把这个混淆当成召回
规则的功劳。

所以本脚本以 `control_match` 表的配对为准：每个对照窗口都有一个在
`repo + agent + 规模` 上与之匹配的候选窗口（`size_distance` 多在 5% 以内），
只在配对内部比较，长度混淆自然被抵消。配对数据用 **McNemar 检验**，非配对
的总体比较作为参考同时给出（Fisher 精确检验，纯 Python 超几何求和，
不引入 scipy 依赖）。

用法:
    python control_check.py --judgments data/judgments --control data/judgments-control
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def positives(d: str) -> tuple[int, int]:
    """返回 (阳性数, 总数)。"""
    pos = tot = 0
    for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
        if "作废" in f:
            continue
        try:
            p = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        v = p.get("有无冗余")
        if v not in ("有", "无", "不确定"):
            continue
        tot += 1
        pos += (v == "有")
    return pos, tot


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """2×2 表的单尾 Fisher 精确检验 p 值。

    表的排布：
                 阳性   阴性
        候选组     a      b
        对照组     c      d

    返回「候选组阳性率 ≤ 对照组」这一零假设下的单尾 p —— 我们要证的是
    候选组**更高**，所以单尾是对的方向。
    """
    n = a + b + c + d
    row1, col1 = a + b, a + c

    def hyp(k: int) -> float:
        return (math.comb(row1, k) * math.comb(n - row1, col1 - k)
                / math.comb(n, col1))

    lo = max(0, col1 - (n - row1))
    hi = min(row1, col1)
    return sum(hyp(k) for k in range(a, hi + 1) if lo <= k <= hi)


def verdicts(d: str) -> dict[str, bool]:
    """{window_id: 是否判为有冗余}，只收判了「有」或「无」的。"""
    out = {}
    for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
        if "作废" in f:
            continue
        try:
            p = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        v = p.get("有无冗余")
        if v in ("有", "无"):
            out[os.path.basename(f)[:-5]] = (v == "有")
    return out


def mcnemar(b: int, c: int) -> float:
    """配对 2×2 的精确 McNemar 单尾 p 值。

    `b` = 候选判有、对照判无的对数；`c` = 反过来的对数。一致的对不携带
    信息，不进检验。零假设下 b 服从 Binomial(b+c, 0.5)，单尾 p 是
    P(X >= b)——方向对应「候选组更容易判有」。
    """
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / (2 ** n)


def paired(jd: str, cd: str, bundle: str) -> None:
    import sqlite3
    conn = sqlite3.connect(bundle)
    conn.row_factory = sqlite3.Row
    pairs = conn.execute(
        "SELECT candidate_id, control_id, match_level, size_distance "
        "FROM control_match").fetchall()

    A, C = verdicts(jd), verdicts(cd)
    b = c = same_pos = same_neg = 0
    used = 0
    for r in pairs:
        ca, co = A.get(r["candidate_id"]), C.get(r["control_id"])
        if ca is None or co is None:
            continue
        used += 1
        if ca and not co:
            b += 1
        elif co and not ca:
            c += 1
        elif ca:
            same_pos += 1
        else:
            same_neg += 1

    print(f"\n=== 配对分析（{used} 对，两边都判过的）===")
    if used == 0:
        print("  没有可用配对 —— 对照组还没判，或配对的候选窗口没判到")
        return
    print(f"  候选有 / 对照无   {b:4d}   ← 支持「召回规则有效」")
    print(f"  候选无 / 对照有   {c:4d}   ← 反向")
    print(f"  两边都判有        {same_pos:4d}")
    print(f"  两边都判无        {same_neg:4d}")
    p = mcnemar(b, c)
    print(f"\n  McNemar 精确检验（单尾）p = {p:.4g}")
    if p < 0.05:
        print("  ✅ 配对内部也成立 —— 差异不是「对照窗口更短」造成的")
    else:
        print("  ⚠️ 配对内部不显著。总体比较若显著，很可能只反映长度差异，")
        print("     不能据此声称召回规则富集了冗余")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", required=True, help="candidate 组判定目录")
    ap.add_argument("--control", required=True, help="control 组判定目录")
    ap.add_argument("--bundle", default=os.environ.get(
        "SWECHAT_BUNDLE",
        "/Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite"))
    args = ap.parse_args()

    a, na = positives(args.judgments)
    c, nc = positives(args.control)
    if na == 0 or nc == 0:
        print("有一组没有判定结果，无法检验")
        return 1
    b, d = na - a, nc - c

    print("=== 总体比较（仅供参考，含长度混淆）===")
    print(f"候选组  阳性 {a:4d} / {na:4d} = {100*a/na:.1f}%")
    print(f"对照组  阳性 {c:4d} / {nc:4d} = {100*c/nc:.1f}%")
    print(f"差值    {100*a/na - 100*c/nc:+.1f} 个百分点")

    p = fisher_exact(a, b, c, d)
    print(f"\nFisher 精确检验（单尾，H1：候选组阳性率更高）p = {p:.4g}")

    if a / na <= c / nc:
        print("❌ 对照组阳性率反而不低于候选组 —— 召回规则和判定都要重新审视")
    elif p >= 0.05:
        print("⚠️  连总体比较都不显著，对照多半立不住")
    else:
        print("（显著，但这里面混了「对照窗口整体更短」的影响，以下面的配对为准）")

    paired(args.judgments, args.control, args.bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
