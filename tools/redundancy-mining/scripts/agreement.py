"""双人判定的一致性：三层 Cohen's κ + 不一致清单。

为什么要分三层算，而不是给出一个总的 κ：三层的失败方式完全不同，
混在一起算会互相掩盖。

  有无冗余    二分类，直接 Cohen's κ
  责任归属    多分类，直接 Cohen's κ；只在双方都判「有」的窗口上算
  类型        **多标签**，一个窗口可以同时是好几个类型。多标签不能直接套
              Cohen's κ，这里两种指标都给：
                · 逐类型 κ —— 每个类型当成一个「贴不贴」的二分类
                · Jaccard  —— 整体标签集合的重合度，不做统计假设

κ 的解读按 Landis & Koch：<0 差、0–.20 极弱、.21–.40 弱、.41–.60 中等、
.61–.80 强、.81–1 极强。本研究把 **0.6** 定为该层判据可用的下限。

置信区间用 bootstrap（按窗口重抽样）而不是解析公式：多标签那两个指标
没有现成的方差公式，统一用重抽样才能横向比较。

用法:
    python agreement.py --a data/judgments --b data/judgments-B
    python agreement.py --a ... --b ... --out data/disagreements
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BOOT_N = 2000
SEED = 20260806
KAPPA_FLOOR = 0.6


def load_dir(d: str) -> dict[str, dict]:
    """目录 → {window_id: payload}。同一 id 出现多次时保留先读到的。"""
    out: dict[str, dict] = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True)):
        wid = os.path.basename(f)[:-5]
        if wid in out:
            continue
        try:
            out[wid] = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
    return out


def cohen_kappa(pairs: list[tuple]) -> float | None:
    """pairs 是 (标注者A的取值, 标注者B的取值) 列表。"""
    n = len(pairs)
    if n == 0:
        return None
    obs = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    exp = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if exp == 1.0:
        # 双方都只用了同一个取值 —— κ 无定义。完全一致时报 1.0，
        # 否则报 0.0，不要让它变成 0/0。
        return 1.0 if obs == 1.0 else 0.0
    return (obs - exp) / (1 - exp)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def boot_ci(items: list, stat, n: int = BOOT_N) -> tuple[float, float] | None:
    """按窗口重抽样的 95% 置信区间。"""
    if len(items) < 5:
        return None
    rng = random.Random(SEED)
    vals = []
    for _ in range(n):
        s = [items[rng.randrange(len(items))] for _ in range(len(items))]
        v = stat(s)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def _fmt(name: str, k: float | None, ci, n: int) -> str:
    if k is None:
        return f"  {name:16s} n={n:4d}  —（样本不足）"
    flag = "" if k >= KAPPA_FLOOR else "  ⚠️ 低于 0.6，该层判据需重新定义"
    c = f"  95%CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
    return f"  {name:16s} n={n:4d}  κ={k:.3f}{c}{flag}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="A 组判定目录")
    ap.add_argument("--b", required=True, help="B 组判定目录")
    ap.add_argument("--out", default="", help="不一致清单写到这个目录")
    args = ap.parse_args()

    A, B = load_dir(args.a), load_dir(args.b)
    both = sorted(set(A) & set(B))
    print(f"A 组 {len(A)} 份｜B 组 {len(B)} 份｜双方都判过 {len(both)} 个窗口")
    if not both:
        print("没有重叠窗口，无法计算一致性")
        return 1

    # 第一层：有无冗余
    l1 = [(A[w].get("有无冗余"), B[w].get("有无冗余")) for w in both]
    k1 = cohen_kappa(l1)
    print("\n=== 三层一致性 ===")
    print(_fmt("有无冗余", k1, boot_ci(l1, cohen_kappa), len(l1)))

    # 第二层：责任归属 —— 只在双方都判「有」的窗口上算。
    # 一方判「无」时它根本没填责任归属，拿空值去配对会凭空拉低 κ。
    agreed = [w for w in both
              if A[w].get("有无冗余") == "有" and B[w].get("有无冗余") == "有"]
    l2 = [(A[w].get("责任归属"), B[w].get("责任归属")) for w in agreed]
    print(_fmt("责任归属", cohen_kappa(l2), boot_ci(l2, cohen_kappa), len(l2)))

    # 第三层：类型（多标签）
    tp = [(set(A[w].get("类型") or []), set(B[w].get("类型") or []))
          for w in agreed]
    if tp:
        jac = sum(jaccard(a, b) for a, b in tp) / len(tp)
        ci = boot_ci(tp, lambda s: sum(jaccard(a, b) for a, b in s) / len(s))
        c = f"  95%CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        print(f"  {'类型 Jaccard':16s} n={len(tp):4d}  {jac:.3f}{c}")

        print("\n--- 逐类型 κ（把每个类型当成「贴不贴」的二分类）---")
        allc = sorted({c for a, b in tp for c in a | b})
        rows = []
        for code in allc:
            pairs = [(code in a, code in b) for a, b in tp]
            npos = sum(1 for a, b in pairs if a or b)
            rows.append((code, cohen_kappa(pairs), npos))
        for code, k, npos in sorted(rows, key=lambda r: -(r[1] or -9)):
            mark = "" if (k or 0) >= KAPPA_FLOOR else "  ⚠️"
            print(f"  {code:18s} 出现 {npos:3d} 次  κ={k:.3f}{mark}")

    # 不一致清单 —— 这些要由人仲裁，仲裁结果才进最终统计
    dis = [w for w in both if A[w].get("有无冗余") != B[w].get("有无冗余")]
    dis += [w for w in agreed if A[w].get("责任归属") != B[w].get("责任归属")]
    dis += [w for w in agreed
            if set(A[w].get("类型") or []) != set(B[w].get("类型") or [])]
    dis = sorted(set(dis))
    print(f"\n需仲裁 {len(dis)} 个窗口（占重叠的 {100*len(dis)//len(both)}%）")

    if args.out and dis:
        os.makedirs(args.out, exist_ok=True)
        for w in dis:
            json.dump({"window_id": w, "A": A[w], "B": B[w]},
                      open(os.path.join(args.out, f"{w}.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"已写入 {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
