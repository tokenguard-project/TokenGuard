"""第二轮标注的验收报告：新判据到底立不立得住。

这份报告是给人看的最终产出。它回答四个问题，每个都有明确的过线标准：

  1. **标注可信吗**   引用逐字命中率、罐头理由、类型名合法性
  2. **判据成立吗**   否决率——标了某类型但窗口里连必要条件都不成立的比例
                      过线标准 ≤20%
  3. **换个人还一样吗** 逐类型重测稳定性 + 三层 κ
                      过线标准 稳定性 ≥0.6、κ ≥0.6
  4. **还有没漏的形态** 软描述使用率——四个硬类型盖不住的部分有多少

任何一项不过线，对应的类型就不能进正文，也不能报频次。

用法:
    python round2_report.py
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agreement import cohen_kappa, jaccard, boot_ci        # noqa: E402
from hard_criteria import (BUNDLE, exc_gran, load_window,   # noqa: E402
                           rep_noop, rep_reread, write_before_read)
from validate_judgment import _norm, locate_quote          # noqa: E402

# 中文类型名 → 必要条件。名字必须逐字一致，任务书里写死了。
CRITERIA = {
    "操作无效果": rep_noop,
    "写前未读文件": write_before_read,
    "重复读取同一文件": rep_reread,
    "一次改动拆成多次编辑": exc_gran,
}
VETO_LINE = 20      # 否决率上限（%）
KAPPA_LINE = 0.6


def load_group(d: str) -> dict[str, dict]:
    out = {}
    for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
        wid = os.path.basename(f)[:-5]
        if wid in out:
            continue
        try:
            out[wid] = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            pass
    return out


def section(t: str) -> None:
    print(f"\n{'='*66}\n{t}\n{'='*66}")


def main() -> int:
    A = load_group("data/round2/A")
    B = load_group("data/round2/B")
    conn = sqlite3.connect(BUNDLE)
    conn.row_factory = sqlite3.Row
    steps_cache: dict[str, list] = {}

    def steps(wid: str):
        if wid not in steps_cache:
            steps_cache[wid] = load_window(conn, wid)
        return steps_cache[wid]

    section("一、标注可信度")
    bad_name = bad_quote = bad_step = 0
    reasons: dict[str, int] = collections.Counter()
    total = 0
    for grp in (A, B):
        for wid, p in grp.items():
            total += 1
            for t in (p.get("硬类型") or []):
                if t not in CRITERIA:
                    bad_name += 1
                    reasons[f"类型名不合法：{t!r}"] += 1
            if p.get("有无冗余") == "有":
                st = steps(wid)
                by = {s.n: {"kind": s.role, "text": s.text} for s in st}
                q, n = p.get("原话") or "", p.get("原话所在步号")
                if q and isinstance(n, int):
                    status, detail, _ = locate_quote(q, n, by)
                    if status == "missing":
                        bad_quote += 1
                        reasons["引用在窗口内找不到"] += 1
                for t, ev in (p.get("各类型证据步号") or {}).items():
                    ev = ev if isinstance(ev, list) else [ev]
                    if any(not isinstance(x, int) or x not in by for x in ev):
                        bad_step += 1
                        reasons[f"{t} 的证据步号不存在"] += 1
    print(f"标注总数 {total}（A {len(A)}｜B {len(B)}）")
    print(f"类型名不合法 {bad_name}｜引用找不到 {bad_quote}｜证据步号不存在 {bad_step}")
    for m, c in reasons.most_common(5):
        print(f"   {c:3d}× {m}")

    # 罐头理由
    txt = collections.Counter()
    for grp in (A, B):
        for p in grp.values():
            s = _norm(p.get("理由") or p.get("软描述") or "")
            if len(s) >= 20:
                txt[s] += 1
    dup = [(c, s) for s, c in txt.items() if c > 1]
    print(f"罐头理由 {len(dup)} 组"
          + (f"，最大一组 {max(c for c, _ in dup)} 份" if dup else "（无重复）"))

    section("二、判据是否成立（否决率，过线 ≤20%）")
    stat: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for grp in (A, B):
        for wid, p in grp.items():
            for t in (p.get("硬类型") or []):
                if t not in CRITERIA:
                    continue
                stat[t][1] += 1
                if not CRITERIA[t](steps(wid)):
                    stat[t][0] += 1
    print(f"{'类型':22s} {'标注次数':>8s} {'条件不成立':>10s} {'否决率':>8s}  判定")
    for t in CRITERIA:
        veto, tot = stat[t]
        if tot == 0:
            print(f"{t:22s} {0:8d} {'—':>10s} {'—':>8s}  无人使用")
            continue
        r = 100 * veto / tot
        print(f"{t:22s} {tot:8d} {veto:10d} {r:7.0f}%"
              f"  {'✅ 过线' if r <= VETO_LINE else '❌ 不过线'}")

    section("三、换个人还一样吗（双人一致性，过线 κ≥0.6）")
    both = sorted(set(A) & set(B))
    print(f"双方都标过的窗口 {len(both)} 个")
    if both:
        l1 = [(A[w].get("有无冗余"), B[w].get("有无冗余")) for w in both]
        k1 = cohen_kappa(l1)
        ci = boot_ci(l1, cohen_kappa)
        c = f"  95%CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        print(f"  有无冗余      κ={k1:.3f}{c}"
              f"  {'✅' if k1 >= KAPPA_LINE else '❌'}   （上一版 0.556）")

        ag = [w for w in both
              if A[w].get("有无冗余") == "有" == B[w].get("有无冗余")]
        if ag:
            l2 = [(A[w].get("责任"), B[w].get("责任")) for w in ag]
            k2 = cohen_kappa(l2)
            marg = collections.Counter([x for p in l2 for x in p])
            top = max(marg.values()) / max(sum(marg.values()), 1)
            print(f"  责任（二分）  κ={k2:.3f}  n={len(l2)}"
                  f"  {'✅' if k2 >= KAPPA_LINE else '❌'}   （上一版 -0.070）")
            print(f"                最大取值占比 {100*top:.0f}%"
                  f"  {'✅ 不再一边倒' if top <= 0.85 else '❌ 仍然一边倒'}"
                  f"   （上一版 86%）")

            tp = [(set(A[w].get("硬类型") or []), set(B[w].get("硬类型") or []))
                  for w in ag]
            jac = sum(jaccard(a, b) for a, b in tp) / len(tp)
            print(f"  类型 Jaccard  {jac:.3f}   （上一版 0.287）")

            print(f"\n  {'逐类型稳定性':22s} {'两边都标/至少一边标':>18s}  判定")
            rows: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
            for a, b in tp:
                for t in a | b:
                    rows[t][1] += 1
                    rows[t][0] += (t in a and t in b)
            for t in CRITERIA:
                ok, tot = rows[t]
                if tot == 0:
                    print(f"  {t:22s} {'—':>18s}  无人使用")
                    continue
                r = ok / tot
                print(f"  {t:22s} {f'{ok}/{tot} = {100*r:.0f}%':>18s}"
                      f"  {'✅ 过线' if r >= KAPPA_LINE else '❌ 不过线'}")

    section("四、四个硬类型盖住了吗（软描述使用率）")
    soft = pos = 0
    samples = []
    for grp in (A, B):
        for p in grp.values():
            if p.get("有无冗余") != "有":
                continue
            pos += 1
            s = (p.get("软描述") or "").strip()
            if s:
                soft += 1
                if len(samples) < 5:
                    samples.append(s[:110])
    print(f"判「有」的标注 {pos} 份，其中用了软描述 {soft} 份"
          f"（{100*soft//max(pos,1)}%）")
    if soft:
        print("\n软描述样例（四个硬类型盖不住的形态）：")
        for s in samples:
            print(f"   · {s}")
    else:
        print("软描述零使用——要么四类真的盖住了，要么标注者又在硬套，需抽查")
    return 0


if __name__ == "__main__":
    sys.exit(main())
