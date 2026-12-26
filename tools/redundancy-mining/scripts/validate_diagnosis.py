"""校验诊断产出：引用是否逐字真实，论点是否真的成立。

外包结果一律不盲信。这里查两层：

  **第一层 · 引用真实性**  `A的理由原文` / `B的理由原文` 必须逐字出现在该
  窗口的判定 JSON 里。对不上就是编造，整条作废。

  **第二层 · 论点成立性**  光有真引用不够。抽查发现过一种情况：引用逐字真实，
  但截取的是理由开头（讲任务背景那段），并不支撑它想论证的分歧。所以还要
  独立核对——该窗口的多份判定，类型集合是不是真的不一致。

第二层是这个脚本的价值所在。第一层只能挡编造，挡不住「引用了不相干的真话」。

用法:
    python validate_diagnosis.py [--dir data/diagnosis]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from validate_judgment import _norm  # noqa: E402

QUOTE_HEAD = 60          # 逐字比对取引用前这么多字，够判真伪又容忍尾部截断


def judgments_of(wid: str, root: str = "data/judgments") -> list[dict]:
    out = []
    for f in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        if os.path.basename(f).startswith(wid[:16]):
            try:
                out.append(json.load(open(f, encoding="utf-8")))
            except Exception:                              # noqa: BLE001
                pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/diagnosis")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(args.dir, "*.json")))
    if not files:
        print(f"{args.dir} 下还没有诊断产出")
        return 1

    ok_q = bad_q = ok_c = bad_c = 0
    print(f"{'类型':18s} {'歧义点':>5s} {'引用真':>6s} {'论点成立':>8s}  备注")
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:                             # noqa: BLE001
            print(f"{os.path.basename(f):18s}  JSON 无法解析：{e}")
            continue
        code = d.get("类型") or os.path.basename(f)[:-5]
        pts = d.get("歧义点") or []
        nq = nc = 0
        notes = []
        for a in pts:
            wid = (a.get("证据窗口") or "").strip()
            js = judgments_of(wid)
            texts = [_norm((j.get("责任理由") or "") + " " + (j.get("理由") or ""))
                     for j in js]

            # 第一层：引用逐字命中
            hits = 0
            for tag in ("A的理由原文", "B的理由原文"):
                q = _norm(a.get(tag) or "")[:QUOTE_HEAD]
                if q and any(q in t for t in texts):
                    hits += 1
            if hits == 2:
                nq += 1
                ok_q += 1
            else:
                bad_q += 1
                notes.append(f"{wid[:8]}…引用对不上")

            # 第二层：该窗口的多份判定，类型集合是否真的不一致
            sets = [frozenset(j.get("类型") or []) for j in js]
            if len(js) >= 2 and len(set(sets)) >= 2:
                nc += 1
                ok_c += 1
            else:
                bad_c += 1
                reason = ("只有 1 份判定" if len(js) < 2
                          else "两份判定类型相同")
                notes.append(f"{wid[:8]}…{reason}")

        veto = "  ⚠️ 建议废弃" if d.get("建议废弃") else ""
        print(f"{str(code):18s} {len(pts):5d} {nq:6d} {nc:8d}"
              f"  {'；'.join(notes[:2])}{veto}")

    tot_q, tot_c = ok_q + bad_q, ok_c + bad_c
    print(f"\n引用真实性  {ok_q}/{tot_q} 通过"
          f"（{100*ok_q//max(tot_q,1)}%）")
    print(f"论点成立性  {ok_c}/{tot_c} 通过"
          f"（{100*ok_c//max(tot_c,1)}%）")
    print("\n论点不成立 = 该窗口只有一份判定、或两份判定的类型集合其实相同，"
          "\n即 agent 声称的「两个标注者分歧」并不存在。这一条挡的是"
          "「引用了真话但论证不成立」。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
