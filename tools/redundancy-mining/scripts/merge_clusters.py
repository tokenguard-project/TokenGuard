"""合并三份独立聚类，并把代表描述换成从原文反查的真本。

## 为什么三份分开聚

382 条自由描述分成三份，交给三个互不可见的 agent 各自归纳。**跨份反复出现
的模式才是稳定的**，只在一份里出现的多半是那个 agent 的主观切法。这是聚类
本身的信度检验，不是为了分摊工作量。

## 为什么不用 agent 给的「代表描述」

实测第一份 19 个类别里有 11 个的代表描述对不上原文——前 15 字能命中、前 25 字
不能，是**半抄半改**。不算编造，但引用不再逐字，直接拿去写手册会出事。

对策是不依赖它自律：它给的 `窗口id` 是可核的（能回 part 文件查），于是代表
描述一律**用窗口 id 反查原文**取真本。引用真实性由脚本保证。

同理，agent 给的 `窗口数` 也不采信（实测与 `窗口id` 数组长度对不上），一律
按去掉假 id 之后的真实数量重算。

用法:
    python merge_clusters.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DIR = "data/clustering"


def load_source() -> dict[str, str]:
    """窗口 id → 原始自由描述。"""
    out = {}
    for f in sorted(glob.glob(os.path.join(DIR, "part*.md"))):
        text = open(f, encoding="utf-8").read()
        for m in re.finditer(r"^### (\w+)\n(.*?)(?=\n### |\Z)", text,
                             re.S | re.M):
            out[m.group(1)] = m.group(2).strip()
    return out


def main() -> int:
    src = load_source()
    print(f"原文 {len(src)} 条自由描述\n")

    cats = []
    for f in sorted(glob.glob(os.path.join(DIR, "result*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:                             # noqa: BLE001
            print(f"{os.path.basename(f)} 无法解析：{e}")
            continue
        part = os.path.basename(f)[6:-5]
        for c in d.get("类别") or []:
            ids = [w for w in (c.get("窗口id") or []) if w in src]
            fake = len(c.get("窗口id") or []) - len(ids)
            mech = (c.get("这类浪费能不能从轨迹里机械地认定") or "").strip()
            cats.append({
                "来源": part,
                "名称": c.get("名称", ""),
                "定义": c.get("定义", ""),
                "什么不算": c.get("什么不算", ""),
                "窗口id": ids,
                "剔除的假id": fake,
                "可机械认定": mech,
                "可核对的条件": c.get("可核对的条件", ""),
                # 代表描述一律取原文，不用 agent 给的
                "代表描述": src[ids[0]] if ids else "",
            })

    print(f"{'来源':4s} {'类别名':30s} {'窗口':>4s} {'假id':>4s}  可机械认定")
    n_mech = 0
    for c in sorted(cats, key=lambda x: (x["来源"], -len(x["窗口id"]))):
        flag = c["可机械认定"].startswith("能")
        n_mech += flag
        print(f"{c['来源']:4s} {c['名称'][:28]:30s} {len(c['窗口id']):4d} "
              f"{c['剔除的假id']:4d}  {c['可机械认定'][:14]}")

    print(f"\n三份合计 {len(cats)} 个类别，其中自称可机械认定的 {n_mech} 个")
    print(f"剔除的假窗口 id 合计 {sum(c['剔除的假id'] for c in cats)} 个")

    out = os.path.join(DIR, "merged.json")
    json.dump(cats, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n→ {os.path.abspath(out)}")
    print("代表描述已全部替换为原文反查的真本。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
