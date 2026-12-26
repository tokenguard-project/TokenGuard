"""为 B 组（第二位标注者）准备窗口集：candidate + control 混在一起。

两件事必须同时成立，负对照才有效：

  1. **control 窗口混进同一个池子**，agent 不知道哪些是对照。单独派一批
     control 出去，等于告诉模型「这批大概没有冗余」，对照就白做了。
  2. **窗口文件不能带任何组别痕迹**。

## 为什么 B 轮必须整节删掉「召回信号」

第 2 点上有个一眼看不出的漏洞：control 窗口是**零信号**选出来的，所以它们的
「二、召回信号」节一律是「（无）」；而 1000 个 candidate 里**没有一个**是
「（无）」。只要保留这一节，两组就 100% 可辨，混不混在一起都没用。

没有不造假的补法——总不能给对照组编造信号。所以 B 轮对**所有**窗口一律去掉
这一节，两组由此完全同形。

代价与取舍：

  · A 组看过召回信号，B 组没有，材料不完全相同，**κ 会被低估**。
    低估是保守方向，报「κ 的下界」不影响结论的成立，反过来则会高估信度。
  · 负对照在 B 组内部是自洽的：同样的材料、同样的条件，两组阳性率可直接比。
  · 附带好处：A 与 B 的差异里有一部分正是「给不给召回提示」的影响，
    这本身是可报告的量。

组别归属只存在于 `_membership.json` 里，判定 agent 看不到它。

用法:
    python prepare_round_b.py --out data/windows-b
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

SEED = 20260806

# 「## 二、召回信号」整节，含末尾空行，到「## 三」之前
SIGNAL_SECTION = re.compile(r"## 二、召回信号.*?(?=## 三、)", re.S)

# 召回规则 id，形如 [R1.correction]、[R6.agent_change_uncommitted]
RULE_ID = re.compile(r"\[R\d+\.[a-z_]+\]")


def strip_signals(body: str) -> str:
    """删掉召回信号节，并把后面的节号往前挪，不留下「缺了一节」的痕迹。"""
    body = SIGNAL_SECTION.sub("", body)
    return body.replace("## 三、执行过程", "## 二、执行过程")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/windows")
    ap.add_argument("--control", default="data/windows-control")
    ap.add_argument("--out", default="data/windows-b")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    metas, membership = [], {}

    for src, kind in ((args.candidates, "candidate"), (args.control, "control")):
        idx_path = os.path.join(src, "_index.json")
        if not os.path.exists(idx_path):
            print(f"缺少 {idx_path}，先跑 export_windows.py")
            return 1
        for m in json.load(open(idx_path)):
            wid = m["window_id"]
            f = os.path.join(src, f"{wid}.md")
            if not os.path.exists(f):
                continue
            body = strip_signals(open(f, encoding="utf-8").read())
            # 只查我们自己生成的结构，不查正文——trace 里出现英文
            # "signal" 是家常便饭（agent 在聊 "effectiveness signals"），
            # 拿它当泄露信号会误报整整 64 个窗口
            leaks = [s for s in ("## 二、召回信号", "signal_origin",
                                 "dataset_llm_annotation", "independent_script",
                                 "window_kind") if s in body]
            if leaks or RULE_ID.search(body):
                print(f"⚠️ {wid[:12]}… 剥离后仍残留 {leaks or '规则 id'}，"
                      f"会泄露组别")
            open(os.path.join(args.out, f"{wid}.md"), "w",
                 encoding="utf-8").write(body)
            metas.append(m)
            membership[wid] = kind

    # 打乱后写 _index.json：驱动脚本按它分批，顺序里不能残留「先全是
    # candidate 再全是 control」这种结构
    random.Random(SEED).shuffle(metas)
    json.dump(metas, open(os.path.join(args.out, "_index.json"), "w"),
              ensure_ascii=False, indent=1)

    # 组别单独存放，且**不放在窗口目录里** —— 那个目录会整个交给 agent
    mp = os.path.join(os.path.dirname(args.out.rstrip("/")), "_membership.json")
    json.dump(membership, open(mp, "w"), ensure_ascii=False, indent=1)

    n_c = sum(v == "candidate" for v in membership.values())
    n_k = len(membership) - n_c
    print(f"B 组窗口池 {len(metas)} 个 → {os.path.abspath(args.out)}")
    print(f"  candidate {n_c}｜control {n_k}（混合后不可辨）")
    print(f"  组别归属 → {os.path.abspath(mp)}（不要放进 agent 的工作目录）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
