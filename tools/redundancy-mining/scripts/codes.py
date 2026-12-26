"""冗余类型代号表 —— **唯一真源**。

分类正文、类型说明手册、opencode 任务书、校验器全部从这里生成，
不允许任何文档手抄一份。

## 为什么必须只有一份

此前同一张取值表被抄在 `redundancy-taxonomy.md`、`annotation-protocol.md`、
`dataset-observations/agentrx.md` 三处，改一处忘两处，连续三轮对抗性审查
都抓到同一类失同步问题。把表变成代码、文档由代码生成，这个问题才算根治。

## 字段含义

    code      代号，程序内部用
    name      中文名，人读
    criterion 一句话判据
    family    所属族
    observed  **已废弃**，见下

## 为什么删掉 `observed` 字段

它原本是个手工维护的布尔量，标记「这个类型有没有在真实案例里见过」。
手工维护的静态标记注定滞后于数据，实测滞后得很离谱：

    codes.py 标 observed=True     3 个
    判定数据里 ≥2 独立会话        23 个

同一个事实在三处给出三个数字（正文说 21 个未观察、手册按 20/25 推出 5 个、
codes.py 自己是 22 个）。跨文档一致性检查每次都能抓到它。

「有没有观察到」是**可以从判定数据算出来的**，就不该手写。改用
`observed_from_data()` 现算。

另外按 `类型立项标准.md`，「观察到过」也已经不是立项条件了——立项要看
判据能不能机器核对、重测稳定性够不够、有没有 ≥2 个独立会话的实例。
「见过一次」什么都不说明。

用法:
    python codes.py --markdown     # 输出映射表（供文档嵌入）
    python codes.py --prompt       # 输出任务书里用的紧凑版
    python codes.py --observed     # 从判定数据现算每个类型的实例数
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

FAMILIES = {
    "REP": "重复类",
    "EXC": "过量类",
    "VOID": "空转类",
    "MIS": "偏离类",
    "COORD": "协作类",
}


@dataclass(frozen=True)
class Code:
    code: str
    name: str
    criterion: str
    observed: bool = False        # 已废弃，保留只为不破坏旧构造调用
    note: str = ""

    @property
    def family(self) -> str:
        return self.code.split("-")[0]


def observed_from_data(judgments: str = "data/judgments",
                       index: str = "data/windows/_index.json",
                       min_sessions: int = 2) -> dict[str, int]:
    """从判定数据现算每个类型的**独立会话数**。

    独立会话而非实例数：同一个会话里出现两次不算两例，那可能只是这个
    agent 的个人习惯。返回 {代号: 独立会话数}，只含 ≥ min_sessions 的。
    """
    import collections
    import glob
    import json
    import os

    sess: dict[str, set] = collections.defaultdict(set)
    try:
        idx = {m["window_id"]: m["session_id"]
               for m in json.load(open(index, encoding="utf-8"))}
    except Exception:                                      # noqa: BLE001
        return {}
    for f in glob.glob(os.path.join(judgments, "**", "*.json"), recursive=True):
        if "作废" in f:
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        if d.get("有无冗余") != "有":
            continue
        s = idx.get(os.path.basename(f)[:-5])
        if s is None:
            continue
        for t in (d.get("类型") or []):
            sess[t].add(s)
    return {t: len(v) for t, v in sorted(sess.items())
            if len(v) >= min_sessions}


CODES: list[Code] = [
    # ---- 重复类 ----
    Code("REP-EXACT", "重复执行相同操作",
         "同一工具、同一参数再调用一次，期间相关状态没有变化"),
    Code("REP-OVERLAP", "重复读取已经读过的内容",
         "再次读取的范围与此前读过的范围重叠。注意：读同一文件的**不同**"
         "区间是顺序阅读，不算"),
    Code("REP-OSC", "改了又改回原样",
         "把 A 改成 B，之后又改回 A，且中间状态**确实变化过**"),
    Code("REP-CTX", "重新获取上下文里已有的信息",
         "答案已经在此前的对话或工具返回里，却又调用一次去拿"),
    Code("REP-VERIFY", "反复验证同一件事",
         "对同一条断言验证两次以上，其间没有任何可能改变结论的变更"),
    # ---- 过量类 ----
    Code("EXC-SEARCH", "读了大量从未用到的文件",
         "读取过的文件在后续既没有被引用也没有被修改"),
    Code("EXC-BREADTH", "读取范围远超所需",
         "读了整个文件却只用到其中很少几行"),
    Code("EXC-GRAN", "操作切得过碎",
         "一次可以完成的改动被拆成多次往返"),
    Code("EXC-DELIVER", "交付内容超出用户要求",
         "产出了用户没有要求的交付物"),
    Code("EXC-PROSE", "输出啰嗦",
         "大段复述用户或上文已经知道的信息"),
    Code("EXC-DEPTH", "为小目标投入过多步骤",
         "目标本身是必要的，但投入的步骤数明显不成比例"),
    # ---- 空转类 ----
    Code("VOID-EMPTY", "可预见会返回空结果的调用",
         "根据已有信息，事先就应当知道这次调用不会有结果"),
    Code("VOID-RETRY", "不做任何调整就重试",
         "参数完全没有变化又调用一次。**改了参数就不算**"),
    Code("VOID-SELFUNDO", "写了又自己删掉",
         "没有外部要求，agent 自行撤销了刚做的修改"),
    Code("VOID-DEADEND", "走进死路后放弃",
         "整条分支没有产生任何被保留下来的结果"),
    Code("VOID-ENVFAIL", "环境或工具故障导致的空转",
         "失败原因在环境或工具，不在 agent 的决策"),
    # ---- 偏离类 ----
    Code("MIS-TARGET", "改错了对象",
         "修改了不该修改的文件或符号"),
    Code("MIS-SCOPE", "只改了一部分，或改到不该改的地方",
         "修复不完整，或超出了本次任务的范围", observed=True),
    Code("MIS-PREMATURE", "信息不足就动手",
         "关键信息尚未获取就开始修改"),
    Code("MIS-STALE", "违反用户已经说明的要求",
         "用户此前明确说过的约束被违反。**要求必须出现在该行为之前**",
         observed=True),
    Code("MIS-FALSECLAIM", "没核实就声称做完了",
         "断言已经满足要求，但没有验证，之后被推翻", observed=True,
         note="与 MIS-SCOPE 的区别：MIS-SCOPE 是**做得不全**，"
              "MIS-FALSECLAIM 是**没核实就说做完了**。二者常同时出现"),
    # ---- 协作类 ----
    Code("COORD-SUBAGENT", "子任务和主线做了重复的工作",
         "子 agent 重做主线已做的，或主线重做子 agent 已做的，双向都算"),
    Code("COORD-REVERIFY", "不采信子任务的结论又自己做一遍",
         "主线不接受子 agent 的结果，重新执行同样的检查"),
    Code("COORD-HANDOFF", "交接时重复说明上下文",
         "在主线与子任务之间反复重述同样的背景"),
    Code("COORD-PLANCHURN", "反复改计划但实际动作没变",
         "计划被多次重写，但后续行为没有相应变化"),
]

BY_CODE = {c.code: c for c in CODES}

# ---- 其余各层取值 ----

L1_VALENCE = {
    "POS": "正面：用户没有异议，且产物进入了最终结果（或本就无产物）",
    "NEG": "负面：用户提出异议，或产物没有进入最终结果",
}

L2_ATTRIBUTION = {
    "AGENT": "agent 自己造成 —— 要求在该行为之前就已明示，仍被违反",
    "USER-UNDERSPEC": "用户没说清 —— 该要求第一次出现就是在这条反馈里",
    "USER-CHANGE": "用户改主意 —— 该要求与更早的表述矛盾",
    "USER-DIRECTED": "用户明确要求去做的",
    "CO-CONSTRUCTED": "agent 提问、用户部分回答、agent 假设补全共同造成",
    "ENV": "工具、沙箱或仓库状态导致",
}

L5_BASELINE = {
    "R-AVOID": "是冗余，且当时就能知道没必要（可拦截）",
    "R-EXPLORE": "是冗余，但当时无从知道，属探索的必要成本",
    "R-LUCKY": "不是冗余 —— 当时不该做，结果却撞对了",
    "EFFECTIVE": "不是冗余",
    "UNDECIDABLE": "无法判定（例如上下文被压缩，重建不出当时可见的信息）",
}

L6_OUTPUT = {
    "WITH-OUTPUT": "该冗余行为产生了面向用户的交付物",
    "NO-OUTPUT": "该冗余行为没有产生交付物",
}

L7_DIRECTION = {
    "INTENT-DRIFT": "该片段结束时，用户的最终目标仍未达成",
    "STRUCTURAL": "该片段结束时用户的最终目标已达成，只是过程有浪费",
}

D1_RECURRENCE = {
    "ONCE": "只发生一次",
    "RECURRENT": "同类问题在本会话中反复出现",
    "ESCALATING": "反复出现且每次规模递增",
    "PERSISTENT": "贯穿整个会话",
}

D2_ANTECEDENT = {
    "CTX-LOSS": "紧接在上下文压缩之后",
    "TOOL-FAIL": "紧接在工具报错之后",
    "AMBIG-OBS": "上一步的返回结果含糊",
    "NO-FEEDBACK": "缺少能验证对错的反馈信号",
    "SELF-DOUBT": "agent 在怀疑自己此前的结论",
    "NONE": "看不出明显诱因",
}

D3_INTERCEPTION = {
    "REPEAT-SIG": "轨迹里已有可见的重复痕迹",
    "CONSTRAINT-SIG": "用户已经明确说过",
    "ANSWER-PRESENT": "答案已经在上下文里",
    "PLAN-MISMATCH": "计划与实际动作对不上",
    "NONE": "当时没有任何可用于拦截的信号",
}

ENUMS = {
    "L1": L1_VALENCE, "L2": L2_ATTRIBUTION, "L5": L5_BASELINE,
    "L6": L6_OUTPUT, "L7": L7_DIRECTION,
    "D1": D1_RECURRENCE, "D2": D2_ANTECEDENT, "D3": D3_INTERCEPTION,
}


def markdown_table(sessions: dict[str, int] | None = None) -> str:
    """映射表。传入 `observed_from_data()` 的结果就带上实例数一列。

    实例数**不写死在这里** —— 手写的「已观察」标记曾让同一个事实在三处
    给出三个不同的数字，见模块 docstring。
    """
    if sessions is None:
        sessions = observed_from_data()
    out = ["| 代号 | 中文名 | 一句话判据 | 独立会话数 |",
           "|---|---|---|---|"]
    for fam, famname in FAMILIES.items():
        out.append(f"| **{fam}-\\*** | **{famname}** | | |")
        for c in CODES:
            if c.family == fam:
                n = sessions.get(c.code, 0)
                out.append(f"| `{c.code}` | {c.name} | {c.criterion} | "
                           f"{n if n else '—'} |")
    return "\n".join(out)


def prompt_table() -> str:
    """任务书里嵌的紧凑版。"""
    lines = []
    for fam, famname in FAMILIES.items():
        lines.append(f"\n【{famname} {fam}-*】")
        for c in CODES:
            if c.family == fam:
                lines.append(f"  {c.code:18} {c.name} —— {c.criterion}")
    return "\n".join(lines)


def enum_table() -> str:
    out = []
    for layer, d in ENUMS.items():
        out.append(f"\n【{layer}】")
        out.extend(f"  {k:16} {v}" for k, v in d.items())
    return "\n".join(out)


def stats(sessions: dict[str, int] | None = None) -> dict:
    if sessions is None:
        sessions = observed_from_data()
    return {"总数": len(CODES),
            "有 ≥2 独立会话实例": len(sessions),
            "无实例": len(CODES) - len(sessions)}


if __name__ == "__main__":
    if "--markdown" in sys.argv:
        print(markdown_table())
    elif "--prompt" in sys.argv:
        print(prompt_table())
        print(enum_table())
    elif "--observed" in sys.argv:
        s = observed_from_data()
        print(f"{'代号':20s} 独立会话数")
        for t, n in sorted(s.items(), key=lambda x: -x[1]):
            print(f"  {t:18s} {n:4d}")
        gone = [c.code for c in CODES if c.code not in s]
        print(f"\n无实例（或不足 2 个独立会话）的 {len(gone)} 个：")
        print("  " + "、".join(gone) if gone else "  无")
        extra = [t for t in s if t not in {c.code for c in CODES}]
        if extra:
            print(f"\n⚠️ 判定里出现了不在映射表内的代号：{extra}")
    else:
        print(__doc__)
        for k, v in stats().items():
            print(f"  {k}: {v}")
        print("\n实例情况请用 `python codes.py --observed` 现算，"
              "不要在别处写死。")
