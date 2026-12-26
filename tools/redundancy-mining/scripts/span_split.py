"""episode 与 span 切分。

**定义的权威出处是 `docs/research/empirical-study/README.md` 的「分析单元」一节**，
这里只作速查。文档名与代码名的对照：本文件的 `episode` 在文档里叫**窗口**，
`span` 叫**片段**。两套名字长期并存，代码不改名。

层级: trace ⊃ episode ⊃ span ⊃ step

episode = 相邻两条用户要求之间的执行片段
span    = episode 内服务于同一子目标的连续步骤区间（标注单位）

span 切分规则（按序判定，命中即断开）:
  1 agent 声明了新的子目标
  2 操作对象整体切换（换文件簇 / 换工具族）
  3 用户介入
  4 一次写操作完成并进入验证
  强制 forced-30: 四条都不命中但已超过 30 步

本脚本产出的是**机器建议边界**，不是最终切分。标注者必须复核，
不一致处按 README「分析单元」一节裁定。规则 1（子目标声明）依赖自然语言判断，
机器只能给出弱信号，标注者复核的重点就在这里。

用法:
    python span_split.py <session_id|path.jsonl> [--json]
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transcript_parser import (  # noqa: E402
    ASSISTANT, CALL, COMPACT, THINKING, USER, Step, load,
)

MAX_SPAN_STEPS = 30

# 规则 1 的弱信号：子目标声明。命中只是候选，需人工复核。
GOAL_MARKERS = re.compile(
    r"\b(now (i|let me|i'll)|next(,| i)|then i'll|i'm (now )?(going to|implementing|"
    r"switching|adding|checking|reading)|let me (now )?(check|read|look|verify|run)|"
    r"first,? i|after that)\b",
    re.IGNORECASE,
)

READ_TOOLS = {"read", "grep", "glob", "read_file", "search", "rg", "ls", "find"}
WRITE_TOOLS = {"edit", "write", "notebookedit", "write_file", "edit_file", "apply_patch"}
VERIFY_HINTS = re.compile(r"\b(test|pytest|jest|vitest|build|lint|tsc|typecheck|"
                          r"cargo|make|npm run|pnpm)\b", re.IGNORECASE)


def _tool_family(step: Step) -> str:
    """读取族 / 写入族 / 验证族 —— 规则 2 的「工具族」。"""
    tool = (step.tool or "").lower()
    blob = f"{step.target} {step.text}"
    if tool in WRITE_TOOLS or "apply_patch" in tool:
        return "write"
    if VERIFY_HINTS.search(blob):
        return "verify"
    if tool in READ_TOOLS or tool.startswith(("exec", "local_shell", "bash")):
        return "read"
    return "other"


def _object_key(step: Step) -> str:
    """操作对象的粗粒度标识：取路径的前两段目录，用于判断「换文件簇」。"""
    tgt = step.target or ""
    m = re.search(r"[\w./-]*/[\w./-]+", tgt)
    path = m.group(0) if m else tgt
    parts = [p for p in path.split("/") if p and not p.startswith("-")]
    return "/".join(parts[:2]) if parts else ""


def split_episodes(steps: list[Step]) -> list[dict]:
    """按用户要求切 episode。跳过 environment_context 之类的注入消息。"""
    starts = [
        s.step_idx for s in steps
        if s.kind == USER and s.text.strip()
        and not s.text.lstrip().startswith(("<environment_context>", "<user_action>"))
    ]
    episodes = []
    for i, start in enumerate(starts):
        end = starts[i + 1] - 1 if i + 1 < len(starts) else steps[-1].step_idx
        episodes.append({"episode_idx": i, "step_start": start, "step_end": end})
    return episodes


def split_spans(steps: list[Step], episode: dict) -> list[dict]:
    """在一个 episode 内切 span，返回带命中规则的建议边界。"""
    inner = [
        s for s in steps
        if episode["step_start"] <= s.step_idx <= episode["step_end"]
        and s.kind in (USER, ASSISTANT, THINKING, CALL, COMPACT)
    ]
    if not inner:
        return []

    spans: list[dict] = []
    cur: list[Step] = []
    rule = 3 if inner[0].kind == USER else 0  # episode 起点本就是用户介入
    prev_family = prev_obj = None
    saw_write = False

    def flush(reason: int) -> None:
        nonlocal cur, saw_write, prev_family, prev_obj
        if cur:
            spans.append({
                "span_idx": len(spans),
                "step_start": cur[0].step_idx,
                "step_end": cur[-1].step_idx,
                "split_rule": rule,
                "n_steps": len(cur),
                "n_calls": sum(1 for s in cur if s.kind == CALL),
                "has_compaction": any(s.kind == COMPACT for s in cur),
                "is_sidechain": any(s.is_sidechain for s in cur),
                "next_rule": reason,
            })
        cur = []
        saw_write = False
        prev_family = prev_obj = None

    for step in inner:
        hit = 0
        if step.kind == USER and cur:
            hit = 3
        elif step.kind in (ASSISTANT, THINKING) and GOAL_MARKERS.search(step.text or ""):
            if cur:
                hit = 1
        elif step.kind == CALL:
            fam, obj = _tool_family(step), _object_key(step)
            # 规则 4：写完进入验证
            if saw_write and fam == "verify":
                hit = 4
            # 规则 2：工具族或文件簇整体切换
            elif cur and prev_family and fam != prev_family and fam != "other":
                hit = 2
            elif cur and prev_obj and obj and obj != prev_obj and fam == prev_family:
                hit = 2
            prev_family, prev_obj = fam, (obj or prev_obj)
            if fam == "write":
                saw_write = True

        if hit == 0 and len(cur) >= MAX_SPAN_STEPS:
            hit = -30  # forced

        if hit:
            flush(hit)
            rule = hit
        cur.append(step)

    flush(0)
    return spans


def segment(session_or_path: str) -> dict:
    fmt, steps = load(session_or_path)
    episodes = split_episodes(steps)
    out_spans = []
    for ep in episodes:
        for sp in split_spans(steps, ep):
            sp["episode_idx"] = ep["episode_idx"]
            out_spans.append(sp)
    forced = sum(1 for s in out_spans if s["split_rule"] == -30)
    return {
        "format": fmt,
        "n_steps": len(steps),
        "n_episodes": len(episodes),
        "n_spans": len(out_spans),
        "forced_30_spans": forced,
        "episodes": episodes,
        "spans": out_spans,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    res = segment(sys.argv[1])
    if "--json" in sys.argv:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("episodes", "spans")},
                         ensure_ascii=False, indent=1))
        print(f"\n  forced-30 比例: {res['forced_30_spans']}/{res['n_spans']}"
              "  ← 偏高说明切分规则在该 trace 上失效，须人工复核")
