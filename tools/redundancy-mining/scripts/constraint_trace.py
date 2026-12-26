"""L2 关卡：约束首次出现位置检验（P_first 检验）。

回答的问题是：这段浪费是 agent 造成的，还是用户 prompt 不清造成的？

  P_first < P_act 且 C 表述未变  →  AGENT            （约束已明示仍违反）
  C 首次出现即在 pushback 本身   →  USER-UNDERSPEC   （出局）
  P_first < P_act 但与更早矛盾   →  USER-CHANGE      （出局）
  用户明确指示去做的             →  USER-DIRECTED    （出局）
  agent 提问 + 用户部分回答补全  →  CO-CONSTRUCTED   （出局，双标注仲裁）
  工具 / 沙箱 / 仓库状态导致     →  ENV              （出局）

⚠️ 本脚本**不做判定**，只产出候选位置供人工裁定。
   约束的语义等价识别（换词、分散多轮、隐含）无法自动化，
   这正是当初要求记录 L2_confidence 的原因。

用法:
    python constraint_trace.py <session_id|path.jsonl> <P_act> "关键词1 关键词2 ..."
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transcript_parser import ASSISTANT, USER, Step, load  # noqa: E402

STOP = {"the", "a", "an", "and", "or", "to", "of", "is", "it", "in", "on", "for",
        "we", "i", "you", "that", "this", "be", "do", "so", "if", "when", "not"}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z_][\w-]{2,}", text.lower())
            if w not in STOP}


def find_candidates(
    steps: list[Step], keywords: str, p_act: int, top: int = 8
) -> list[dict]:
    """在 P_act 之前的用户消息中找约束 C 的候选首次出现位置。

    只搜用户消息——约束的来源必须是用户。agent 自己说过的不算「用户已明示」。
    这一点是 L2 的核心：轮询案里 agent 在 1960 提出了轮询方案，
    但用户的约束在 1955，两者不能混。
    """
    want = _tokens(keywords)
    if not want:
        return []

    hits = []
    for st in steps:
        if st.kind != USER or st.step_idx >= p_act:
            continue
        text = (st.text or "").strip()
        if not text or text.startswith(("<environment_context>", "<user_action>")):
            continue
        got = _tokens(text)
        overlap = want & got
        if not overlap:
            continue
        hits.append({
            "step_idx": st.step_idx,
            "match_ratio": round(len(overlap) / len(want), 3),
            "matched": sorted(overlap),
            "quote": re.sub(r"\s+", " ", text)[:400],
        })

    hits.sort(key=lambda h: (-h["match_ratio"], h["step_idx"]))
    return hits[:top]


def agent_proposals(steps: list[Step], keywords: str, p_act: int,
                    window: int = 40) -> list[dict]:
    """找 P_act 附近 agent 自己提出该做法的位置。

    用于识别「agent 静默替换了用户给的机制」这一情形：
    若 agent 在提案中改变了用户已明示的机制而未加说明，
    即使用户随后概括性批准，责任仍在 agent
    （概括性批准规则，见 docs/research/empirical-study/dataset/case-notes/swe-chat/EP-019d4c8b-polling.md）。
    """
    want = _tokens(keywords)
    out = []
    for st in steps:
        if st.kind != ASSISTANT:
            continue
        if not (p_act - window <= st.step_idx <= p_act + window):
            continue
        got = _tokens(st.text or "")
        overlap = want & got
        if overlap:
            out.append({
                "step_idx": st.step_idx,
                "matched": sorted(overlap),
                "quote": re.sub(r"\s+", " ", st.text)[:400],
            })
    return out


def report(session_or_path: str, p_act: int, keywords: str,
           threshold: float = 0.6) -> dict:
    """threshold: 认定该条用户消息「完整表达了约束 C」的最低词重合率。

    手册 §4.4 要求「取能完整表达 C 的最早位置」——所以不能对全部候选取
    最小 step_idx，那会把只沾了一两个词的无关消息当成 P_first。
    只在达到阈值的候选里取最早。阈值本身是启发式，最终仍须人工确认。
    """
    _fmt, steps = load(session_or_path)
    cands = find_candidates(steps, keywords, p_act)

    strong = [c for c in cands if c["match_ratio"] >= threshold]
    p_first = min((c["step_idx"] for c in strong), default=None)
    best = max(cands, key=lambda c: c["match_ratio"], default=None)

    if p_first is not None:
        suggested = "AGENT (待人工确认约束语义等价)"
    elif best is not None:
        suggested = (f"存疑：最强候选仅 {best['match_ratio']} < 阈值 {threshold}。"
                     " 可能是换词表述或分散多轮 → 人工确认，L2_confidence 记 low")
    else:
        suggested = "USER-UNDERSPEC (P_act 之前未见用户表述) — 待人工确认"

    return {
        "P_act": p_act,
        "keywords": keywords,
        "threshold": threshold,
        "P_first": p_first,
        "P_first_quote": next((c["quote"] for c in strong
                               if c["step_idx"] == p_first), None),
        "best_match_step": best["step_idx"] if best else None,
        "best_match_ratio": best["match_ratio"] if best else None,
        "suggested_L2": suggested,
        "user_candidates": cands,
        "agent_proposals_near_P_act": agent_proposals(steps, keywords, p_act),
        "REMINDER": (
            "本输出为候选，非判定。必须回到原文确认约束语义等价，"
            "并在 annotations.jsonl 填 P_first_quote 与 L2_confidence。"
            " 若 agent 在 P_act 处的提案改变了用户已明示的机制而未说明，"
            "即使用户随后概括性批准，仍判 AGENT（手册 §4.5）。"
        ),
    }


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    print(json.dumps(report(sys.argv[1], int(sys.argv[2]), sys.argv[3], thr),
                     ensure_ascii=False, indent=1))
