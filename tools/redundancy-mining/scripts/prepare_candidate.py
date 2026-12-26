"""生成候选窗口文件 —— 判定者唯一会读到的东西。

## 候选文件包含四块，缺一不可

    1. 任务背景     该会话第一条用户消息。不知道用户到底要什么，
                    就无法判断「多做的那部分」算不算冗余
    2. 编号步骤摘要  每步带**真实 step_idx**，判定者引用的步号必须能
                    回到原始轨迹核对
    3. 客观信号清单  signals.py 算好的可疑步号对。判定者不必自己找重复，
                    只判断这些重复必要不必要
    4. 候选片段表    span_split.py **预先切好**的片段，判定者只能从编号里
                    选，不自己划边界

第 4 点是刻意的：让两个判定者各自划边界，边界不一致会污染下游一切统计
（这原本是标注手册里一个悬而未决的问题）。改成脚本统一预切之后，边界
一致性不再是变量。

## 锚点怎么选

数据集的 `prompt_pushback` 标在 `conversations` 表上，按 session 逐条取
需要上千次 API 调用且该接口不稳定。这里改为**直接从 transcript 里识别**：
用户消息命中反驳词表，或该轮之后出现撤销信号。

锚点只负责「筛出值得看的片段」，**不输出任何冗余结论**——研究设计里
定位与判定严格分开，所以这里用启发式是允许的，误召回由判定环节兜底。

用法:
    python prepare_candidate.py --session <id>            # 单条会话
    python prepare_candidate.py --from-db --limit 100     # 批量，写入库
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db  # noqa: E402
import signals as sig_mod  # noqa: E402
from digest import digest_chars, digest_steps  # noqa: E402
from constraint_trace import find_candidates  # noqa: E402
from span_split import split_episodes, split_spans  # noqa: E402
from transcript_parser import load  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "data", "candidates")

# 反驳词表。命中即视为「用户可能在纠正此前的执行」。
# 宽进严出：这里多召回一些没关系，判定环节会滤掉。
PUSHBACK_RE = re.compile(
    r"(?:"
    r"revert|undo|roll ?back|take .* out|get rid of|remove that|"
    r"don'?t (?:want|do|use|need)|do ?n'?t|stop |no,|nope|"
    r"i (?:said|told you|already said)|as i said|again[,.]|still |"
    r"that'?s (?:not|wrong)|not what i|isn'?t what|why (?:are|did|is)|"
    r"wrong|incorrect|broken|doesn'?t work|does not work|didn'?t work|"
    r"fails?|failing|error|regress|"
    r"撤销|回滚|改回|不要|别|不是我|我说过|我不是说|还在|仍然|又|"
    r"错了|不对|没用|不work|不生效|不管用|为什么还"
    r")", re.I)

# 一次判定最多喂多少字符的摘要。超了从窗口起点裁掉更早的步。
MAX_WINDOW_CHARS = 60_000

# 「我早就说过」类重述标记。用户显式指出自己此前提过同一要求，
# 这几乎必然意味着 agent 违反了已明示的约束。
RESTATE_RE = re.compile(
    r"(?:i (?:thought i )?(?:told|said|asked|mentioned)(?: you)?(?: earlier| before| already)?|"
    r"already (?:told|said|asked)|as i said|like i said|i've said|"
    r"again[,.\s]|still (?:doing|polling|showing|there|not)|"
    r"我(?:早就|已经)?说过|我不是说|之前说过|又来|还在|仍然|再说一次|"
    r"说了多少次|重复说)", re.I)

# 约束关键词提取时要滤掉的通用词，避免拿 "the/this" 去匹配
_KW_STOP = {"the", "this", "that", "you", "your", "and", "but", "for", "with",
            "have", "has", "are", "was", "were", "not", "dont", "don", "can",
            "should", "would", "could", "want", "like", "just", "get", "got",
            "here", "there", "when", "what", "why", "how", "still", "again",
            "думаю", "one", "all", "any", "now", "its", "it's", "let", "make"}


def _anchor_keywords(text: str, top: int = 12) -> str:
    """从 pushback 原文里取实义词，用作约束 C 的检索词。"""
    words = [w.lower() for w in re.findall(r"[a-zA-Z_][\w-]{3,}", text or "")]
    seen: list[str] = []
    for w in words:
        if w not in _KW_STOP and w not in seen:
            seen.append(w)
    return " ".join(seen[:top])


def is_pushback(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 4 or t.startswith(("<environment_context>", "<user_action>")):
        return False
    return bool(PUSHBACK_RE.search(t))


def build_candidates(session_id: str) -> list[dict]:
    """为一条会话生成全部候选窗口。"""
    _, steps = load(session_id)
    by_idx = {s.step_idx: s for s in steps}
    episodes = split_episodes(steps)
    if not episodes:
        return []

    out: list[dict] = []
    for i, ep in enumerate(episodes):
        anchor = by_idx.get(ep["step_start"])
        if anchor is None or not is_pushback(anchor.text):
            continue
        # 研究对象 = 上一条用户要求 → 本条 pushback 之前的完整执行片段
        prev = episodes[i - 1] if i > 0 else None
        lo = prev["step_start"] if prev else steps[0].step_idx
        hi = ep["step_start"]
        if hi - lo < 2:
            continue

        sigs = sig_mod.detect(steps, lo, hi + 1)
        segs = split_spans(steps, {"step_start": lo, "step_end": hi - 1})

        # 约束线索：pushback 里主张的要求，此前是否已由用户说过？
        kws = _anchor_keywords(anchor.text)
        prior = [h for h in find_candidates(steps, kws, lo, top=3)
                 if h["match_ratio"] >= 0.25] if kws else []
        restated = bool(RESTATE_RE.search(anchor.text or ""))

        out.append({
            "candidate_id": f"{session_id}#{hi}",
            "session_id": session_id,
            "anchor_step": hi,
            "anchor_kind": "pushback",
            "anchor_text": (anchor.text or "")[:2000],
            "win_start": lo,
            "win_end": hi,
            "n_signals": len(sigs),
            "signals": sigs,
            "n_segments": len(segs),
            "segments": segs,
            "restated": restated,
            "prior_constraint": prior,
            "digest_chars": digest_chars(steps, lo, hi),
        })
    return out


def routes(cand: dict) -> list[str]:
    """记录该候选命中了哪些线索通道。**只作记录，不作过滤。**

    A 客观信号  —— 窗口内有重复/空转/撤销等机器可检出的痕迹
    B 用户重述  —— 用户明说「我早就讲过」
    C 约束溯源  —— pushback 主张的要求能在窗口之前的用户消息里找到出处
    """
    r = []
    if cand["n_signals"]:
        r.append("A:客观信号")
    if cand["restated"]:
        r.append("B:用户重述先前要求")
    if cand["prior_constraint"]:
        h = cand["prior_constraint"][0]
        r.append(f"C:要求在步 {h['step_idx']} 已出现（匹配 {h['match_ratio']}）")
    return r


def keeps(cand: dict, min_signals: int = 0) -> tuple[bool, str]:
    """候选是否进入判定队列。**默认全部保留。**

    ## 为什么不设信号闸门

    起初用「窗口内至少有 1 条客观信号」做闸门，实测在轮询案上**丢掉了
    3 个已知 pushback 中的 2 个**（2019、2332）。原因是结构性的：

    > `MIS-*` 类冗余（违反已明示要求、静默替换方案）**不产生任何重复
    > 信号**——agent 没有重复调用，它是在高效地做错的东西。

    补了「用户重述」「约束溯源」两条通道后仍漏掉 2019，因为用户抱怨用的
    词（polling）在原始要求里根本没出现过——agent 换了机制，用户只能用
    新机制的名字来抱怨。词汇匹配对这种情况天然无解。

    继续加启发式只会继续漏。而实测闸门只省 25% 成本（12M → 9M token），
    却会让语料系统性偏向重复类，然后「发现」偏离类罕见——**那是过滤器
    的产物，不是数据的事实**，并且恰好会抹掉本研究仅有的两条确认案例
    所属的形态。

    所以：全部 pushback 锚点都进 Pass A，由模型做召回；客观信号退回它
    本来的角色——**候选文件里的提示，不是过滤器**。

    `min_signals > 0` 仍可显式开启闸门，用于对照实验：报告「若只用信号
    过滤会漏掉多少」本身就是一项方法学发现。
    """
    r = routes(cand)
    if min_signals and cand["n_signals"] < min_signals:
        return False, "被信号闸门丢弃"
    return True, "｜".join(r) if r else "仅 pushback 锚点"


def render(cand: dict, steps) -> str:
    """渲染候选文件。这是判定者看到的全部内容。"""
    by_idx = {s.step_idx: s for s in steps}
    first_user = next((s for s in steps if s.kind == "user"
                       and not (s.text or "").lstrip().startswith("<")), None)

    lo, hi = cand["win_start"], cand["win_end"]
    body = digest_steps(steps, lo, hi)
    if len(body) > MAX_WINDOW_CHARS:      # 从头裁，保留靠近 pushback 的部分
        body = "…（更早的步骤因过长已省略）…\n" + body[-MAX_WINDOW_CHARS:]

    seg_lines = "\n".join(
        f"  片段 {s['span_idx']}: 步 {s['step_start']}–{s['step_end']}"
        f"（{s['n_steps']} 步，其中 {s['n_calls']} 次工具调用"
        + ("，含上下文压缩" if s["has_compaction"] else "")
        + ("，子 agent" if s["is_sidechain"] else "") + "）"
        for s in cand["segments"]) or "  （无）"

    return f"""# 候选 {cand['candidate_id']}

## 一、用户最初要的是什么

[{first_user.step_idx if first_user else '?'}] {(first_user.text if first_user else '（未取到）')[:3000]}

## 二、用户在这里提出了反馈（锚点，步 {cand['anchor_step']}）

{cand['anchor_text']}

> 研究对象是**这条反馈之前**的执行片段（步 {lo}–{hi - 1}）。
> 请判断：这段执行里有没有本可以不做的部分？

## 三、脚本检出的客观信号（{cand['n_signals']} 条）

> 信号**不等于冗余**。例如「重复读取」在工具不支持增量读取时是必要代价。
> 信号只是告诉你「这里值得看一眼」，必要与否由你判断。

{sig_mod.render(cand['signals'])}

## 四、候选片段（已预先切好，只能从这些编号里选）

{seg_lines}

## 五、执行过程（步 {lo}–{hi - 1}）

```
{body}
```
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--from-db", action="store_true")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--model-prefix", default="claude-opus",
                    help="只处理主模型以此开头的会话")
    ap.add_argument("--min-signals", type=int, default=0,
                    help="信号闸门下限。默认 0=不过滤（见 keeps() 文档说明）")
    ap.add_argument("--write", action="store_true", help="写候选文件与入库")
    args = ap.parse_args()

    conn = db.connect()
    if args.session:
        sids = [args.session]
    elif args.from_db:
        rows = conn.execute(
            "SELECT session_id FROM sessions WHERE screen_error IS NULL "
            "AND main_model LIKE ? ORDER BY row_offset LIMIT ?",
            (args.model_prefix + "%", args.limit)).fetchall()
        sids = [r["session_id"] for r in rows]
    else:
        print(__doc__)
        return 2

    os.makedirs(OUT_DIR, exist_ok=True)
    kept = dropped = failed = 0
    sizes: list[int] = []
    for n, sid in enumerate(sids, 1):
        try:
            cands = build_candidates(sid)
            _, steps = load(sid)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [{n}/{len(sids)}] {sid[:8]} 失败: "
                  f"{type(exc).__name__}: {exc}"[:120])
            continue
        for c in cands:
            ok, why = keeps(c, args.min_signals)
            if not ok:
                dropped += 1
                continue
            c["keep_reason"] = why
            kept += 1
            sizes.append(c["digest_chars"])
            if args.write:
                # 单条会话测试时该 session 可能不在抽样框里，补一行占位，
                # 否则外键约束会挡下候选写入
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (session_id, agent) "
                    "VALUES (?, '(手工指定)')", (sid,))
                fn = c["candidate_id"].replace("#", "_") + ".md"
                with open(os.path.join(OUT_DIR, fn), "w", encoding="utf-8") as fh:
                    fh.write(render(c, steps))
                conn.execute(
                    "INSERT OR REPLACE INTO candidates (candidate_id,session_id,"
                    "anchor_step,anchor_kind,anchor_text,win_start,win_end,"
                    "n_signals,signals,n_segments,digest_chars,keep_reason,"
                    "status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'pending')",
                    (c["candidate_id"], c["session_id"], c["anchor_step"],
                     c["anchor_kind"], c["anchor_text"], c["win_start"],
                     c["win_end"], c["n_signals"],
                     json.dumps(c["signals"], ensure_ascii=False),
                     c["n_segments"], c["digest_chars"], why))
        if args.write and n % 10 == 0:
            conn.commit()
        print(f"  [{n}/{len(sids)}] {sid[:8]} → 候选 {len(cands)}，"
              f"累计留存 {kept}", end="\r", flush=True)
    conn.commit()
    print()

    print(f"\n会话 {len(sids)}｜解析失败 {failed}｜候选留存 {kept}｜"
          f"因信号不足丢弃 {dropped}")
    if sizes:
        sizes.sort()
        avg = sum(sizes) / len(sizes)
        med = sizes[len(sizes) // 2]
        # 实际喂给模型的会被 MAX_WINDOW_CHARS 截断，成本按截断后算
        billed = sum(min(x, MAX_WINDOW_CHARS) for x in sizes)
        print(f"候选窗口摘要：中位 {med/1000:.1f}K 字符 ≈ {med/4/1000:.1f}K token"
              f"｜均值 {avg/1000:.1f}K｜最大 {sizes[-1]/1000:.0f}K")
        print(f"预计 Pass A 总量 ≈ {billed/4/1e6:.2f}M token"
              f"（按每窗上限 {MAX_WINDOW_CHARS//1000}K 字符截断后计）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
