"""把 trace 摘要成「编号步骤清单」，供判定者阅读。

## 为什么必须摘要

实测 35 条缓存 transcript 共 198MB，**平均 6.0MB 一条**（约 150 万 token）。
1000 条原样喂给模型是约 14 亿 token，完全不可行。

摘要规则按「判定冗余到底需要看什么」定：

    用户消息    全留   —— 约束、要求、pushback 都在这里，删一个字都可能丢证据
    assistant   全留   —— 提案和「我已经做完了」这类声称在这里
    thinking    前 300 字 —— 子目标声明在开头，后面的推理细节不影响冗余判定
    工具调用    只留 `工具名(对象)` —— 判重复靠的是调用签名，不是参数全文
    工具结果    前 200 字 + 字节数 + 内容哈希
                          —— 哈希让「两次调用返回是否完全相同」可机器判定，
                             比让模型读两遍全文既准又便宜

实测整体压缩 **34 倍**（198MB → 5.8MB），锚点窗口中位数 2.0K token。

## 哈希的用途

`sha` 前 8 位相同 = 两次调用返回内容完全一致。signals.py 用它判
`REP-EXACT`，判定者不需要自己比对。
"""

from __future__ import annotations

import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transcript_parser import Step, load  # noqa: E402

THINKING_HEAD = 300
RESULT_HEAD = 200
TARGET_HEAD = 120

ROLE_LABEL = {
    "user": "用户",
    "assistant": "AGENT",
    "thinking": "思考",
    "call": "调用",
    "result": "结果",
    "compact": "【上下文压缩】",
    "meta": "元",
    "other": "其他",
}


def content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:8]


def digest_step(s: Step) -> str:
    """单步摘要。返回不含步号前缀的正文。"""
    if s.kind == "user":
        return f"用户: {s.text}"
    if s.kind == "assistant":
        return f"AGENT: {s.text}"
    if s.kind == "thinking":
        t = s.text or ""
        clipped = t[:THINKING_HEAD] + ("…" if len(t) > THINKING_HEAD else "")
        return f"思考: {clipped}"
    if s.kind == "call":
        tgt = (s.target or "")[:TARGET_HEAD]
        return f"调用 {s.tool}({tgt})"
    if s.kind == "result":
        t = s.text or ""
        head = t[:RESULT_HEAD].replace("\n", " ")
        return (f"结果 → {len(t)}字 sha={content_hash(t)}"
                + (f" | {head}…" if head else ""))
    if s.kind == "compact":
        return "【上下文被压缩 —— 此前内容 agent 已看不到】"
    return f"{ROLE_LABEL.get(s.kind, s.kind)}: {(s.text or '')[:80]}"


def digest_steps(steps: list[Step], lo: int = 0, hi: int | None = None,
                 skip_sidechain: bool = False) -> str:
    """把 [lo, hi) 区间摘要成带真实 step_idx 的编号清单。

    步号用的是 Step.step_idx（轨迹中的真实位置），不是窗口内的序号——
    判定者引用的步号必须能回到原始轨迹核对。
    """
    hi = len(steps) if hi is None else hi
    lines = []
    for s in steps[lo:hi]:
        if skip_sidechain and s.is_sidechain:
            continue
        mark = "↳" if s.is_sidechain else " "
        lines.append(f"[{s.step_idx}]{mark}{digest_step(s)}")
    return "\n".join(lines)


def digest_chars(steps: list[Step], lo: int = 0, hi: int | None = None) -> int:
    """摘要后的字符数，用于成本估算，不实际拼字符串。"""
    hi = len(steps) if hi is None else hi
    n = 0
    for s in steps[lo:hi]:
        if s.kind in ("user", "assistant"):
            n += len(s.text or "") + 10
        elif s.kind == "thinking":
            n += min(len(s.text or ""), THINKING_HEAD) + 10
        elif s.kind == "call":
            n += len(s.tool or "") + min(len(s.target or ""), TARGET_HEAD) + 20
        elif s.kind == "result":
            n += min(len(s.text or ""), RESULT_HEAD) + 40
        else:
            n += 40
    return n


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        print("用法: python digest.py <session_id|path> [起始步] [结束步]")
        return 2
    fmt, steps = load(sys.argv[1])
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else None
    text = digest_steps(steps, lo, hi)
    raw = os.path.getsize(sys.argv[1]) if os.path.exists(sys.argv[1]) else None
    print(text)
    print(f"\n--- 格式 {fmt}｜步数 {len(steps)}｜摘要 {len(text)} 字符"
          + (f"｜原始 {raw/1e6:.1f}MB｜压缩 {raw/max(len(text),1):.0f}x"
             if raw else "") + " ---", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
