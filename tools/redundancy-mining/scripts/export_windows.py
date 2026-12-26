"""把学弟召回的候选窗口导出成可判定的候选文件。

输入：`candidates-1k.sqlite`（只做召回，schema 里刻意没有冗余判定字段）
输出：每个窗口一个 markdown，结构与 opencode 判定任务书一一对应

## 为什么要重新导出而不是直接喂库

窗口原文合计 148M 字符（约 3700 万 token），中位 30.6K 但均值 148.3K ——
长尾极重，最大一个窗口 405 万字符。直接喂给模型既贵又超上下文。

按 digest.py 的规则摘要后（用户与 assistant 全留、思考截断、工具结果只留
头部与哈希），实测压缩约一个数量级。

用法:
    python export_windows.py --limit 1000 --out ../data/windows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BUNDLE = os.environ.get(
    "SWECHAT_BUNDLE",
    "/Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite")

THINK_HEAD, RESULT_HEAD, META_HEAD = 300, 200, 0

# 单个候选喂给模型的上限。
#
# 定在 15K 字符（约 375 行）是因为 opencode 的 Read 一次只取 500 行，
# 超过就要翻页——实测 16 个 agent 并发时，翻页让每个窗口要读 3 次，
# 20 分钟才处理 3 个窗口，一批要跑 7 小时。
#
# 实测分布：中位 6.1K、75 分位 14.9K，所以 15K 只截断 24% 的窗口，
# 而这 24% 采用**保留头尾、丢中间**的方式：任务背景在头，pushback 锚点
# 在尾，中间的重复探索恰恰是信息密度最低的部分。
MAX_CHARS = 15_000
HEAD_KEEP = 3_000           # 头部保留量，够看清 agent 最初怎么理解任务

ROLE_CN = {"user": "用户", "assistant": "AGENT", "tool_result": "结果",
           "tool_use": "调用", "thinking": "思考", "metadata": "元"}


def _h(s: str) -> str:
    return hashlib.sha256((s or "").encode()).hexdigest()[:8]


def digest_event(r: sqlite3.Row) -> str | None:
    """单个事件摘要。返回 None 表示该事件不进摘要。"""
    role, tt = r["role"], r["turn_type"]
    content = r["content"] or ""
    n = r["turn_number"]

    if role == "metadata" or tt in ("progress", "file-history-snapshot",
                                    "queue-operation", "system"):
        return None                                   # 元数据不进摘要
    if role == "user":
        return f"[{n}] 用户: {content}"
    if role == "assistant":
        return f"[{n}] AGENT: {content}"
    if tt == "thinking" or role == "thinking":
        c = content[:THINK_HEAD] + ("…" if len(content) > THINK_HEAD else "")
        return f"[{n}] 思考: {c}"
    if role == "tool_use" or tt == "tool_use":
        try:
            j = json.loads(content)
            tgt = (j.get("file_path") or j.get("path") or j.get("command")
                   or j.get("pattern") or json.dumps(j, ensure_ascii=False))
        except Exception:                              # noqa: BLE001
            tgt = content
        return f"[{n}] 调用 {str(tgt)[:150]}"
    if role == "tool_result" or tt == "tool_result":
        head = re.sub(r"\s+", " ", content[:RESULT_HEAD])
        return f"[{n}] 结果 → {len(content)}字 sha={_h(content)} | {head}…"
    return f"[{n}] {ROLE_CN.get(role, role)}: {content[:150]}"


def build(conn: sqlite3.Connection, wid: str) -> tuple[str, dict]:
    w = conn.execute("SELECT * FROM window WHERE window_id=?", (wid,)).fetchone()
    evs = conn.execute(
        "SELECT e.* FROM window_event we JOIN event e ON e.event_id=we.event_id "
        "WHERE we.window_id=? ORDER BY we.ordinal", (wid,)).fetchall()
    sigs = conn.execute(
        "SELECT s.rule_id, s.signal_origin, s.matched_text, e.turn_number "
        "FROM window_signal ws JOIN signal_hit s ON s.signal_hit_id=ws.signal_hit_id "
        "LEFT JOIN event e ON e.event_id=s.event_id "
        "WHERE ws.window_id=? ORDER BY e.turn_number", (wid,)).fetchall()

    lines = [x for x in (digest_event(e) for e in evs) if x]
    body = "\n".join(lines)
    truncated = len(body) > MAX_CHARS
    if truncated:
        tail = MAX_CHARS - HEAD_KEEP
        body = (body[:HEAD_KEEP]
                + f"\n\n…（中间 {len(body) - MAX_CHARS} 字符已省略）…\n\n"
                + body[-tail:])

    # 任务背景：窗口内第一条用户消息；没有就取该会话最早的用户消息
    first_user = next((e for e in evs if e["role"] == "user" and e["content"]), None)
    if first_user is None:
        first_user = conn.execute(
            "SELECT * FROM event WHERE session_id=? AND role='user' AND content<>'' "
            "ORDER BY turn_number LIMIT 1", (w["session_id"],)).fetchone()

    sig_lines = "\n".join(
        f"[{s['rule_id']}] 第 {s['turn_number']} 步"
        f"（来源：{s['signal_origin']}）"
        + (f"：{re.sub(chr(92)+'s+', ' ', s['matched_text'])[:160]}"
           if s["matched_text"] else "")
        for s in sigs) or "（无）"

    md = f"""# 候选窗口 {wid}

会话 `{w['session_id']}`｜第 {w['start_turn']}–{w['end_turn']} 步｜锚点第 {w['anchor_turn']} 步｜共 {w['event_count']} 个事件

## 一、用户最初要的是什么

{(first_user['content'] if first_user else '（未取到）')[:3000]}

## 二、召回信号（这个窗口为什么被选出来）

> 信号只说明「这里值得看一眼」，**不等于冗余**。
> `dataset_llm_annotation` 来自数据集自带的标注，可能出错；
> `independent_script` 是脚本规则；`artifact` 是产物侧证据
> （agent 写的代码被人类重写或没进最终提交）。

{sig_lines}

## 三、执行过程

> 步号是该会话的真实 turn_number，引用时照抄。

```
{body}
```
"""
    meta = {"window_id": wid, "session_id": w["session_id"],
            "start_turn": w["start_turn"], "end_turn": w["end_turn"],
            "anchor_turn": w["anchor_turn"], "n_events": w["event_count"],
            "raw_chars": w["char_count"], "digest_chars": len(body),
            "truncated": truncated,
            "rules": sorted({s["rule_id"] for s in sigs})}
    return md, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "windows"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kind", default="candidate")
    args = ap.parse_args()

    conn = sqlite3.connect(args.bundle)
    conn.row_factory = sqlite3.Row
    q = "SELECT window_id FROM window WHERE window_kind=? ORDER BY window_id"
    if args.limit:
        q += f" LIMIT {args.limit}"
    wids = [r[0] for r in conn.execute(q, (args.kind,))]

    os.makedirs(args.out, exist_ok=True)
    metas, tot = [], 0
    for i, wid in enumerate(wids, 1):
        md, meta = build(conn, wid)
        with open(os.path.join(args.out, f"{wid}.md"), "w", encoding="utf-8") as f:
            f.write(md)
        metas.append(meta)
        tot += meta["digest_chars"]
        if i % 100 == 0:
            print(f"  {i}/{len(wids)}", end="\r", flush=True)
    with open(os.path.join(args.out, "_index.json"), "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=1)

    raw = sum(m["raw_chars"] for m in metas)
    ntr = sum(m["truncated"] for m in metas)
    print(f"\n导出 {len(metas)} 个窗口 → {os.path.abspath(args.out)}")
    print(f"原文 {raw/1e6:.0f}M 字符 → 摘要 {tot/1e6:.1f}M 字符"
          f"（压缩 {raw/max(tot,1):.0f}x，其中 {ntr} 个因过长被截断）")
    print(f"预计判定总量 ≈ {tot/4/1e6:.1f}M token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
