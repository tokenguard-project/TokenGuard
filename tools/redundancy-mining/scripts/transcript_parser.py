"""双格式 transcript parser。

SWE-chat 的 transcripts/ 下混着两种互不兼容的 jsonl：

  Codex 系      顶层 type = session_meta / response_item / event_msg /
                turn_context / compacted
  Claude Code 系 顶层 type = user / assistant / progress /
                file-history-snapshot / queue-operation / system

两者归一化到同一个 Step 结构后才能跨 agent 统计。

用法:
    python transcript_parser.py <session_id|path.jsonl> [--summary]
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict

# kind 取值
USER, ASSISTANT, THINKING, CALL, RESULT, COMPACT, META, OTHER = (
    "user", "assistant", "thinking", "call", "result", "compact", "meta", "other",
)


@dataclass
class Step:
    step_idx: int
    kind: str
    role: str = ""
    tool: str = ""
    target: str = ""          # 文件路径 / 命令 / 模式，用于 span 切分的「操作对象」
    text: str = ""
    ts: str = ""
    tool_call_id: str = ""
    is_sidechain: bool = False
    tokens: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


def detect_format(records: list[dict]) -> str:
    """返回 'codex' | 'claude'。"""
    types = {r.get("type") for r in records[:80]}
    if types & {"response_item", "session_meta", "event_msg", "turn_context"}:
        return "codex"
    if types & {"assistant", "user", "progress", "file-history-snapshot"}:
        return "claude"
    raise ValueError(f"无法识别的 transcript 格式，顶层 type 样本: {sorted(types)[:8]}")


def _target_from_args(raw) -> str:
    """从工具参数里提取「操作对象」——span 切分规则 2 需要它。"""
    if raw is None:
        return ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return raw[:200]
    if isinstance(raw, dict):
        for key in ("file_path", "path", "cmd", "command", "pattern", "notebook_path"):
            val = raw.get(key)
            if val:
                return (" ".join(val) if isinstance(val, list) else str(val))[:200]
        return json.dumps(raw, ensure_ascii=False)[:200]
    return str(raw)[:200]


def _parse_codex(records: list[dict]) -> list[Step]:
    steps: list[Step] = []
    for idx, rec in enumerate(records):
        top, pl, ts = rec.get("type"), rec.get("payload") or {}, rec.get("timestamp", "")
        ptype = pl.get("type")

        if top == "session_meta":
            steps.append(Step(idx, META, text="session_meta", ts=ts))
        elif top == "compacted":
            steps.append(Step(idx, COMPACT, text="compacted", ts=ts))
        elif top == "event_msg" and ptype == "token_count":
            info = (pl.get("info") or {}).get("total_token_usage") or {}
            steps.append(Step(idx, META, text="token_count", ts=ts, tokens=dict(info)))
        elif top == "response_item":
            if ptype == "message":
                role = pl.get("role", "")
                text = " ".join(
                    c.get("text", "") for c in (pl.get("content") or [])
                )
                if role == "user":
                    steps.append(Step(idx, USER, role=role, text=text, ts=ts))
                elif role == "assistant":
                    steps.append(Step(idx, ASSISTANT, role=role, text=text, ts=ts))
                else:  # developer / system
                    steps.append(Step(idx, META, role=role, text=text[:400], ts=ts))
            elif ptype == "reasoning":
                text = " ".join(x.get("text", "") for x in (pl.get("summary") or []))
                steps.append(Step(idx, THINKING, text=text, ts=ts))
            elif ptype in ("function_call", "local_shell_call", "custom_tool_call"):
                raw = pl.get("arguments") or pl.get("action") or pl.get("input")
                steps.append(Step(
                    idx, CALL,
                    tool=pl.get("name") or ptype,
                    target=_target_from_args(raw),
                    text=str(raw)[:400], ts=ts,
                    tool_call_id=pl.get("call_id", "") or pl.get("id", ""),
                ))
            elif ptype and ptype.endswith("_output"):
                steps.append(Step(
                    idx, RESULT, text=str(pl.get("output"))[:400], ts=ts,
                    tool_call_id=pl.get("call_id", ""),
                ))
    return steps


def _parse_claude(records: list[dict]) -> list[Step]:
    steps: list[Step] = []
    for idx, rec in enumerate(records):
        top = rec.get("type")
        ts = rec.get("timestamp", "")
        side = bool(rec.get("isSidechain"))
        msg = rec.get("message") or {}
        content = msg.get("content")

        if top == "user":
            if isinstance(content, str):
                steps.append(Step(idx, USER, role="user", text=content, ts=ts,
                                  is_sidechain=side))
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        steps.append(Step(
                            idx, RESULT, text=str(block.get("content"))[:400], ts=ts,
                            tool_call_id=block.get("tool_use_id", ""),
                            is_sidechain=side))
                    elif block.get("type") == "text":
                        steps.append(Step(idx, USER, role="user",
                                          text=block.get("text", ""), ts=ts,
                                          is_sidechain=side))
        elif top == "assistant":
            usage = msg.get("usage") or {}
            for block in content or []:
                btype = block.get("type")
                if btype == "text":
                    steps.append(Step(idx, ASSISTANT, role="assistant",
                                      text=block.get("text", ""), ts=ts,
                                      is_sidechain=side, tokens=dict(usage)))
                elif btype == "thinking":
                    steps.append(Step(idx, THINKING,
                                      text=block.get("thinking", ""), ts=ts,
                                      is_sidechain=side))
                elif btype == "tool_use":
                    steps.append(Step(
                        idx, CALL, tool=block.get("name", ""),
                        target=_target_from_args(block.get("input")),
                        text=json.dumps(block.get("input"), ensure_ascii=False)[:400],
                        ts=ts, tool_call_id=block.get("id", ""), is_sidechain=side,
                        tokens=dict(usage)))
        elif top in ("summary", "compact-boundary"):
            steps.append(Step(idx, COMPACT, text=top, ts=ts, is_sidechain=side))
        elif top in ("system", "file-history-snapshot", "queue-operation",
                     "custom-title", "agent-name", "pr-link", "progress"):
            steps.append(Step(idx, META, text=top, ts=ts, is_sidechain=side))
    return steps


_DECODER = json.JSONDecoder()


def _decode_line(line: str) -> list[dict]:
    """从一行里取出全部 JSON 对象。

    SWE-chat 的部分 transcript 存在**同一行拼接两个对象**的情况（实测
    `15f99783` 第 636 行、`a318ad73` 第 1580 行，均为 `progress` 记录后面
    紧跟下一条，疑似原始日志的写入竞态）。按「一行一对象」解析会让整条
    会话报 `Extra data` 而被整体丢弃——35 条缓存里因此丢了 2 条（5.7%）。

    改用 raw_decode 逐个吃，正常行走一次循环，代价可忽略。
    """
    out: list[dict] = []
    pos, n = 0, len(line)
    while pos < n:
        while pos < n and line[pos] in " \t\r":
            pos += 1
        if pos >= n:
            break
        obj, pos = _DECODER.raw_decode(line, pos)
        out.append(obj)
    return out


def parse(text: str) -> tuple[str, list[Step]]:
    records: list[dict] = []
    for ln in text.split("\n"):
        if ln.strip():
            records.extend(_decode_line(ln))
    fmt = detect_format(records)
    steps = _parse_codex(records) if fmt == "codex" else _parse_claude(records)
    return fmt, steps


def load(session_or_path: str) -> tuple[str, list[Step]]:
    if os.path.exists(session_or_path):
        with open(session_or_path, encoding="utf-8") as fh:
            return parse(fh.read())
    from hf_client import fetch_transcript  # 延迟导入，避免无 token 时报错

    return parse(fetch_transcript(session_or_path))


def summarize(fmt: str, steps: list[Step]) -> dict:
    counts: dict[str, int] = {}
    for st in steps:
        counts[st.kind] = counts.get(st.kind, 0) + 1
    return {
        "format": fmt,
        "steps": len(steps),
        "by_kind": counts,
        "tool_calls": counts.get(CALL, 0),
        "user_turns": counts.get(USER, 0),
        "compactions": counts.get(COMPACT, 0),
        "sidechain_steps": sum(1 for s in steps if s.is_sidechain),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    fmt_, steps_ = load(sys.argv[1])
    if "--summary" in sys.argv:
        print(json.dumps(summarize(fmt_, steps_), ensure_ascii=False, indent=1))
    else:
        for st in steps_:
            print(json.dumps(st.to_json(), ensure_ascii=False))
