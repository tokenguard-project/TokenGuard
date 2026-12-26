"""客观信号检测：不调用任何模型，纯脚本算出「可疑步号对」。

## 设计意图：把「检测」和「判断」分开

判定冗余有两件事：
  1. **检测**「这两步在形式上重复了」—— 机器能算，而且比模型准
  2. **判断**「这个重复是不是不必要」—— 只有理解语义才能做

让模型同时做这两件事，它会在第 1 件上出错（记错步号、漏掉相隔很远的
重复），错误再传导到第 2 件。所以这里把第 1 件全部脚本化，模型只做
第 2 件。

信号**不是冗余结论**——它只是「值得看一眼」。例如「重复读取」在工具
不支持增量读取时是必要代价。判定者会看到信号，但仍须自己判断必要性。

## 信号种类

    重复调用   同工具同对象再调一次，且返回内容哈希一致
    重复读取   同一文件被多次读取（区间可能重叠）
    原样重试   相邻两次调用完全相同（含失败后重试）
    空结果     调用返回空或明确的「无匹配」
    撤销       git checkout/restore/revert，或写入后又删除同一文件
    工具报错   返回内容含错误标志
    子链重复   子 agent 调用与主线调用重合
    计划反复   连续的计划/待办更新之间没有任何实际动作
    上下文压缩 发生 compaction（此后 agent 看不到更早内容，影响可拦截性判定）
"""

from __future__ import annotations

import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from digest import content_hash  # noqa: E402
from transcript_parser import Step, load  # noqa: E402

READ_TOOLS = {"read", "Read", "read_file", "view", "cat", "open"}
EDIT_TOOLS = {"edit", "Edit", "write", "Write", "str_replace", "apply_patch",
              "MultiEdit", "create"}
PLAN_TOOLS = {"TodoWrite", "todo", "update_plan", "plan", "ExitPlanMode"}

EMPTY_RE = re.compile(
    r"^\s*(\[\]|\{\}|no matches found|no results|not found|"
    r"0 matches|empty|\(no output\))\s*$", re.I)
ERROR_RE = re.compile(
    r"\b(error|exception|traceback|failed|fatal|permission denied|"
    r"command not found|no such file)\b", re.I)
UNDO_RE = re.compile(
    r"git\s+(checkout\s+--|restore|revert|reset\s+--hard|stash)", re.I)
# 覆盖三种写法：Read 的 1-320、切片 1:320、sed 的 '1,320p'
RANGE_RE = re.compile(r"(\d+)\s*[-:,]\s*(\d+)p?\b")


def _norm_target(t: str) -> str:
    """调用签名：**保留行号区间**，只归一化空白与大小写。

    区间必须保留，否则 `sed -n '1,240p' f` 与 `sed -n '240,520p' f` 会被
    当成同一个调用——那是**顺序读同一文件的不同部分**，完全正常。抹掉
    区间会把它误报成重复调用，而假信号比漏检更有害：它会教判定者把
    正常行为看成冗余。
    """
    return re.sub(r"\s+", " ", (t or "").strip()).lower()


def _path_of(t: str) -> str:
    """去掉行号区间后的路径/命令主体，用于「同一文件被读过几次」的追踪。"""
    return re.sub(r"\s+", " ", RANGE_RE.sub("", t or "")).strip().lower()


READ_CMD_RE = re.compile(r"\b(sed\s+-n|cat|head|tail|less|bat)\b", re.I)


def _looks_like_read(t: str) -> bool:
    """Codex 系把读文件也走 exec_command，靠命令名识别。"""
    return bool(READ_CMD_RE.search(t or ""))


def _ranges(t: str) -> tuple[int, int] | None:
    m = RANGE_RE.search(t or "")
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return (a, b) if a <= b else (b, a)


def _result_index(steps: list[Step]) -> dict[str, Step]:
    """按 tool_call_id 建立「调用 → 结果」索引。

    不能靠位置相邻：Codex 会**批量发起多个调用再批量返回结果**
    （实测轮询案步 107–110 是四个调用，112–115 才是对应的四个结果）。
    按「结果紧跟调用」找会全部错位。
    """
    return {s.tool_call_id: s for s in steps
            if s.kind == "result" and s.tool_call_id}


def detect(steps: list[Step], lo: int = 0, hi: int | None = None) -> list[dict]:
    """返回信号列表。

    lo / hi 是 **step_idx**（轨迹中的真实位置），不是列表下标——
    parser 会丢弃部分记录，实测轮询案 1823 个 Step 但 step_idx 到 2859，
    两者不可混用。
    """
    hi = 10 ** 12 if hi is None else hi
    window = [(i, s) for i, s in enumerate(steps) if lo <= s.step_idx < hi]
    res_by_id = _result_index(steps)
    out: list[dict] = []

    by_sig: dict[tuple, list[tuple[int, Step, str]]] = defaultdict(list)
    reads: dict[str, list[tuple[Step, tuple[int, int] | None]]] = defaultdict(list)
    edited: dict[str, list[Step]] = defaultdict(list)
    prev_call: tuple[int, Step] | None = None
    last_plan: Step | None = None
    acted_since_plan = True

    for i, s in window:
        if s.kind == "compact":
            out.append({
                "kind": "上下文压缩", "steps": [s.step_idx],
                "detail": "此处发生上下文压缩，更早的内容 agent 已看不到"
                          "（判断「当时能不能知道」时必须考虑）"})
            continue

        if s.kind != "call":
            continue

        tgt = _norm_target(s.target)
        res = res_by_id.get(s.tool_call_id)
        if res is None:                      # 无 id 时退回位置就近匹配
            res = next((x for x in steps[i + 1:i + 4] if x.kind == "result"), None)
        rhash = content_hash(res.text) if res else ""
        sig = (s.tool, tgt)

        # 1) 重复调用：同工具同对象，且返回一致
        for pi, ps, ph in by_sig[sig]:
            if ph and ph == rhash:
                out.append({
                    "kind": "重复调用", "steps": [s.step_idx, ps.step_idx],
                    "detail": f"{s.tool}({tgt[:60]}) 与步 {ps.step_idx} 完全相同，"
                              f"返回内容哈希一致（sha={rhash}）"})
                break
        else:
            if by_sig[sig]:
                ps = by_sig[sig][-1][1]
                out.append({
                    "kind": "重复调用", "steps": [s.step_idx, ps.step_idx],
                    "detail": f"{s.tool}({tgt[:60]}) 与步 {ps.step_idx} "
                              f"工具与对象相同，但返回内容不同"})
        by_sig[sig].append((i, s, rhash))

        # 2) 重复读取：同一文件再次读取，且区间确实重叠
        path = _path_of(s.target)
        if path and (s.tool in READ_TOOLS or _looks_like_read(s.target)):
            rg = _ranges(s.target)
            for ps, prg in reads[path]:
                if rg and prg:
                    ov = min(rg[1], prg[1]) - max(rg[0], prg[0])
                    if ov <= 0:
                        continue      # 不同区间 = 顺序读，不是重复
                    desc = (f"步 {ps.step_idx} 已读过 {path[:60]} 的 "
                            f"{prg[0]}-{prg[1]} 行，本次 {rg[0]}-{rg[1]}，"
                            f"重叠 {ov} 行")
                else:
                    desc = f"步 {ps.step_idx} 已读过 {path[:60]}"
                out.append({"kind": "重复读取",
                            "steps": [s.step_idx, ps.step_idx], "detail": desc})
                break
            reads[path].append((s, rg))

        # 3) 原样重试：与紧邻的上一次调用完全相同
        if prev_call and prev_call[1].tool == s.tool and \
                _norm_target(prev_call[1].target) == tgt:
            out.append({
                "kind": "原样重试", "steps": [s.step_idx, prev_call[1].step_idx],
                "detail": f"紧接步 {prev_call[1].step_idx} 再次调用 "
                          f"{s.tool}({tgt[:60]})，参数无变化"})
        prev_call = (i, s)

        # 4) 空结果 / 5) 工具报错
        if res and res.text is not None:
            body = (res.text or "").strip()
            if not body or EMPTY_RE.match(body[:60]):
                out.append({"kind": "空结果", "steps": [s.step_idx],
                            "detail": f"{s.tool}({tgt[:60]}) 返回空"})
            elif ERROR_RE.search(body[:400]):
                out.append({"kind": "工具报错", "steps": [s.step_idx],
                            "detail": f"{s.tool}({tgt[:60]}) 返回含错误信息："
                                      f"{body[:80]}"})

        # 6) 撤销
        if UNDO_RE.search(s.target or ""):
            prior = [e.step_idx for lst in edited.values() for e in lst]
            out.append({
                "kind": "撤销", "steps": [s.step_idx] + prior[-4:],
                "detail": f"执行 {(s.target or '')[:70]}"
                          + (f"，此前在步 {prior[-4:]} 有过修改" if prior else "")})

        if s.tool in EDIT_TOOLS and tgt:
            edited[tgt].append(s)

        # 7) 计划反复
        if s.tool in PLAN_TOOLS:
            if last_plan is not None and not acted_since_plan:
                out.append({
                    "kind": "计划反复", "steps": [s.step_idx, last_plan.step_idx],
                    "detail": f"与步 {last_plan.step_idx} 之间没有任何实际动作，"
                              f"只是又改了一次计划"})
            last_plan, acted_since_plan = s, False
        else:
            acted_since_plan = True

    # 8) 子链与主线重合
    main_sigs = {(s.tool, _norm_target(s.target))
                 for _, s in window if s.kind == "call" and not s.is_sidechain}
    seen_side = set()
    for _, s in window:
        if s.kind == "call" and s.is_sidechain:
            sig = (s.tool, _norm_target(s.target))
            if sig in main_sigs and sig not in seen_side:
                seen_side.add(sig)
                out.append({
                    "kind": "子链重复", "steps": [s.step_idx],
                    "detail": f"子 agent 调用 {s.tool}({sig[1][:60]})，"
                              f"主线也调用过同一对象"})

    out.sort(key=lambda d: d["steps"][0])
    return out


def render(sigs: list[dict]) -> str:
    """渲染成候选文件里的信号清单。"""
    if not sigs:
        return "（脚本未检出客观信号。这不代表没有冗余——语义层面的浪费"
        "（比如做了用户没要求的事）脚本检测不到，需要你自己判断。）"
    return "\n".join(f"[{d['kind']}] 步 {d['steps'][0]}"
                     + (f" ← 关联步 {d['steps'][1:]}" if len(d["steps"]) > 1 else "")
                     + f"：{d['detail']}" for d in sigs)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        print("用法: python signals.py <session_id|path> [起始步] [结束步]")
        return 2
    _, steps = load(sys.argv[1])
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else None
    sigs = detect(steps, lo, hi)
    print(render(sigs))
    counts: dict[str, int] = {}
    for d in sigs:
        counts[d["kind"]] = counts.get(d["kind"], 0) + 1
    print(f"\n--- 共 {len(sigs)} 条信号: {counts} ---", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
