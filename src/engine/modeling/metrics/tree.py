"""Tree Builder — assemble ExecutionTreeRows into a TreeNode hierarchy."""

from __future__ import annotations

import os
import re

from src.engine.platform.schemas.session import TreeNode
from src.engine.platform.storage.repositories.metrics import ExecutionTreeRows


def _clean_title(text: str | None) -> str | None:
    if not text:
        return text
    # 1. 移除 Sender (untrusted metadata) 及其关联块（支持跨行匹配）
    cleaned = re.sub(
        r'(?i)Sender \(untrusted metadata\):[\s\S]*?```(?:json)?\s*[\s\S]*?```',
        '',
        text,
    )
    # 2. 移除常用时间戳形式，例如 [Tue 2026-05-12 19:11 GMT+8] 或 [2026-05-12 19:11:33] 等
    cleaned = re.sub(
        r'\[[A-Za-z]{3}\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?\s+GMT[+-]\d+\]',
        '',
        cleaned,
    )
    # 3. 移除工作目录
    cleaned = re.sub(r'(?i)\[working folder:\s*.*?\]', '', cleaned)
    # 4. 移除行首/尾可能遗漏的方括号包裹
    cleaned = re.sub(r'\[.*?\]', '', cleaned)
    # 5. 回车、换行等多余空格的微排
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def build_execution_tree(rows: ExecutionTreeRows) -> TreeNode:
    """Build a nested TreeNode from DB Execution Tree rows.

    Hierarchy: session → turn → agent_run → segment → api_call → action / response
    """
    session = rows.session

    session_label = session.source_path or session.id
    if "/" in session_label or "\\" in session_label:
        session_label = os.path.basename(session_label)
    session_label = f"会话日志: {session_label}"

    session_node = TreeNode(
        id=session.id,
        type="session",
        label=session_label,
        total_tokens=session.total_tokens,
        input_tokens=session.total_input_tokens,
        output_tokens=session.total_output_tokens,
        cache_read_tokens=session.total_cache_read_tokens,
        cache_write_tokens=session.total_cache_write_tokens,
        finding_count=0,
    )

    # Build lookup maps for quick child grouping
    runs_by_turn: dict[str, list] = {}
    for run in rows.agent_runs:
        runs_by_turn.setdefault(run.turn_id, []).append(run)

    segments_by_run: dict[str, list] = {}
    for seg in rows.segments:
        segments_by_run.setdefault(seg.run_id, []).append(seg)

    api_calls_by_seg: dict[str | None, list] = {}
    for ac in rows.api_calls:
        api_calls_by_seg.setdefault(ac.segment_id, []).append(ac)

    actions_by_api: dict[str | None, list] = {}
    for act in rows.actions:
        actions_by_api.setdefault(act.api_call_id, []).append(act)

    responses_by_api: dict[str, list] = {}
    for resp in rows.responses:
        responses_by_api.setdefault(resp.api_call_id, []).append(resp)

    # Calculate next API Call's cache_write_tokens for each api_call
    next_cache_write_by_api_id: dict[str, int] = {}
    for idx, ac in enumerate(rows.api_calls):
        if idx + 1 < len(rows.api_calls):
            next_ac = rows.api_calls[idx + 1]
            next_cache_write_by_api_id[ac.id] = next_ac.cache_write_tokens or 0
        else:
            next_cache_write_by_api_id[ac.id] = 0

    for turn in rows.turns:
        turn_node = _build_turn_node(
            turn, rows, runs_by_turn, segments_by_run,
            api_calls_by_seg, actions_by_api, responses_by_api,
            next_cache_write_by_api_id,
        )
        session_node.children.append(turn_node)

    return session_node


def _build_turn_node(
    turn,
    rows: ExecutionTreeRows,
    runs_by_turn: dict,
    segments_by_run: dict,
    api_calls_by_seg: dict,
    actions_by_api: dict,
    responses_by_api: dict,
    next_cache_write_by_api_id: dict[str, int],
) -> TreeNode:
    cleaned_prompt = _clean_title(turn.prompt_summary)
    label = cleaned_prompt or f"Turn #{turn.index}"
    if len(label) > 100:
        label = label[:97] + "..."
    label = f'用户请求: "{label}"'

    node = TreeNode(
        id=turn.id,
        type="turn",
        label=label,
        total_tokens=turn.total_tokens,
        input_tokens=turn.total_input_tokens,
        output_tokens=turn.total_output_tokens,
        cache_read_tokens=turn.total_cache_read_tokens,
        cache_write_tokens=turn.total_cache_write_tokens,
        prompt_summary=cleaned_prompt or turn.prompt_summary,
        finding_count=0,
    )
    for run in runs_by_turn.get(turn.id, []):
        run_node = _build_run_node(
            run, segments_by_run, api_calls_by_seg, actions_by_api, responses_by_api,
            next_cache_write_by_api_id,
        )
        node.children.append(run_node)
    return node


def _build_run_node(
    run,
    segments_by_run: dict,
    api_calls_by_seg: dict,
    actions_by_api: dict,
    responses_by_api: dict,
    next_cache_write_by_api_id: dict[str, int],
) -> TreeNode:
    node = TreeNode(
        id=run.id,
        type="agent_run",
        label=f"自主调配流 (Agent Run: {run.id[:6]})",
        total_tokens=run.total_tokens,
        finding_count=0,
    )
    for seg in segments_by_run.get(run.id, []):
        seg_node = _build_segment_node(
            seg, api_calls_by_seg, actions_by_api, responses_by_api,
            next_cache_write_by_api_id,
        )
        node.children.append(seg_node)
    return node


def _build_segment_node(
    seg,
    api_calls_by_seg: dict,
    actions_by_api: dict,
    responses_by_api: dict,
    next_cache_write_by_api_id: dict[str, int],
) -> TreeNode:
    seg_type_labels = {
        "execution": "执行与工具调用 (Execution)",
        "planning": "解析与规划阶段 (Planning)",
        "setup": "环境与依赖准备 (Setup)",
        "review": "自检与安全审视 (Review)",
        "error_recovery": "重试与容错修复 (Error Recovery)",
        "intermediate_response": "中期进度反馈 (Intermediate Response)",
        "final_response": "总结与最终回复 (Final Response)",
    }
    seg_label = seg_type_labels.get(seg.segment_type, "任务执行分段")

    # 汉化标题，比如 Turn segment 0 -> 任务执行段 0 等
    title = seg.title or ""
    title_match = re.search(r'(?i)Turn segment (\d+)', title)
    if title_match:
        display_title = f"任务步骤 {title_match.group(1)}"
    else:
        display_title = title or "未命名步骤"

    node = TreeNode(
        id=seg.id,
        type="segment",
        label=f"{display_title} - {seg_label}",
        total_tokens=seg.total_tokens,
        input_tokens=seg.total_input_tokens,
        output_tokens=seg.total_output_tokens,
        cache_read_tokens=seg.total_cache_read_tokens,
        cache_write_tokens=seg.total_cache_write_tokens,
        segment_type=seg.segment_type,
        boundary_source=seg.boundary_source,
        resource_usage=seg.resource_usage,
        finding_count=0,
    )
    for ac in api_calls_by_seg.get(seg.id, []):
        next_cache_write = next_cache_write_by_api_id.get(ac.id, 0)
        ac_node = _build_api_call_node(ac, actions_by_api, responses_by_api, next_cache_write)
        node.children.append(ac_node)
    return node


def _build_api_call_node(
    ac,
    actions_by_api: dict,
    responses_by_api: dict,
    next_cache_write: int = 0,
) -> TreeNode:
    label = f"模型推理调用 (API Call) - {ac.model or '未知模型'}"
    node = TreeNode(
        id=ac.id,
        type="api_call",
        label=label,
        total_tokens=ac.total_tokens,
        input_tokens=ac.input_tokens,
        output_tokens=ac.output_tokens,
        cache_read_tokens=ac.cache_read_tokens,
        cache_write_tokens=ac.cache_write_tokens,
        resource_usage=ac.resource_usage,
        finding_count=0,
    )
    for act in actions_by_api.get(ac.id, []):
        action_node = _build_action_node(act, next_cache_write)
        node.children.append(action_node)
    for resp in responses_by_api.get(ac.id, []):
        response_node = _build_response_node(resp, next_cache_write)
        node.children.append(response_node)
    return node


def _build_action_node(act, next_cache_write: int = 0) -> TreeNode:
    action_type_labels = {
        "file_read": "文件读取 (File Read)",
        "file_write": "文件写入 (File Write)",
        "shell_exec": "系统执行 (Shell Exec)",
        "command": "指派命令 (Command)",
        "git_op": "版本控制 (Git)",
        "subagent": "子代理呼叫 (Subagent)",
    }
    type_text = action_type_labels.get(act.action_type) or act.action_type or "工具服务"
    label = f"工具动作: {type_text} - {act.name or ''}"

    total = next_cache_write if next_cache_write > 0 else (act.total_tokens or 0)
    output = next_cache_write if next_cache_write > 0 else (act.output_tokens or 0)

    return TreeNode(
        id=act.id,
        type="action",
        label=label,
        total_tokens=total,
        input_tokens=act.input_tokens or 0,
        output_tokens=output,
        cache_read_tokens=act.cache_read_tokens or 0,
        cache_write_tokens=act.cache_write_tokens or 0,
        resource_usage=act.resource_usage,
        finding_count=0,
    )


def _build_response_node(resp, next_cache_write: int = 0) -> TreeNode:
    if resp.response_type == "thinking":
        label = "模型推理思考 (Thinking / 观众侧隐藏)"
    else:
        label = "文本内容输出 (Visible Text / 用户侧可见)"

    total = next_cache_write if next_cache_write > 0 else (resp.output_tokens or 0)
    output = next_cache_write if next_cache_write > 0 else (resp.output_tokens or 0)

    return TreeNode(
        id=resp.id,
        type="response",
        label=label,
        total_tokens=total,
        # Response has no split inputs/cache/etc.
        input_tokens=0,
        output_tokens=output,
        cache_read_tokens=0,
        cache_write_tokens=0,
        finding_count=0,
    )
