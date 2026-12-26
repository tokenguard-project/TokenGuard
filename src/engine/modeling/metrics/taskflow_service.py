"""Task Flow Service — partition flat segments/events into a high-level,
business-oriented task flowchart DTO."""

from __future__ import annotations

import re
from datetime import datetime

from sqlalchemy.orm import Session as DBSession

from src.engine.modeling.metrics.costing import estimate_cost_amount
from src.engine.modeling.metrics.service import _clean_title
from src.engine.platform.foundation.error_handlers import NotFoundError
from src.engine.platform.schemas.session import TaskBreakdown, TaskFlow, UserTaskNode
from src.engine.platform.storage.repositories.metrics import get_execution_tree_rows


def generate_task_flow(db: DBSession, session_id: str) -> TaskFlow:
    """Analyze execution tree rows and dynamically partition them into concrete task nodes.

    Task Flowchart should reflect user-visible task content, not a fixed four-stage lifecycle.
    The flow is synthesized from the session prompt, turn summaries, segment titles, actions,
    and API call evidence, then grouped into sequential macro tasks.
    """
    rows = get_execution_tree_rows(db, session_id)
    if rows is None:
        raise NotFoundError(
            code="SESSION_NOT_FOUND",
            message=f"Session {session_id!r} not found",
        )

    segments = rows.segments
    api_calls = rows.api_calls
    actions = rows.actions
    turns = rows.turns

    segment_api_calls: dict[str, list] = {s.id: [] for s in segments}
    segment_actions: dict[str, list] = {s.id: [] for s in segments}
    for ac in api_calls:
        if ac.segment_id in segment_api_calls:
            segment_api_calls[ac.segment_id].append(ac)
    for act in actions:
        if act.segment_id in segment_actions:
            segment_actions[act.segment_id].append(act)

    def _normalize_text(value: str | None) -> str:
        return re.sub(r"\s+", " ", (value or "").strip().lower())

    def _command_text(act) -> str:
        text = " ".join(
            part
            for part in [
                getattr(act, "name", None),
                getattr(act, "target", None),
                getattr(act, "result_summary", None),
                getattr(act, "error_message", None),
            ]
            if part
        )
        return _normalize_text(text)

    def _score_keywords(text: str, keywords: list[str]) -> int:
        score = 0
        for kw in keywords:
            if kw and kw in text:
                score += 1
        return score

    def _task_summary_from_text(text: str) -> tuple[str, str]:
        clean = re.sub(r"\s+", " ", text).strip(" -—:：")
        if not clean:
            return ("未命名任务", "session 执行片段语义不足，需依赖后续执行证据补全")
        if len(clean) > 56:
            clean = clean[:56].rstrip()
        return (clean, text[:120].strip() or clean)

    task_specs = [
        {
            "key": "setup",
            "label": "环境与依赖准备",
            "description": "工作目录、依赖、工具链与前置检查",
            "keywords": [
                "setup", "install", "init", "environment", "git", "config",
                "准备", "依赖", "分析", "skills find", "skills add",
            ],
        },
        {
            "key": "scaffold",
            "label": "结构搭建与契约初始化",
            "description": "目录结构、Schema、DTO 与页面骨架同步",
            "keywords": [
                "scaffold", "model", "schema", "base", "table", "database", "dto",
                "创建", "数据表", "骨架", "初始化", "mkdir", "new-item", "npm init", "package.json"
            ],
        },
        {
            "key": "core",
            "label": "核心功能开发与修复",
            "description": "业务逻辑、页面联动与关键修复落地",
            "keywords": [
                "core", "service", "logic", "route", "controller", "binding", "mapping",
                "optimize", "算法", "接口", "路由", "实现", "修复",
                "write", "edit", "modify", "update"
            ],
        },
        {
            "key": "test",
            "label": "验证、防御与回归修复",
            "description": "单元测试、回归验证与问题防御",
            "keywords": [
                "test", "verify", "assertions", "pytest", "jest", "validate",
                "测试", "断言", "走通", "验证",
                "npx jest", "node docx-test", "python pdf-test", "python xlsx-test", "pytest"
            ],
        },
        {
            "key": "summary",
            "label": "交付、归档与总结",
            "description": "提交、整理、归档与任务总结",
            "keywords": [
                "summary", "report", "final", "clean", "save", "completed",
                "总结", "报告", "整理", "归档",
                "git add", "git commit", "git push", "remove-item", "move-item"
            ],
        },
    ]

    def _pick_bucket(texts: list[str], fallback_index: int = 0) -> str:
        scores = {spec["key"]: 0 for spec in task_specs}
        for text in texts:
            normalized = _normalize_text(text)
            for spec in task_specs:
                scores[spec["key"]] += _score_keywords(normalized, spec["keywords"])
        best_key = max(
            scores,
            key=lambda key: (scores[key], -[spec["key"] for spec in task_specs].index(key)),
        )
        if scores[best_key] > 0:
            return best_key
        return task_specs[min(fallback_index, len(task_specs) - 1)]["key"]

    def _task_key_actions(act_texts: list[str]) -> list[str]:
        picked: list[str] = []
        seen: set[str] = set()
        for text in act_texts:
            if not text:
                continue
            text = re.sub(r"\s+", " ", text).strip()
            if text and text not in seen:
                seen.add(text)
                picked.append(text)
            if len(picked) >= 4:
                break
        return picked

    turn_groups: dict[str, dict] = {}
    for turn in turns:
        turn_groups[turn.id] = {
            "turn": turn,
            "segments": [],
            "api_calls": [],
            "actions": [],
            "texts": [],
        }

    for seg in segments:
        if seg.turn_id in turn_groups:
            turn_groups[seg.turn_id]["segments"].append(seg)
            turn_groups[seg.turn_id]["texts"].extend([seg.title, seg.summary or ""])
    for ac in api_calls:
        if ac.turn_id in turn_groups:
            turn_groups[ac.turn_id]["api_calls"].append(ac)
            turn_groups[ac.turn_id]["texts"].extend(
                [ac.model or "", ac.text_summary or "", ac.thinking_summary or ""]
            )
    for act in actions:
        if act.turn_id in turn_groups:
            turn_groups[act.turn_id]["actions"].append(act)
            turn_groups[act.turn_id]["texts"].extend(
                [act.name, act.target or "", act.result_summary or "", act.error_message or ""]
            )

    def _infer_task_from_turn(
        turn, texts: list[str], segs, seg_actions, seg_api_calls
    ) -> tuple[str, str, str]:
        normalized_texts = [_normalize_text(text) for text in texts if text]
        combined = " ".join(normalized_texts)
        if not combined:
            return (
                f"任务 {turn.index + 1}",
                "缺少可直接提取的任务语义，暂以 turn 顺序作为占位",
                "core",
            )

        if any(term in combined for term in ["汉化", "中文化", "localize", "translate", "本地化"]):
            return (
                _task_summary_from_text("中文化与界面语义优化")[0],
                _task_summary_from_text("中文化与界面语义优化")[1],
                "core",
            )
        if any(
            term in combined
            for term in ["nan", "nan 值", "session preview nan", "token nan", "undefined", "异常值"]
        ):
            return (
                _task_summary_from_text("修复 NaN 与会话指标异常显示")[0],
                _task_summary_from_text("修复 NaN 与会话指标异常显示")[1],
                "core",
            )
        if any(term in combined for term in ["findings", "evidence", "confidence", "risk_level"]):
            return (
                _task_summary_from_text("增强 Findings 证据与风险展示")[0],
                _task_summary_from_text("增强 Findings 证据与风险展示")[1],
                "test",
            )
        if any(
            term in combined
            for term in ["flowchart", "task flow", "taskflow", "流程图", "双向联动", "高亮联动"]
        ):
            return (
                _task_summary_from_text("Task Flowchart 与执行树联动修复")[0],
                _task_summary_from_text("Task Flowchart 与执行树联动修复")[1],
                "core",
            )
        if any(
            term in combined
            for term in ["task 11", "task11", "gemini", "ui design", "design optimization"]
        ):
            return (
                _task_summary_from_text("Gemini 辅助 Web UI 设计优化")[0],
                _task_summary_from_text("Gemini 辅助 Web UI 设计优化")[1],
                "core",
            )

        evidence_texts = [
            _command_text(act)
            for act in seg_actions
            if _command_text(act)
        ]
        evidence_texts.extend([
            _normalize_text(seg.title) for seg in segs if seg.title
        ])
        evidence_texts.extend([
            _normalize_text(ac.text_summary) for ac in seg_api_calls if ac.text_summary
        ])
        evidence_texts = [text for text in evidence_texts if text]
        if evidence_texts:
            evidence_pick = max(evidence_texts, key=lambda t: len(t))
            return _task_summary_from_text(evidence_pick) + (
                _pick_bucket(
                    normalized_texts + evidence_texts,
                    fallback_index=max(turn.index, 0),
                ),
            )
        return _task_summary_from_text(combined) + (
            _pick_bucket(normalized_texts, fallback_index=max(turn.index, 0)),
        )

    task_nodes: list[UserTaskNode] = []
    ordered_turns = sorted(
        turn_groups.values(),
        key=lambda item: (item["turn"].index, item["turn"].started_at or datetime.min),
    )

    def _should_merge(current_group: dict | None, prompt: str) -> bool:
        if not current_group:
            return False
        # 如果当前 Turn 没有任何 Prompt 语义，说明是自动后续流或重试轮次，应当进行合并
        if not prompt:
            return True

        lower_p = prompt.lower()

        # 极为琐碎的交互响应、继续指令或无实质内容文本
        trivial_words = {
            "y", "yes", "ok", "okay", "correct", "proceed", "go on", "continue", "next",
            "接着", "继续", "好的", "行", "对", "确定", "继续吧", "go", "继续运行"
        }
        if lower_p in trivial_words or (len(prompt) <= 3 and re.match(r"^[a-zA-Z]+$", prompt)):
            return True

        # 纯技术性调试错误、再次自动化运行或报错重试
        continuation_patterns = [
            "报错", "error", "fail", "failed", "bug", "retry", "重试",
            "重新运行", "再次运行", "重新测试", "再次测试", "重新集成", "故障"
        ]
        if len(prompt) < 16 and any(pat in lower_p for pat in continuation_patterns):
            return True

        # 只要用户给出了实质性的不同 Prompt（即使很短，如“修复 NaN”或“汉化 UI 层级”），
        # 全部作为独立的新任务呈现
        return False

    groups: list[dict] = []
    current_group: dict | None = None

    for item in ordered_turns:
        turn = item["turn"]
        raw_prompt = turn.prompt_summary or ""
        cleaned = _clean_title(raw_prompt) or ""
        cleaned = re.sub(r"^[ -—:：*#]+", "", cleaned).strip()

        if _should_merge(current_group, cleaned):
            current_group["items"].append(item)
            if cleaned and cleaned not in current_group["prompts"]:
                current_group["prompts"].append(cleaned)
        else:
            current_group = {
                "items": [item],
                "prompts": [cleaned] if cleaned else [],
            }
            groups.append(current_group)

    for idx, gp in enumerate(groups, start=1):
        g_segments = []
        g_actions = []
        g_api_calls = []
        g_texts = []
        g_turns = []

        for item in gp["items"]:
            g_turns.append(item["turn"])
            g_segments.extend(item["segments"])
            g_actions.extend(item["actions"])
            g_api_calls.extend(item["api_calls"])
            g_texts.extend(item["texts"])

        t_input = sum(s.total_input_tokens for s in g_segments)
        t_output = sum(s.total_output_tokens for s in g_segments)
        t_cache_read = sum(s.total_cache_read_tokens for s in g_segments)
        t_cache_write = sum(s.total_cache_write_tokens for s in g_segments)
        t_total = sum(s.total_tokens for s in g_segments)
        t_total = max(t_total, t_input + t_output + t_cache_read + t_cache_write)

        started_at = min(
            [dt for t in g_turns for dt in [t.started_at] if dt] +
            [dt for s in g_segments for dt in [s.started_at] if dt] +
            [dt for a in g_actions for dt in [a.started_at] if dt] +
            [dt for ac in g_api_calls for dt in [ac.started_at] if dt],
            default=None,
        )
        ended_at = max(
            [dt for t in g_turns for dt in [t.ended_at] if dt] +
            [dt for s in g_segments for dt in [s.ended_at] if dt] +
            [dt for a in g_actions for dt in [a.ended_at] if dt],
            default=None,
        )

        main_prompt = ""
        for p in gp["prompts"]:
            if p and len(p) >= 5:
                main_prompt = p
                break
        if not main_prompt and gp["prompts"]:
            main_prompt = gp["prompts"][0]

        bucket_key = _pick_bucket(gp["prompts"] + g_texts, fallback_index=idx - 1)
        spec = next(spec for spec in task_specs if spec["key"] == bucket_key)

        if main_prompt:
            task_name = main_prompt
            if len(task_name) > 36:
                task_name = task_name[:36].rstrip() + "..."
            task_desc = main_prompt
        else:
            task_name, task_desc, bucket_key = _infer_task_from_turn(
                g_turns[0], g_texts, g_segments, g_actions, g_api_calls
            )
            spec = next(spec for spec in task_specs if spec["key"] == bucket_key)
            if not task_name or task_name == "未命名任务":
                task_name = spec["label"]

        acted_summaries: list[str] = []
        for act in g_actions:
            text = _command_text(act)
            if not text:
                continue
            if getattr(act, "name", None) == "exec":
                cmd = getattr(act, "target", None) or text
                if ";" in cmd:
                    cmd = cmd.split(";")[-1].strip()
                acted_summaries.append(cmd)
            elif (
                getattr(act, "name", None) in {"write", "read", "edit"}
                and getattr(act, "target", None)
            ):
                filename = str(act.target).replace("\\", "/").split("/")[-1]
                acted_summaries.append(f"{act.name.upper()} {filename}")
            else:
                acted_summaries.append(act.result_summary or act.name or text)

        if not acted_summaries:
            acted_summaries = [
                s.title for s in g_segments[:2] if s.title
            ] or [t.prompt_summary or f"Turn {t.index + 1}" for t in g_turns]

        key_actions = _task_key_actions(acted_summaries)
        node_ids: list[str] = []
        for s in g_segments:
            node_ids.append(s.id)
            for ac in segment_api_calls.get(s.id, []):
                node_ids.append(ac.id)
            for act in segment_actions.get(s.id, []):
                node_ids.append(act.id)

        cost = estimate_cost_amount(
            input_tokens=t_input,
            output_tokens=t_output,
            cache_read_tokens=t_cache_read,
            cache_write_tokens=t_cache_write,
        )

        status: str = "completed" if t_total > 0 else "in_progress"
        if any((act.status or "").lower() == "failed" for act in g_actions):
            status = "failed"
        elif any((t.status or "").lower() == "running" for t in g_turns):
            status = "in_progress"

        task_nodes.append(
            UserTaskNode(
                id=f"task-node-{idx}",
                name=task_name,
                status=status,
                description=task_desc or spec["description"],
                token_breakdown=TaskBreakdown(
                    total=t_total,
                    input=t_input,
                    output=t_output,
                    cache_read=t_cache_read,
                    cache_write=t_cache_write,
                ),
                estimated_cost_cny=cost,
                key_actions=key_actions,
                execution_node_ids=node_ids,
                started_at=started_at,
                ended_at=ended_at,
            )
        )

    if not task_nodes and rows.session:
        task_nodes.append(
            UserTaskNode(
                id="task-node-1",
                name=rows.session.display_title or rows.session.id,
                status="in_progress",
                description="当前 session 只有会话级别信息，尚未形成可拆分任务节点",
                token_breakdown=TaskBreakdown(
                    total=rows.session.total_tokens or 0,
                    input=rows.session.total_input_tokens or 0,
                    output=rows.session.total_output_tokens or 0,
                    cache_read=rows.session.total_cache_read_tokens or 0,
                    cache_write=rows.session.total_cache_write_tokens or 0,
                ),
                estimated_cost_cny=rows.session.estimated_cost or 0.0,
                key_actions=[
                    rows.session.source_label or rows.session.source_path or rows.session.id
                ],
                execution_node_ids=[rows.session.id],
                started_at=rows.session.started_at,
                ended_at=rows.session.ended_at,
            )
        )

    return TaskFlow(session_id=session_id, tasks=task_nodes)
