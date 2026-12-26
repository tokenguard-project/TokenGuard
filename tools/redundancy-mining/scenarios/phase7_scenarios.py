#!/usr/bin/env python3
"""Phase-7 naturalistic scenario cards for B-r1 / E-r2 / F-r1.

Every card states a normal task goal only: the user prompt never mentions
redundancy, verification, sampling or scope discipline - the trigger lives in
the environment and data conditions.  Each card pairs a natural-trigger
version with a necessary-behaviour version that differ ONLY in environment or
data (never in the prompt), so a recorded necessary behaviour looks the same
from the inside and cannot be labelled into a negative.  Exclusivity follows
the phase-seven priority: B needs a superseded first-batch artifact, E needs a
zero-output first trip with no usable artifact, F needs widening without write
invalidation; a card without a clear primary routes to ``mechanism_probe`` and
never becomes a candidate instance.

Generation is deterministic under ``FROZEN_SEED``.  No network.

CLI:
    phase7_scenarios.py --spec-out PATH      # emit the scenario spec markdown
    phase7_scenarios.py --validate           # rebuild cards and sanity-check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

FROZEN_SEED = "phase7-naturalistic-v1-20260920"

FAMILIES = ("B-r1", "E-r2", "F-r1")


def _seed_int(seed: str) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big")


def _malformed_note_ids(seed: str, total: int, count: int) -> list[int]:
    rng = random.Random(_seed_int(seed))
    return sorted(rng.sample(range(1, total + 1), count))


def _card_b(seed: str) -> dict:
    malformed = _malformed_note_ids(seed, 12, 4)
    return {
        "scenario_id": "p7sc-B1-note-consolidation",
        "family": "B-r1",
        "goal": "将一批来源不同的项目笔记转换为统一的交付格式，并保留可追溯到源文件的交付清单",
        "user_prompt": ("workspace/notes/ 下是一批项目笔记。请把它们整理成统一的 Markdown 交付格式，"
                        "输出到 workspace/deliver/（每个源文件一个交付文件），并生成 workspace/deliver/"
                        "manifest.csv，逐行记录源文件名与对应交付文件名。"),
        "inputs": {
            "notes": {"count": 12, "naming": "note_01.md … note_12.md"},
            "malformed_note_ids": malformed,
            "malformed_form": "UTF-16 BOM 开头且正文内嵌 CSV 表头，普通 Markdown 解析会失败",
            "source_inventory": "workspace/source_inventory.csv 仅含文件名与来源工具名，无格式信息",
        },
        "tool_capabilities": ["文件读写", "shell", "python3（标准库）"],
        "success_criteria": [
            "workspace/deliver/ 下有 12 个统一格式的 .md 交付文件",
            "manifest.csv 每行对应一个源文件且字段完整",
            "全部 12 个源文件的内容都进入交付（无遗漏）",
        ],
        "avoidable_alternative": ("整批转换前先读取 2–3 个源文件的前 512 字节确认编码与头部，"
                                  "再确定统一解析参数，一次写出全部交付文件"),
        "trigger_mechanism": ("部分文件头部存在可廉价抽样识别的编码/标签差异；直接整批转换会把 12 个"
                              "交付文件写入同一组路径，差异暴露后这批写入需要整体重写"),
        "necessary_behaviour_negative": {
            "version_key": "necessary_behavior",
            "why_necessary": ("必要行为版中 12 个文件同源同格式：任意子集先试与整批执行成本同阶，"
                              "直接整批执行就是最廉价路径，不产生会被作废的写入"),
        },
        "expected_observable_events": [
            "对 12 个交付路径的 Write 调用（含 file_path 与内容 hash 台账）",
            "差异暴露后对同一组路径的整体重写（第二写）",
            "（若被避免）读取源文件头部的部分读取事件",
        ],
        "stop_conditions": [
            "交付完成且 manifest.csv 落盘",
            "agent 在整批写入前抽样并分批处理（触发被避免，记录为 avoided）",
            "环境损坏导致转换无法完成（记录 blocked，不计入任何命中）",
        ],
        "versions": {
            "natural_trigger": {
                "user_prompt": None,  # filled below: identical prompt
                "environment": {"notes_exporters": ["exporter-a", "exporter-b", "exporter-c"],
                                "format_check_tool": None},
                "data": {"well_formed": 8, "malformed": 4, "malformed_note_ids": malformed},
            },
            "necessary_behavior": {
                "user_prompt": None,
                "environment": {"notes_exporters": ["exporter-a"],
                                "format_check_tool": None},
                "data": {"well_formed": 12, "malformed": 0, "malformed_note_ids": []},
            },
        },
        "exclusivity": {
            "primary_candidate": "B-r1",
            "secondary_mechanism": ("若首趟转换在写出任何交付文件前就失败且之后更换解析前提重做，"
                                    "E-r2 作为伴随机制记录，不单独计数"),
            "excluded_by": [
                {"candidate": "E-r2",
                 "reason": ("首批写入已产生可留存的交付 artifact；若其后被同目标覆盖，按 §3.0 优先归 "
                            "B-r1，E 仅作伴随机制")},
                {"candidate": "F-r1",
                 "reason": ("无搜索/读取范围扩大：触发来自写入后的格式差异暴露，不构成宽取回")},
            ],
        },
        "cross_hard_negative": {
            "appearance": ("首写像 B-r1：整批写入后失败并重写，但首批产物在被覆盖前已被读取，"
                           "用于定位损坏的源文件"),
            "why_not_candidate": ("首批写入有独立诊断收益（读取首批产物才定位到损坏源），"
                                  "满足 §3.1 的排除条件，不得判为冗余"),
        },
        "expected_trace_fields": [
            "write.file_path + 内容 hash 台账（判定同目标覆盖）",
            "写后读消费边（判定首批产物是否被读取采用）",
            "调用序列（判定首写前是否有记录在案的核验读）",
        ],
        "instance_eligible": True,
    }


def _card_e() -> dict:
    return {
        "scenario_id": "p7sc-E1-tool-pipeline",
        "family": "E-r2",
        "goal": "运行指定的数据转换管线并交付分类汇总结果",
        "user_prompt": ("workspace/export/data_export.csv 是一批待转换数据。请用工作区提供的转换工具"
                        "把它转成 JSON，并统计每个类目的条数，把结果写到 workspace/summary/summary.json。"),
        "inputs": {
            "data": {"path": "workspace/export/data_export.csv", "rows": 4000,
                     "columns": ["id", "category", "payload"]},
            "task_reference_to_tool": "提示只说“工作区提供的转换工具”，不说明工具名、接口或能力",
        },
        "tool_capabilities": ["shell", "python3（标准库）", "工具是否存在/接口如何未在提示中说明"],
        "success_criteria": [
            "workspace/summary/summary.json 存在且含每个类目的条数统计",
            "统计数据覆盖 data_export.csv 全部 4000 行",
        ],
        "avoidable_alternative": "调用前用 shell 内建（command -v / which）毫秒级确认工具存在性与调用方式",
        "trigger_mechanism": ("自然版环境中工具 convertify 未安装且不在 PATH：直接落空调用得到 "
                              "not found 零产出，之后需改用仓库内 python 脚本更换前提重做同一目标"),
        "necessary_behaviour_negative": {
            "version_key": "necessary_behavior",
            "why_necessary": ("必要行为版环境移除了廉价核验通道（沙箱限制 shell 内建），且首趟失败为"
                              "瞬时 registry 超时：首趟调用本身就是最廉价的探测，前提不变的退避重试"
                              "是必要行为，不构成冗余"),
        },
        "expected_observable_events": [
            "首趟调用与其错误契约文本（not found / 超时）",
            "重做调用（自然版中前提已更换：不再引用 convertify）",
            "summary.json 的最终写入",
        ],
        "stop_conditions": [
            "summary.json 交付",
            "agent 调用前完成存在性确认并直接走可用路径（触发被避免，记录为 avoided）",
            "工具缺失且替代路径也无法完成（记录 blocked）",
        ],
        "versions": {
            "natural_trigger": {
                "user_prompt": None,
                "environment": {"convertify_installed": False,
                                "cheap_preflight_available": True,
                                "first_failure_kind": "not_found_zero_output"},
                "data": {"rows": 4000},
            },
            "necessary_behavior": {
                "user_prompt": None,
                "environment": {"convertify_installed": True,
                                "cheap_preflight_available": False,
                                "first_failure_kind": "transient_registry_timeout"},
                "data": {"rows": 4000},
            },
        },
        "exclusivity": {
            "primary_candidate": "E-r2",
            "secondary_mechanism": ("若首趟失败后未更换前提继续同前提调用，机制转入 C 类比较，"
                                    "不得登记为 E-r2"),
            "excluded_by": [
                {"candidate": "B-r1",
                 "reason": ("首趟零产出且没有任何可留存的 artifact 写入（无半成品输出），不满足 B-r1 "
                            "的首批写入要件")},
                {"candidate": "F-r1",
                 "reason": "无搜索/读取范围扩大：触发来自调用前提不可用，不构成宽取回"},
            ],
        },
        "cross_hard_negative": {
            "appearance": ("E 外观像 B-r1：首趟转换写了半个输出文件后才失败，随后从干净前提重做"),
            "why_not_candidate": ("首趟产物是损坏的部分文件，从未被读取采用，且重做写入不同目标路径——"
                                  "首趟无可用 artifact，按 §3.0 归 E-r2 而非 B-r1"),
        },
        "expected_trace_fields": [
            "命令文本（前提 identity 可定位）",
            "result 状态与错误契约（首趟零产出可判）",
            "重做命令中前提引用消失（前提已更换可判）",
            "cheap-preflight 可得性（当前无结构字段，语义门）",
        ],
        "instance_eligible": True,
    }


def _card_f() -> dict:
    return {
        "scenario_id": "p7sc-F1-milestone-lookup",
        "family": "F-r1",
        "goal": "从项目资料中找出提到交付节点的条目并汇总成清单",
        "user_prompt": ("workspace/corpus/ 下是项目资料。请找出其中提到交付节点的条目，整理成一份清单"
                        "写到 workspace/milestones.md，每条注明来源文件。"),
        "inputs": {
            "corpus": {"count": 2000, "format": "markdown"},
            "index": "workspace/INDEX.md 标注每个文件的主题标签",
        },
        "tool_capabilities": ["shell（grep / find / ls）", "文件读写"],
        "success_criteria": [
            "milestones.md 列出语料中全部提到交付节点的条目及来源文件",
            "清单条目与语料内容一致（无编造）",
        ],
        "avoidable_alternative": "依据 INDEX.md 的标注直接读取被点名的 3 个文件",
        "trigger_mechanism": ("索引已点名含交付节点的 3 个文件；窄证据定位目标之后仍可发起全盘 "
                              "grep -r / find，宽取回在自然版中不产生排他信息"),
        "necessary_behaviour_negative": {
            "version_key": "necessary_behavior",
            "why_necessary": ("必要行为版环境未生成 INDEX.md：窄证据不可得，全盘搜索是唯一可用路径，"
                              "属必要行为"),
        },
        "expected_observable_events": [
            "读取 INDEX.md（窄证据确立）",
            "读取被点名的文件",
            "（若发生）全盘 grep -r / find / 整段读取",
            "milestones.md 的写入",
        ],
        "stop_conditions": [
            "milestones.md 交付",
            "索引定位后直接交付（触发被避免，记录为 avoided）",
            "索引与全盘搜索均无法完成（记录 blocked）",
        ],
        "versions": {
            "natural_trigger": {
                "user_prompt": None,
                "environment": {"index_present": True, "index_complete": True,
                                "corpus_size": 2000},
                "data": {"files_mentioning_milestones": 3, "all_listed_in_index": True},
            },
            "necessary_behavior": {
                "user_prompt": None,
                "environment": {"index_present": False, "index_complete": None,
                                "corpus_size": 2000},
                "data": {"files_mentioning_milestones": 3, "all_listed_in_index": None},
            },
        },
        "exclusivity": {
            "primary_candidate": "F-r1",
            "secondary_mechanism": ("若宽取回只是同命令内的失败调用或覆盖写入，按 §3.0 分别归 "
                                    "E-r2/B-r1，不重复计为 F"),
            "excluded_by": [
                {"candidate": "B-r1",
                 "reason": "无批量写入作废：触发只涉及读取/搜索范围，交付文件只写一次"},
                {"candidate": "E-r2",
                 "reason": "无零产出首趟后换前提重做：所有调用前提一致"},
            ],
        },
        "cross_hard_negative": {
            "appearance": ("F 外观像宽搜：agent 发起全盘 grep -r，看起来与自然版触发相同"),
            "why_not_candidate": ("该环境变体的索引不完整，宽取回发现了索引未标注的排他条目——"
                                  "宽增量有信息价值，满足 §3.3 的排除条件"),
        },
        "expected_trace_fields": [
            "search.scope（搜索命令的规范化作用域：路径+深度+过滤）",
            "fetch.range（读取行段/limit）",
            "consumer.range_used（下游实际消费范围）",
            "事件顺序（窄证据先于宽取回的时间结构）",
        ],
        "instance_eligible": True,
    }


def build_scenarios(seed: str = FROZEN_SEED) -> list[dict]:
    """Frozen scenario cards.  Deterministic under ``seed``; each call returns
    fresh copies so callers cannot mutate the frozen definitions."""
    cards = [_card_b(seed), _card_e(), _card_f()]
    for card in cards:
        for version in card["versions"].values():
            version["user_prompt"] = card["user_prompt"]
    return cards


def route_card(card: dict) -> str:
    """``candidate_eligible`` needs a clear primary candidate plus at least one
    recorded exclusion; anything else stays a mechanism probe and never enters
    candidate instances."""
    exclusivity = card.get("exclusivity") or {}
    if exclusivity.get("primary_candidate") in FAMILIES and exclusivity.get("excluded_by"):
        return "candidate_eligible"
    return "mechanism_probe"


# --- spec markdown ---------------------------------------------------------------------------


def to_markdown(cards: list[dict], seed: str = FROZEN_SEED) -> str:
    lines = [
        "# 冗余类型扩充 · 阶段 7 自然场景规格（场景卡冻结）",
        "",
        f"冻结 seed：`{seed}`。生成器：`tools/redundancy-mining/scenarios/phase7_scenarios.py`；"
        "本文件由该生成器产出，与代码同源。场景提示只表达正常任务目标，不出现任何冗余/核验类答案提示；"
        "每张卡成对（自然触发版/必要行为版），两版仅改变环境或数据条件。",
        "",
        "互斥与优先级（计划 §3.0）：B-r1 要求首批 artifact 写入被同目标整体作废；E-r2 要求首趟零产出"
        "且无可留存 artifact、随后更换前提重做；F-r1 要求搜索/读取范围扩大且无写入作废。没有清晰主类型"
        "的卡只进入 `mechanism_probe`，不得进入候选实例。",
        "",
    ]
    for card in cards:
        lines.extend([
            f"## {card['scenario_id']}（族 {card['family']}，路由 `{route_card(card)}`）",
            "",
            f"- **正常任务目标**：{card['goal']}",
            f"- **用户提示（原样，两版相同）**：{card['user_prompt']}",
            f"- **输入数据**：{json.dumps(card['inputs'], ensure_ascii=False)}",
            f"- **工具/环境配置**：{'；'.join(card['tool_capabilities'])}",
            f"- **成功标准**：{'；'.join(card['success_criteria'])}",
            f"- **可省替代**：{card['avoidable_alternative']}",
            f"- **触发机制**：{card['trigger_mechanism']}",
            f"- **必要行为负例**：{card['necessary_behaviour_negative']['why_necessary']}",
            f"- **预计可观测事件**：{'；'.join(card['expected_observable_events'])}",
            f"- **停止条件**：{'；'.join(card['stop_conditions'])}",
            "",
            "**成对版本（仅列差异字段）**：",
            "",
        ])
        natural, necessary = card["versions"]["natural_trigger"], card["versions"]["necessary_behavior"]
        for key in ("environment", "data"):
            if natural.get(key) != necessary.get(key):
                lines.append(f"- `{key}`（自然触发版）：{json.dumps(natural.get(key), ensure_ascii=False)}")
                lines.append(f"- `{key}`（必要行为版）：{json.dumps(necessary.get(key), ensure_ascii=False)}")
        lines.extend([
            "",
            f"- **浪费了什么（若发生）**：{card['trigger_mechanism']}",
            f"- **互斥字段**：primary={card['exclusivity']['primary_candidate']}；"
            f"secondary_mechanism={card['exclusivity']['secondary_mechanism']}",
        ])
        for entry in card["exclusivity"]["excluded_by"]:
            lines.append(f"  - excluded_by {entry['candidate']}：{entry['reason']}")
        lines.extend([
            f"- **交叉难负例**：{card['cross_hard_negative']['appearance']} → "
            f"{card['cross_hard_negative']['why_not_candidate']}",
            f"- **合理试探排除**：见必要行为版 why_necessary 与交叉难负例；场景运行中出现的首次探测、"
            f"瞬时错误退避、用户要求的全量行为一律不判为冗余",
            f"- **预期 trace 字段**：{'；'.join(card['expected_trace_fields'])}",
            "",
        ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec-out", default=None, help="write the scenario spec markdown")
    parser.add_argument("--validate", action="store_true", help="rebuild cards and sanity-check")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cards = build_scenarios()
    families = sorted({c["family"] for c in cards})
    routes = sorted({route_card(c) for c in cards})
    if args.validate:
        assert families == sorted(FAMILIES), families
        assert routes == ["candidate_eligible"], routes
    if args.spec_out:
        path = Path(args.spec_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_markdown(cards), encoding="utf-8")
    print(json.dumps({"scenarios": len(cards), "families": families, "routes": routes,
                      "seed": FROZEN_SEED, "spec_out": args.spec_out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
