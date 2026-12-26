#!/usr/bin/env python
"""复算 SWE-chat-redundancy 数据集的事实清单。

对应文档：docs/research/empirical-study/method/facts/挖掘实测事实.md
该文档中标注「实测」的每一个数字都由本脚本产出，任何人可重跑核对。

用法：
    export HF_TOKEN=<有该数据集读权限的 token>
    python tools/redundancy-mining/analysis/hf_redundancy_facts.py [--cache DIR]

凭据只从环境变量读取，仓库内不留 token。
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "ruiqimao-hub/SWE-chat-redundancy"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

# 只取复算事实清单所需的文件。trace_events 分片按需下载（默认只取第 0 片做字段分布）。
FILES = {
    "raw_counts": "metadata/raw_counts.json",
    "manifest": "metadata/manifest.json",
    "confirmed": "data/confirmed.jsonl",
    "sessions": "data/sessions.jsonl",
    "trace_events_0": "data/trace_events-00000.jsonl",
}

TRACE_EVENT_SAMPLE = 60_000  # 只读第 0 片的前若干行做取值分布，避免全量读入内存


def fetch(remote: str, cache_dir: Path, token: str) -> Path:
    local = cache_dir / remote.replace("/", "__")
    if local.exists() and local.stat().st_size > 0:
        return local
    cache_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{BASE}/{remote}", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req) as resp, open(local, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"拉取 {remote} 失败：HTTP {exc.code}。检查 HF_TOKEN 是否有该数据集读权限。")
    return local


def read_jsonl(path: Path, limit: int | None = None):
    with open(path, encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if limit is not None and idx >= limit:
                return
            if line.strip():
                yield json.loads(line)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2×2 列联表的 Fisher 精确检验（双侧，按概率法累加）。只用标准库。"""
    from math import comb

    row1, row2 = a + b, c + d
    col1, total = a + c, a + b + c + d

    def prob(x: int) -> float:
        return comb(row1, x) * comb(row2, col1 - x) / comb(total, col1)

    observed = prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    # 浮点比较留出相对容差，避免把与观测等概率的表漏掉
    return sum(p for x in range(lo, hi + 1) if (p := prob(x)) <= observed * (1 + 1e-9))


def counter_line(counter: collections.Counter, top: int | None = None) -> str:
    items = counter.most_common(top)
    return "、".join(f"{k}={v}" for k, v in items)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        default=os.environ.get("HF_FACTS_CACHE", "/tmp/swe-chat-redundancy-cache"),
        help="下载缓存目录（默认 /tmp/swe-chat-redundancy-cache）",
    )
    parser.add_argument(
        "--skip-trace-events",
        action="store_true",
        help="跳过 trace_events 分片（该文件较大，只影响事件层字段分布）",
    )
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise SystemExit("未设置 HF_TOKEN，无法访问该数据集。")

    cache = Path(args.cache)
    paths = {
        key: fetch(remote, cache, token)
        for key, remote in FILES.items()
        if not (args.skip_trace_events and key == "trace_events_0")
    }

    raw = json.loads(paths["raw_counts"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    confirmed = list(read_jsonl(paths["confirmed"]))
    sessions = list(read_jsonl(paths["sessions"]))

    out = print
    out("=" * 72)
    out("SWE-chat-redundancy 事实复算")
    out(f"数据集 schema 版本：{manifest['schema_version']}")
    out(f"判定协议指纹 prompt_hash：{manifest['source']['judgment_protocol_hash']}")
    out(f"候选生成轮 run_id：{manifest['source']['candidate_run']['run_id']}")
    out("=" * 72)

    out("\n[1] 语料与判定域规模（来源：metadata/raw_counts.json）")
    win = raw["windows"]
    out(f"  agent 调用跨度总数：{win['all']}")
    out(f"  进入判定域：{win['in_domain']}")
    out(f"  候选臂：{win['candidate']['window_count']}，其中确认含冗余 {win['candidate']['confirmed_window_count']}")
    out(f"  对照臂：{win['control']['window_count']}，其中确认含冗余 {win['control']['confirmed_window_count']}")
    tr = raw["traces"]
    out(f"  轨迹：判定域 {tr['in_domain']}，出现在标注中 {tr['annotations']}，含确认实例 {tr['confirmed']}")
    out(f"  记录事件总数：{raw['trace_event_count']}")
    ann = raw["annotations"]
    out(f"  确认实例 {ann['confirmed']} 条；边缘（仅单遍命中）实例 {ann['borderline']} 条")
    seg = raw["confirmed_segments_by_window_kind"]
    out(f"  确认实例按臂归属：候选 {seg['candidate']}、对照 {seg['control']}")

    cand_rate = win["candidate"]["confirmed_window_count"] / win["candidate"]["window_count"]
    ctrl_rate = win["control"]["confirmed_window_count"] / win["control"]["window_count"]
    out(f"  候选臂确认率 {cand_rate:.4%}；对照臂确认率 {ctrl_rate:.4%}；比值 {cand_rate / ctrl_rate:.2f}")

    p_value = fisher_exact_two_sided(
        win["candidate"]["confirmed_window_count"],
        win["candidate"]["window_count"] - win["candidate"]["confirmed_window_count"],
        win["control"]["confirmed_window_count"],
        win["control"]["window_count"] - win["control"]["confirmed_window_count"],
    )
    out(f"  两臂差异的 Fisher 精确检验（双侧）p = {p_value:.3g}")

    conf_windows = {r["window_id"] for r in confirmed}
    conf_sessions = {r["window"]["session_id"] for r in confirmed}
    out(f"  {len(confirmed)} 条确认实例分布在 {len(conf_windows)} 个 agent 调用跨度、{len(conf_sessions)} 条会话上")
    per_window = collections.Counter(r["window_id"] for r in confirmed)
    dist = collections.Counter(per_window.values())
    out(f"  单个跨度内的实例条数分布：{counter_line(dist)}")
    out(f"  含确认实例的会话占判定域会话：{len(conf_sessions)}/{tr['in_domain']} = {len(conf_sessions) / tr['in_domain']:.2%}")

    out("\n[2] 分层构成（来源：metadata/raw_counts.json 的 strata）")
    for name, label in (("by_harness", "按 harness"), ("by_model_family", "按模型族"), ("by_month", "按月份")):
        out(f"  {label}：")
        for row in raw["strata"][name]:
            out(f"    {row['stratum']}: 跨度 {row['window_count']}，确认 {row['confirmed_window_count']}")

    out("\n[3] 判定码分布（来源：data/confirmed.jsonl，逐条统计）")
    codes = collections.Counter(r["reason"]["code"] for r in confirmed)
    defs = {}
    for r in confirmed:
        defs.setdefault(r["reason"]["code"], r["reason"]["definition"])
    total = len(confirmed)
    for code, n in codes.most_common():
        out(f"  {code}: {n}（{n / total:.1%}）— {defs[code]}")

    out("\n[4] 坐标维度的取值分布（来源：data/confirmed.jsonl）")
    coord = collections.defaultdict(collections.Counter)
    for r in confirmed:
        for key, val in (r.get("coordinates") or {}).items():
            if isinstance(val, (str, int, bool)) or val is None:
                coord[key][val] += 1
    for key in sorted(coord):
        c = coord[key]
        top_val, top_n = c.most_common(1)[0]
        out(f"  {key}: 取值数 {len(c)}，最大取值 {top_val!r} 占 {top_n}/{total}（{top_n / total:.1%}）| {counter_line(c, 5)}")

    out("\n[5] 判定过程与两遍配对（来源：data/confirmed.jsonl）")
    disputed = sum(1 for r in confirmed if (r.get("pairing") or {}).get("r_disputed"))
    out(f"  两遍判定码不一致（r_disputed）：{disputed}/{total}（{disputed / total:.1%}）")
    call_models = collections.Counter()
    temps, protos, prompts = collections.Counter(), collections.Counter(), collections.Counter()
    parse_ok = rejected = retried = 0
    calls = 0
    for r in confirmed:
        for j in r.get("judgments") or []:
            call = j.get("call") or {}
            calls += 1
            call_models[call.get("model")] += 1
            temps[call.get("temperature")] += 1
            protos[call.get("protocol_version")] += 1
            prompts[call.get("prompt_hash")] += 1
            parse_ok += 1 if call.get("parse_ok") else 0
            rejected += 1 if call.get("rejected") else 0
            retried += 1 if (call.get("n_retries") or 0) > 0 else 0
    out(f"  判定调用总数：{calls}")
    out(f"  判定模型：{counter_line(call_models)}")
    out(f"  采样温度：{counter_line(temps)}；协议版本：{counter_line(protos)}；提示指纹取值数：{len(prompts)}")
    out(f"  输出可解析 parse_ok：{parse_ok}/{calls}；被拒 rejected：{rejected}/{calls}；发生过重试：{retried}/{calls}")

    matches = collections.Counter()
    gate_used = 0
    r_before = 0
    for r in confirmed:
        for j in r.get("judgments") or []:
            s = j.get("segment") or {}
            matches[s.get("matches_raw_trace")] += 1
            if s.get("gate_flags"):
                gate_used += 1
            if s.get("R_before_gate") is not None:
                r_before += 1
    out(f"  引文可在原始记录中逐字命中（matches_raw_trace）：{counter_line(matches)}")
    out(f"  被协议规则改写过判定的分段：gate_flags 非空 {gate_used}；R_before_gate 非空 {r_before}")

    missing = sum(1 for r in confirmed if (r.get("evidence") or {}).get("missing_evidence"))
    out(f"  自报证据缺失（missing_evidence 非空）的实例：{missing}/{total}")

    out("\n[6] 跨度边界与判定对象规模（来源：data/confirmed.jsonl 的 window）")
    bstat = collections.Counter(r["window"]["boundary_status"] for r in confirmed)
    kind = collections.Counter(r["window"]["window_kind"] for r in confirmed)
    multi = collections.Counter(r["window"].get("multi_model") for r in confirmed)
    out(f"  边界来源：{counter_line(bstat)}")
    out(f"  实例所属臂：{counter_line(kind)}")
    out(f"  跨度内出现多个模型：{counter_line(multi)}")

    out("\n[7] 召回规则在确认实例中的命中（来源：data/confirmed.jsonl 的 keywords）")
    rules = collections.Counter()
    rule_fields = collections.Counter()
    match_kinds = collections.Counter()
    for r in confirmed:
        for kw in r.get("keywords") or []:
            rules[kw.get("rule_id")] += 1
            rd = kw.get("rule_definition") or {}
            match_kinds[rd.get("match_kind")] += 1
            for f in rd.get("fields") or []:
                rule_fields[f] += 1
    for rule, n in rules.most_common():
        out(f"  {rule}: {n}")
    out(f"  规则匹配方式取值：{counter_line(match_kinds)}")
    out(f"  规则作用字段：{counter_line(rule_fields)}")

    out("\n[8] 确认实例自身的成本（来源：data/confirmed.jsonl 的 segment_token_events）")
    fields = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    totals = dict.fromkeys(fields, 0)
    per_instance = []
    events_missing = 0
    for r in confirmed:
        evs = (r.get("behavior") or {}).get("segment_token_events") or []
        if not evs:
            events_missing += 1
        inst = 0
        for ev in evs:
            for f in fields:
                v = ev.get(f)
                if v:
                    totals[f] += v
                    if f in ("input_tokens", "output_tokens"):
                        inst += v
        per_instance.append(inst)
    out(f"  无 token 记录的实例：{events_missing}/{total}")
    for f in fields:
        out(f"  {f} 合计：{totals[f]}")
    ordered = sorted(per_instance)
    if ordered:
        mid = ordered[len(ordered) // 2]
        out(f"  单实例的输入输出 token 之和：合计 {sum(ordered)}，中位 {mid}，最大 {ordered[-1]}")
    out("  说明：这是冗余行为自身发出的成本。它此后每一轮仍被携带的成本需要事件表全量，本脚本不计算。")

    out("\n[9] 会话层构成（来源：data/sessions.jsonl）")
    out(f"  会话数：{len(sessions)}")
    out(f"  harness：{counter_line(collections.Counter(s['agent'] for s in sessions))}")
    out(f"  仓库数：{len({s['repo_id'] for s in sessions})}")
    multi_model_sessions = sum(1 for s in sessions if (s.get("distinct_models") or 0) > 1)
    out(f"  一条会话内出现多个模型：{multi_model_sessions}/{len(sessions)}")

    if "trace_events_0" in paths:
        out(f"\n[10] 事件层字段取值（来源：data/trace_events-00000.jsonl 前 {TRACE_EVENT_SAMPLE} 行）")
        events = list(read_jsonl(paths["trace_events_0"], TRACE_EVENT_SAMPLE))
        out(f"  样本事件数：{len(events)}")
        out(f"  role 取值：{counter_line(collections.Counter(e.get('role') for e in events))}")
        out(f"  turn_type 取值：{counter_line(collections.Counter(e.get('turn_type') for e in events))}")
        out(f"  内容来源 content_source：{counter_line(collections.Counter(e.get('content_source') for e in events))}")
        for field in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                      "cache_creation_input_tokens", "char_count", "transcript_line"):
            nonnull = sum(1 for e in events if e.get(field) is not None)
            out(f"  字段 {field} 非空：{nonnull}/{len(events)}")

    out("\n" + "=" * 72)
    out("复算结束。以上每一行都可与 docs/research/empirical-study/method/facts/挖掘实测事实.md 逐条对照。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
