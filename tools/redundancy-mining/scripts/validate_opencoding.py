"""校验开放编码轮的产出。

与 `validate_judgment.py` 的区别：开放编码**没有类型清单**可校验，
所以只能查两件事——引用是不是真的（防编造），描述是不是真的针对
这个窗口（防罐头）。

防罐头这一条在这里比在判定轮更要紧：开放编码的全部价值在于描述的
多样性，一旦模型开始复用同一句话，这一轮就白跑了。上一轮判定里出
现过 56 份共用一句理由，所以这里直接做全批的重复检测。

用法:
    python validate_opencoding.py --batch data/opencoding
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from validate_judgment import (  # noqa: E402
    BUNDLE, Report, _norm, locate_quote, load_bundle_window)

MIN_DESC = 60          # `浪费在哪` 的最少字数
CODE_RE = re.compile(r"\b(?:REP|EXC|VOID|MIS|COORD)-[A-Z]{3,}\b")


def validate(payload: dict, cand: dict, by_idx: dict) -> Report:
    r = Report()

    if "window_id" not in payload:
        r.err("缺少「window_id」")
        return r

    waste = (payload.get("浪费在哪") or "").strip()
    has_waste = bool(waste)

    # 用了代号就等于回到了预设分类，这一轮的意义就没了
    for field in ("浪费在哪", "为什么会发生", "没有浪费的理由"):
        hit = CODE_RE.findall(payload.get(field) or "")
        if hit:
            r.err(f"「{field}」里用了代号 {sorted(set(hit))} —— "
                  f"本轮禁止使用任何预设类型代号，必须用自己的话描述")

    if has_waste:
        if len(waste) < MIN_DESC:
            r.err(f"「浪费在哪」只有 {len(waste)} 字，不足 {MIN_DESC} 字 —— "
                  f"描述太短通常意味着没有落到具体步骤上")
        if not re.search(r"\d{2,}", waste):
            r.err("「浪费在哪」里没有出现任何步号 —— 必须指到具体哪几步")
    elif not (payload.get("没有浪费的理由") or "").strip():
        r.err("既没填「浪费在哪」，也没填「没有浪费的理由」")

    if payload.get("把握程度") not in ("确定", "比较确定", "不太确定"):
        r.err(f"「把握程度」取值非法：{payload.get('把握程度')!r}")

    # 引用逐字命中 —— 与判定轮共用同一个实现
    step = payload.get("原话所在步号")
    quote = payload.get("原话") or ""
    if not quote:
        r.err("「原话」是必填的 —— 没有逐字引用就无法核实这份描述")
    elif not isinstance(step, int):
        r.err(f"「原话所在步号」必须是整数，实际是 {step!r}")
    else:
        lo, hi = cand["win_start"], cand["win_end"]
        if not (lo <= step <= hi):
            r.err(f"「原话所在步号」= {step} 超出窗口 [{lo}, {hi}]")
        else:
            status, detail, near = locate_quote(quote, step, by_idx)
            if status == "missing":
                r.err(f"「原话」{detail} —— 引用必须逐字抄录，疑似编造")
            elif status == "moved":
                r.warn(f"「原话」{detail}")
                payload["_步号纠正"] = {"原话所在步号": near}
            elif status == "short":
                r.warn(f"「原话」{detail}")

    for n in (payload.get("证据步号") or []):
        if not isinstance(n, int) or n not in by_idx:
            r.err(f"证据步号 {n!r} 在轨迹中不存在")

    return r


def check_boilerplate(payloads: dict[str, dict]) -> list[str]:
    """全批重复检测：同一句描述被多份复用，说明模型在套模板。"""
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for name, p in payloads.items():
        w = _norm(p.get("浪费在哪") or p.get("没有浪费的理由") or "")
        if len(w) >= 20:
            seen[w].append(name)
    out = []
    for w, names in sorted(seen.items(), key=lambda x: -len(x[1])):
        if len(names) > 1:
            out.append(f"{len(names)} 份共用同一句描述：{w[:70]}… "
                       f"（{', '.join(names[:3])}…）")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, help="开放编码输出目录")
    ap.add_argument("--bundle", default=BUNDLE)
    args = ap.parse_args()

    import sqlite3
    bconn = sqlite3.connect(args.bundle)
    bconn.row_factory = sqlite3.Row

    files = sorted(glob.glob(os.path.join(args.batch, "**", "*.json"),
                             recursive=True))
    ok = 0
    reasons: collections.Counter = collections.Counter()
    payloads: dict[str, dict] = {}

    for f in files:
        name = os.path.basename(f)[:-5]
        try:
            payload = json.load(open(f, encoding="utf-8"))
        except Exception as e:                             # noqa: BLE001
            reasons[f"JSON 无法解析：{e}"] += 1
            continue
        loaded = load_bundle_window(bconn, name)
        if loaded is None:
            reasons["窗口 id 在语料库中不存在"] += 1
            continue
        cand, by_idx = loaded
        r = validate(payload, cand, by_idx)
        if r.ok:
            ok += 1
            # 用相对路径而非 basename 做键：同一个窗口可能被派到多个批次目录，
            # 用 basename 会互相覆盖，罐头检测就漏掉了
            payloads[os.path.relpath(f, args.batch)] = payload
        else:
            for e in r.errors:
                reasons[e] += 1

    n = len(files)
    print(f"校验 {n} 份｜通过 {ok}｜作废 {n - ok}"
          f"（作废率 {100 * (n - ok) // max(n, 1)}%）")
    if reasons:
        print("\n作废原因 Top:")
        for msg, c in reasons.most_common(10):
            print(f"  {c:4d}×  {msg[:100]}")

    dup = check_boilerplate(payloads)
    if dup:
        print(f"\n⚠️  罐头描述 {len(dup)} 组 —— 这一轮的价值在于描述各不相同：")
        for d in dup[:10]:
            print(f"  {d}")
    else:
        print("\n✅ 通过的描述互不重复")
    return 0


if __name__ == "__main__":
    sys.exit(main())
