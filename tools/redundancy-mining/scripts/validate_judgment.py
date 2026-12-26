"""校验 opencode 返回的判定结果。**不通过就作废退回重判。**

## 为什么需要这一层

规模一上来就没人能逐条复核。不设校验，等于把「粗制滥造」从人手里换到
模型手里。

最关键的一条是 **引用必须逐字命中原文**：判定者声称「用户在步 1955 说了
X」，就必须把 X 原样抄出来，脚本回到步 1955 做子串匹配。对不上即作废。

这一条让模型无法凭空编造步号 —— 编了就对不上原文。其余校验（步号存在、
`P_first` 必须是用户消息且早于 `P_act`、类型在表内、片段编号在预切表内）
都是廉价的一致性检查。

## 校验不做什么

它**不判断结论对不对**。「这段是不是真的冗余」是语义问题，靠双人独立
判定 + 不一致仲裁解决，不是靠脚本。校验只保证：结论所依据的事实是真的。

用法:
    python validate_judgment.py <判定.json> --candidate <候选 id>
    python validate_judgment.py --batch results/  # 批量，结果入库
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db  # noqa: E402
from codes import BY_CODE, ENUMS  # noqa: E402
from transcript_parser import load  # noqa: E402

REQUIRED = ("有无冗余",)
QUOTE_MIN = 8          # 短于此的引用不做匹配（太短容易偶然命中）


def _norm(s: str) -> str:
    """归一化：压缩空白、去掉零宽字符。匹配时两边都过一遍。"""
    s = (s or "").replace("​", "").replace("﻿", "")
    return re.sub(r"\s+", " ", s).strip().lower()


# 摘要格式给每一步加的前缀。标注者读的是 `export_windows.py` 生成的摘要
# （`[1960] 调用 npm test`、`[1955] 用户: …`、`[9] 结果 → 1290字 sha=ab12 | …`），
# 校验时回查的却是 sqlite 里的原始 content——原文里并没有「调用 」「用户: 」
# 这些字。标注者连前缀一起抄下来，就会被误判成编造。
#
# 实测这一条误杀了开放编码轮 11% 的产出，其中包括 `调用 npm test` 这种
# 一眼就能看出是格式前缀的引用。
DIGEST_PREFIX = re.compile(
    r"^\s*(\[\d+\]\s*)?"
    r"(调用\s+|用户:\s*|AGENT:\s*|思考:\s*|元:\s*|"
    r"结果\s*(→|->)\s*\d+字\s*sha=\w+\s*\|\s*)+",
    re.I)


def _strip_digest(s: str) -> str:
    return DIGEST_PREFIX.sub("", s or "").strip()


def locate_quote(quote: str, step: int | None,
                 by_idx: dict) -> tuple[str, str, int | None]:
    """在轨迹里定位一句引用 —— 防编造的核心，判定与开放编码共用。

    返回 `(状态, 说明, 纠正后步号)`，状态取值：

      ``ok``      引用逐字出现在 `step` 里
      ``moved``   不在 `step`，但在窗口内某处逐字存在，步号已纠正
      ``short``   引用太短，没做匹配
      ``missing`` 整个窗口都找不到 —— 疑似编造

    ``moved`` 之所以不算错：同一轮里 assistant 文本、思考、工具调用会占相邻
    步号，模型容易记到隔壁那一步上。只要引用在窗口内逐字存在，防编造的性质
    就保住了。全窗口都找不到才是编造。
    """
    nq = _norm(quote)
    if len(nq) < QUOTE_MIN:
        return "short", f"引用过短（{len(nq)} 字），未做匹配", None
    if step is not None and step in by_idx and nq in _norm(by_idx[step]["text"]):
        return "ok", "", None
    found = [n for n, e in by_idx.items() if nq in _norm(e["text"])]
    if not found:
        # 再试一次：剥掉摘要格式的前缀。标注者读的是摘要，原文里没有
        # 「调用 」「结果 → N字 sha=… | 」这些字。
        stripped = _norm(_strip_digest(quote))
        if len(stripped) >= QUOTE_MIN:
            if step is not None and step in by_idx and \
                    stripped in _norm(by_idx[step]["text"]):
                return "ok", "", None
            found = [n for n, e in by_idx.items()
                     if stripped in _norm(e["text"])]
    if not found:
        return "missing", f"整个窗口内都找不到。声称的引用：{str(quote)[:60]!r}", None
    near = min(found, key=lambda n: abs(n - step)) if step is not None else found[0]
    d = f"（差 {abs(near - step)} 步）" if step is not None else ""
    return "moved", f"不在步 {step}，实际在步 {near}{d}，已自动纠正", near


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        if self.ok and not self.warnings:
            return "✅ 通过"
        out = []
        if self.errors:
            out.append("❌ 作废，原因：")
            out += [f"   - {e}" for e in self.errors]
        if self.warnings:
            out.append("⚠️  提示：")
            out += [f"   - {w}" for w in self.warnings]
        return "\n".join(out)


def validate(payload: dict, cand: dict, by_idx: dict) -> Report:
    """校验单份判定。

    `by_idx` 把步号映射到 `{"kind": ..., "text": ...}`。
    两种语料的步号口径不同，由各自的加载函数负责归一化：

      本地 prepare_candidate 的候选  → `Step.step_idx`
      学弟 candidates-1k.sqlite 的窗口 → `event.turn_number`

    `cand` 需含 win_start / win_end；`segments` 可选（学弟的语料没有预切片段，
    该项检查自动跳过）。
    """
    r = Report()
    corrections: dict[str, int] = {}      # 引用步号的自动纠正，回写给调用方
    lo, hi = cand["win_start"], cand["win_end"]

    for f in REQUIRED:
        if f not in payload:
            r.err(f"缺少必填字段「{f}」")
    if not r.ok:
        return r

    verdict = payload.get("有无冗余")
    if verdict not in ("有", "无", "不确定"):
        r.err(f"「有无冗余」取值非法：{verdict!r}，只能是 有/无/不确定")
        return r

    # 判「无」时不要求其余字段 —— 允许答「无」是设计的一部分，
    # 强迫每条都找出冗余正是产生垃圾标注的主因
    if verdict != "有":
        return r

    def check_step(field: str, required_kind: str | None = None) -> int | None:
        v = payload.get(field)
        if v is None:
            r.err(f"判「有」时必须给出「{field}」")
            return None
        if not isinstance(v, int):
            r.err(f"「{field}」必须是整数步号，实际是 {v!r}")
            return None
        if v not in by_idx:
            r.err(f"「{field}」= {v}，该步号在轨迹中不存在")
            return None
        if not (lo <= v <= hi):
            r.err(f"「{field}」= {v} 超出候选窗口 [{lo}, {hi}]")
            return None
        if required_kind and by_idx[v]["kind"] != required_kind:
            r.err(f"「{field}」= {v} 是 {by_idx[v]['kind']} 消息，"
                  f"必须是 {required_kind}")
            return None
        return v

    def check_quote(qfield: str, sfield: str, step: int | None) -> None:
        """核心防编造：引用必须逐字出现在被引步骤里。"""
        q = payload.get(qfield)
        if step is None:
            return
        if not q:
            r.err(f"给出了「{sfield}」却没有「{qfield}」——"
                  f"引用原文是必填的")
            return
        status, detail, near = locate_quote(q, step, by_idx)
        if status == "ok":
            return
        if status == "short":
            r.warn(f"「{qfield}」{detail}")
        elif status == "moved":
            r.warn(f"「{qfield}」{detail}")
            corrections[sfield] = near
        else:
            r.err(f"「{qfield}」{detail} —— 引用必须逐字抄录，疑似编造")

    p_first = check_step("用户要求首次出现位置", "user")
    p_act = check_step("agent实际做法位置")
    check_quote("用户原话", "用户要求首次出现位置", p_first)
    check_quote("agent原话", "agent实际做法位置", p_act)

    p_first = corrections.get("用户要求首次出现位置", p_first)
    p_act = corrections.get("agent实际做法位置", p_act)
    payload["_步号纠正"] = corrections or None
    if p_first is not None and p_act is not None and p_first >= p_act:
        r.err(f"用户要求出现在步 {p_first}，agent 做法在步 {p_act} —— "
              f"要求必须**早于**行为，否则 AGENT 归因不成立")

    # 责任归属
    attr = payload.get("责任归属")
    if attr not in ENUMS["L2"]:
        r.err(f"「责任归属」取值非法：{attr!r}，"
              f"只能是 {'/'.join(ENUMS['L2'])}")
    elif attr == "AGENT" and p_first is None:
        r.err("判 AGENT 必须给出「用户要求首次出现位置」")

    # 片段编号必须在预切表内
    valid_segs = {s["span_idx"] for s in cand.get("segments") or []}
    segs = payload.get("冗余片段编号") or []
    if not isinstance(segs, list):
        r.err(f"「冗余片段编号」必须是数组，实际是 {segs!r}")
    elif valid_segs:                    # 无预切片段的语料跳过此检查
        for sg in segs:
            if sg not in valid_segs:
                r.err(f"片段编号 {sg} 不在预切表 {sorted(valid_segs)} 中")

    # 类型必须在映射表内
    types = payload.get("类型") or []
    if not isinstance(types, list):
        r.err(f"「类型」必须是数组，实际是 {types!r}")
        types = []
    for t in types:
        if t not in BY_CODE:
            r.err(f"类型代号 {t!r} 不在映射表中")

    # 每个类型都要有证据步号
    ev = payload.get("各类型证据步号") or {}
    if not isinstance(ev, dict):
        r.err("「各类型证据步号」必须是对象")
    else:
        for t in types:
            if t not in ev:
                r.err(f"类型 {t} 没有给出证据步号 —— 给不出证据的类型不成立")
            elif ev[t] not in by_idx:
                r.err(f"类型 {t} 的证据步号 {ev[t]} 在轨迹中不存在")

    if not types and not payload.get("不适用现有类型"):
        r.err("判「有」但既没给类型，也没标「不适用现有类型」")
    if payload.get("不适用现有类型") and not payload.get("自己的描述"):
        r.err("标了「不适用现有类型」就必须填「自己的描述」")

    # 描述维度（选填，填了就要合法）
    for field, layer in (("反复程度", "D1"), ("触发情况", "D2"),
                         ("本可被什么拦住", "D3")):
        v = payload.get(field)
        if v is not None and v not in ENUMS[layer]:
            r.err(f"「{field}」取值非法：{v!r}，"
                  f"只能是 {'/'.join(ENUMS[layer])}")

    return r


BUNDLE = os.environ.get(
    "SWECHAT_BUNDLE",
    "/Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite")


def load_bundle_window(bconn, wid: str) -> tuple[dict, dict] | None:
    """从学弟的召回库里取一个窗口，归一化成 (cand, by_idx)。

    步号口径是 `event.turn_number`（该会话内的轮次序号），与本地
    prepare_candidate 的 `Step.step_idx` 不是一回事，不能混用。
    """
    w = bconn.execute("SELECT * FROM window WHERE window_id=?", (wid,)).fetchone()
    if w is None:
        return None
    rows = bconn.execute(
        "SELECT e.turn_number, e.role, e.turn_type, e.content "
        "FROM window_event we JOIN event e ON e.event_id=we.event_id "
        "WHERE we.window_id=? ORDER BY we.ordinal", (wid,)).fetchall()
    by_idx: dict[int, dict] = {}
    for e in rows:
        n = e["turn_number"]
        # 同一 turn_number 可能有多条事件（思考+调用+结果），文本合并，
        # 角色取第一条非 metadata 的——引用匹配只需要文本包含即可
        cur = by_idx.setdefault(n, {"kind": e["role"], "text": ""})
        if cur["kind"] == "metadata" and e["role"] != "metadata":
            cur["kind"] = e["role"]
        cur["text"] += (e["content"] or "") + "\n"
    cand = {"window_id": wid, "session_id": w["session_id"],
            "win_start": w["start_turn"], "win_end": w["end_turn"],
            "segments": None}
    return cand, by_idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", help="判定目录，文件名 <window_id>.json")
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--judge", default="opencode-glm5.2")
    ap.add_argument("--write", action="store_true", help="结果入库")
    args = ap.parse_args()

    import sqlite3
    bconn = sqlite3.connect(args.bundle)
    bconn.row_factory = sqlite3.Row

    files = sorted(glob.glob(os.path.join(args.batch or "", "**", "*.json"),
                             recursive=True))
    if not files:
        print(__doc__)
        return 2

    conn = db.connect() if args.write else None
    npass = nfail = nmiss = 0
    reasons: dict[str, int] = {}
    for fp in files:
        wid = os.path.basename(fp)[:-5]
        got = load_bundle_window(bconn, wid)
        if got is None:
            nmiss += 1
            continue
        cand, by_idx = got
        try:
            payload = json.load(open(fp, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            nfail += 1
            reasons[f"JSON 解析失败: {type(exc).__name__}"] = \
                reasons.get(f"JSON 解析失败: {type(exc).__name__}", 0) + 1
            continue
        rep = validate(payload, cand, by_idx)
        if rep.ok:
            npass += 1
        else:
            nfail += 1
            for e in rep.errors:
                key = re.sub(r"\d+", "N", e)[:70]
                reasons[key] = reasons.get(key, 0) + 1
        if conn is not None:
            conn.execute(
                "INSERT OR REPLACE INTO judgments (candidate_id,judge,phase,"
                "payload,valid,invalid_reason,created_at) "
                "VALUES (?,?,?,?,?,?,datetime('now'))",
                (wid, args.judge, "B",
                 json.dumps(payload, ensure_ascii=False), int(rep.ok),
                 "; ".join(rep.errors) or None))
    if conn is not None:
        conn.commit()

    tot = npass + nfail
    print(f"校验 {tot} 份｜通过 {npass}｜作废 {nfail}"
          + (f"（作废率 {100*nfail/tot:.0f}%）" if tot else "")
          + (f"｜窗口不在库中 {nmiss}" if nmiss else ""))
    if reasons:
        print("\n作废原因 Top:")
        for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:10]:
            print(f"  {v:>4}×  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
