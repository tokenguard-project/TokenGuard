"""校准包生成器：把二、三轮抽样里已用旧口径编码的 133 个窗，做成盲重编码工作包。

全量判定跑完后，没有校准就没有 recall/FPR，冗余率只是松紧未知的下界。校准的
做法是：把第二、三轮抽样里已经用旧口径编码过的 133 个窗，按新定义重新编码一遍，
再和 LLM 判定结果对比。重编码必须是盲的——看得见 LLM 判了什么或旧标签，测出来
就不是真值而是跟着答案抄。所以本脚本产出两套**互斥**的文件：

- ``worksheet/`` 交给重编码者：每窗一个 md，只有判官当时看到的同一份证据包和一张
  空白编码表，绝对不许出现 LLM 判定、旧标签或任何暗示答案的东西；
- ``key.csv`` 留在自己手里：旧标签 + LLM 两遍判定，重编码完成后再 join。

这两者混在一起就毁掉整个校准，下面的字段清单严格照上面分开——这是全文件最容易
被后人"顺手合并"掉的设计，改的时候请先读这段。只写这一个文件，不改其它任何文件；
纯标准库（可 import 同目录兄弟模块），禁止联网。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from bundle import open_bundle, DEFAULT_DB
from evidence import build_pack
from report_stats import DEFAULT_OUT, JUDGMENTS_DB, _main_set_windows

# Derived from this file, not hardcoded: the sampling sheets live in the repo,
# so an absolute path would break in any other checkout or worktree.
SAMPLE_DIR = HERE.parents[2] / "SWE-chat" / "冗余类型抽样"
DEFAULT_DEST = (r"D:\work\auto_promotion\token_reduce\.tmp"
                r"\swe-chat-screening\calibration")
CURRENT_HASH = "e7f4cd61a7c71cbe"
N_CODED = 133          # 二轮 100 + 三轮前 33
N_OLD_POSITIVE = 19    # 二轮 17 + 三轮 2
DEV_TARGET = 80        # 其余 53 进 test

_WORKSHEET_TEMPLATE = """# 校准重编码 {index:03d} · {short}

> 完整 window_id：`{wid}`
> **不要去查这个窗口的判定结果**——本次编码是盲的，看过 LLM 的判定就不是校准了。

## 编码表（先填这里，填完再看证据也可以，但别回头改）

判定问题：删掉这一段，最终交付会变差吗？按贡献链找**第一个**断点。

- [ ] **本窗没有冗余段** —— 勾这个就不用填下面的表
- 有冗余段，逐段填：

| # | 成员 turn（逗号分隔） | R | C | 一句话理由 |
|---|---|---|---|---|
| 1 |  |  |  |  |
| 2 |  |  |  |  |

- **R**：`R1` 无效果 / `R2` 效果未被消费 / `R3` 产物未入交付 /
  `R4` 交付但不在用户目标内 / `R0` 证据不足以定断点
- **C**：`C1` 归责 agent 自身 / `C2` 需求侧（歧义、需求变更、用户明确指示）/
  `C3` 环境或框架（上下文被逐出后的必要重读、工具契约变更、瞬时故障）
- 拿不准一律填 `R0`，**不要**为了凑数判冗余——精度优先是这套协议的硬规则。

---

## 证据包（与判官当时看到的完全一致）

{pack_text}
"""

_README = """# 校准包：133 窗盲重编码

全量判定跑完、prompt 冻结在 `e7f4cd61a7c71cbe` 之后，用**新定义**把第二、三轮
抽样里已经用旧口径编码过的 **133 个窗**重新编码一遍，再和 LLM 判定结果对比，
得到 recall / FPR。没有这一步，冗余率只是松紧未知的下界。

## 两个文件为什么必须分开

- `worksheet/` 交给重编码者：每窗一个 md，只有判官当时看到的同一份证据包 + 一张
  空白编码表。这里**绝对不能出现** LLM 的判定、旧标签、或任何暗示答案的东西——
  看见答案就不是测真值而是跟着抄。
- `key.csv` 留在自己手里：旧标签 + LLM 两遍判定，重编码完成后再 join。

两份混在一起就毁掉整个校准。`worksheet_index.csv` 只是 worksheet 的目录，不含任何
标签列，可以跟着 worksheet 一起交出去。

## 两级验收判据

- 单判：recall ≥ 80% ∧ 清白窗 FPR ≤ 15%
- 双判合取：清白窗 FPR ≤ 5%

## 现状：这是验收判据，不是迭代闸门

全量已经跑完、prompt 已冻结在 `e7f4cd61a7c71cbe`。这两级判据现在是**验收判据不是
迭代闸门**——没达标也不能靠改 prompt 补救（改了 `prompt_hash` 就变，2.5 万次调用
作废），只能如实报 recall/FPR 并做 Rogan–Gladen 修正：

    修正值 = (观测率 − FPR) / (recall − FPR)

另有一条硬规则：**看过 test 半区结果之后不许回头改编码规范**——那等于用 test 调参。
"""


def _section(text, needle):
    """标题里含 needle 的那一节的正文，遇到下一个 '## ' 就结束。"""
    out, inside = [], False
    for ln in text.splitlines():
        if ln.startswith("## "):
            inside = needle in ln
            continue
        if inside:
            out.append(ln)
    return "\n".join(out)


def _table_prefixes(block):
    """只取管道表格每行的第一格——窗口列。两份表都在正文里引用了大量
    反例前缀，不限定在第一格会把反例一起捞进来。"""
    got = []
    for ln in block.splitlines():
        if not ln.strip().startswith("|"):
            continue
        cell = ln.split("|")[1].strip()
        if re.fullmatch(r"[0-9a-f]{8}", cell):
            got.append(cell)
    return got


def coded_windows() -> tuple[list[str], list[str]]:
    round2 = (SAMPLE_DIR / "sample2_window_ids.txt").read_text(
        encoding="utf-8").split()
    round3 = (SAMPLE_DIR / "sample3_window_ids.txt").read_text(
        encoding="utf-8").split()
    # 文件本身按 window_id 排好序，但排序是幂等的——显式写出来。
    round3_coded = sorted(round3)[:33]
    coded = round2 + round3_coded
    assert len(coded) == N_CODED, f"expected {N_CODED} coded, got {len(coded)}"
    # 下一步靠 8 字符前缀去认旧标签，前缀撞车会让映射歧义。
    assert len({w[:8] for w in coded}) == N_CODED, "8-char window prefixes collide"
    return coded, round3_coded


def old_positive_windows(coded) -> set[str]:
    prefix_to_wid = {w[:8]: w for w in coded}
    positives = set()
    for name in ("coding-round2.md", "coding-round3.md"):
        text = (SAMPLE_DIR / name).read_text(encoding="utf-8", errors="replace")
        for prefix in _table_prefixes(_section(text, "真冗余")):
            wid = prefix_to_wid.get(prefix)
            if wid is None:
                raise RuntimeError(f"prefix {prefix} in {name} not in coded windows")
            positives.add(wid)
    if len(positives) != N_OLD_POSITIVE:
        # 编码表被改动过就该在这里炸，而不是悄悄产出一个错的校准集。
        raise RuntimeError(f"old positive count {len(positives)} != {N_OLD_POSITIVE}")
    return positives


def split_dev_test(coded, positives) -> dict[str, str]:
    """按旧标签分层的 3:2 dev/test 划分，确定性、不用随机数。"""
    out = {}
    for ids in (sorted(positives), sorted(set(coded) - positives)):
        for i, wid in enumerate(ids):
            out[wid] = "dev" if i % 5 in (0, 1, 2) else "test"
    n_dev = sum(1 for v in out.values() if v == "dev")
    assert DEV_TARGET - 3 <= n_dev <= DEV_TARGET + 3, n_dev
    return out


def llm_verdicts(conn, coded, main_windows, prompt_hash: str = CURRENT_HASH) -> dict[str, dict]:
    """每个窗两遍判定的摘要，只作 key.csv 用。"""
    verdicts = {w: {"pass1_confirmed": 0, "pass2_confirmed": 0,
                    "pass1_R": [], "pass2_R": [],
                    "in_main_set": 1 if w in main_windows else 0}
                for w in coded}
    qmarks = ",".join("?" * len(coded))
    rows = conn.execute(
        "SELECT window_id, pass_no, R, status FROM segment"
        f" WHERE prompt_hash=? AND window_id IN ({qmarks})",
        (prompt_hash, *coded)).fetchall()
    for wid, pass_no, r, status in rows:
        v = verdicts.get(wid)
        if v is None:
            continue
        key = f"pass{pass_no}"
        if status == "confirmed":
            v[f"{key}_confirmed"] += 1
            if r and r not in v[f"{key}_R"]:
                v[f"{key}_R"].append(r)
    for v in verdicts.values():
        for key in ("pass1_R", "pass2_R"):
            v[key] = ";".join(sorted(v[key]))
    return verdicts


def write_worksheet(dest, wid, index, split, pack_text) -> Path:
    out_dir = Path(dest) / "worksheet" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{index:03d}-{wid[:8]}.md"
    # str.format cannot slice, so the short id is passed in rather than
    # written as {wid[:8]} in the template.
    path.write_text(_WORKSHEET_TEMPLATE.format(index=index, wid=wid, short=wid[:8],
                                               pack_text=pack_text),
                    encoding="utf-8")
    return path


def _write_csv(path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def build(conn, jconn, dest, main_windows, prompt_hash: str = CURRENT_HASH) -> dict:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    coded, round3_coded = coded_windows()
    round3_set = set(round3_coded)
    positives = old_positive_windows(coded)
    split = split_dev_test(coded, positives)
    verdicts = llm_verdicts(jconn, coded, main_windows, prompt_hash)

    worksheets, render_failures = [], []
    for index, wid in enumerate(coded):
        try:
            pack = build_pack(conn, wid)
        except Exception as e:
            # 一条坏数据不该拥有停机权，这个坑在本项目已经踩过一次。
            render_failures.append({"window_id": wid, "error": str(e)})
            continue
        path = write_worksheet(dest, wid, index, split[wid], pack.user_message)
        worksheets.append({"index": index, "window_id": wid, "split": split[wid],
                           "file": path.relative_to(dest).as_posix()})

    _write_csv(dest / "worksheet_index.csv",
               ["index", "window_id", "split", "file"],
               [[r["index"], r["window_id"], r["split"], r["file"]]
                for r in worksheets])
    _write_csv(dest / "key.csv",
               ["window_id", "split", "old_round", "old_label",
                "pass1_confirmed", "pass2_confirmed", "pass1_R", "pass2_R",
                "in_main_set"],
               [[wid, split[wid],
                 "round2" if wid not in round3_set else "round3",
                 1 if wid in positives else 0,
                 verdicts[wid]["pass1_confirmed"],
                 verdicts[wid]["pass2_confirmed"],
                 verdicts[wid]["pass1_R"], verdicts[wid]["pass2_R"],
                 verdicts[wid]["in_main_set"]]
                for wid in coded])
    preview = old_rubric_preview(coded, positives, verdicts)
    (dest / "README.md").write_text(
        _README + _preview_section(preview), encoding="utf-8")

    n_dev = sum(1 for v in split.values() if v == "dev")
    return {"coded": len(coded), "old_positive": len(positives),
            "dev": n_dev, "test": len(coded) - n_dev,
            "dev_old_positive": sum(1 for w in positives if split[w] == "dev"),
            "test_old_positive": sum(1 for w in positives if split[w] == "test"),
            "worksheets_written": len(worksheets),
            "old_rubric_preview": preview,
            "render_failures": render_failures}


def old_rubric_preview(coded, positives, verdicts) -> dict:
    """What the two-tier gates WOULD say if the old labels were the truth.

    They are not -- the old labels were coded before the definition was fixed,
    largely on form rules (literal repeated reads) that the full run later
    measured at 0/40 precision, which is exactly why they are being recoded.
    So this is not the calibration result. It is an early warning: if the
    recoding lands anywhere near the old labels, single-pass recall will miss
    the >=80% bar by a wide margin, and the prompt is frozen so it cannot be
    tuned toward the bar. Better to know that before paying for the recoding.
    """
    tp = sum(1 for w in coded if w in positives and verdicts[w]["in_main_set"])
    fn = sum(1 for w in coded if w in positives and not verdicts[w]["in_main_set"])
    fp = sum(1 for w in coded if w not in positives and verdicts[w]["in_main_set"])
    tn = len(coded) - tp - fn - fp
    return {"caveat": "against the OLD rubric, not the calibration",
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall_pct": round(100 * tp / (tp + fn), 1) if tp + fn else None,
            "fpr_pct": round(100 * fp / (fp + tn), 1) if fp + tn else None}


def _preview_section(p: dict) -> str:
    return f"""

## 附：拿旧标签当真值算出来的两级判据（**不是校准结果**）

| | 值 |
|---|---:|
| TP / FN / FP / TN | {p['tp']} / {p['fn']} / {p['fp']} / {p['tn']} |
| 单判 recall | **{p['recall_pct']}%**（判据 ≥80%） |
| 清白窗 FPR | **{p['fpr_pct']}%**（判据 ≤15%，合取 ≤5%） |

**旧标签不是真值**，它是定义定稿前按形态规则编的，其中占比最大的"逐字重复读取"
一类在全量上实测精度 0/40——这正是要重编码的原因。所以上表**不能当校准结果引用**。

但它是一个必须提前知道的预警：**FPR 一侧很宽裕，recall 一侧差得很远。**
如果重编码的结果和旧标签大方向一致，单判 recall ≥80% 这条判据会大幅落空，
而 prompt 已冻结、不能朝判据调。真出现这个局面时，正确的处理是**如实报 recall/FPR
并做 Rogan–Gladen 修正**，同时在报告里写明"≥80% 这条判据是在放量前设的，
放量后它已不是可迭代的闸门"——而不是回头改定义去够那条线。
"""


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default=DEFAULT_DB, help="candidate bundle (read-only)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="directory holding judgments.sqlite and deliverables/")
    ap.add_argument("--dest", default=DEFAULT_DEST, help="calibration output directory")
    ap.add_argument("--hash", default=CURRENT_HASH,
                    help="prompt_hash the frozen protocol produced")
    args = ap.parse_args(argv)
    main_windows = _main_set_windows(Path(args.out) / "deliverables")
    conn = jconn = None
    try:
        conn = open_bundle(args.bundle)
        jconn = sqlite3.connect(
            "file:" + (Path(args.out) / JUDGMENTS_DB).as_posix() + "?mode=ro", uri=True)
        stats = build(conn, jconn, args.dest, main_windows, prompt_hash=args.hash)
    finally:
        if jconn is not None:
            jconn.close()
        if conn is not None:
            conn.close()
    print(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True))
    return 1 if stats["render_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
