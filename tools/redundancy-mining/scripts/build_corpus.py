"""建抽样框：把 sessions 表拉进本地库，并判定每条会话的主模型。

## 为什么需要单独一步来「判定模型」

sessions 表**没有模型字段**（实测 39 列）：
  - `agent` 只有产品名：Claude Code / Gemini CLI / Agent / unknown
  - `cli_version` 100 条抽样**全为空串**

模型名只存在于 transcript 文件内部。但完整 transcript 平均 6MB，全库
5,851 条要下 35GB。改用 HTTP Range 只取前 128KB（实测返回 206，模型名
在头部就会出现），带宽降到约 750MB。

## 另一处实测修正

`transcript_path` 字段 **100/100 抽样全为空串**，但用 session_id 拼
`transcripts/<id>.jsonl` 照样取得到。因此**不能**拿这个字段判断
「有无原始 trace」——那会把整个数据集排除掉。

用法:
    export HF_TOKEN=hf_xxx
    python build_corpus.py --limit 1000                 # 拉前 1000 条并筛模型
    python build_corpus.py --limit 1000 --workers 12
    python build_corpus.py --report                     # 只看已入库的分布
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db  # noqa: E402
import hf_client  # noqa: E402

PAGE = 100
_print_lock = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def fetch_session_rows(limit: int) -> list[dict]:
    """按 sessions 表的原始顺序取前 limit 行。

    保留 row_offset —— 采样口径必须可复现。若日后改用随机抽样，
    只要固定种子并记录选中的 offset 集合即可。
    """
    out: list[dict] = []
    off = 0
    while len(out) < limit:
        n = min(PAGE, limit - len(out))
        page = hf_client.rows("sessions", off, n)
        rows = page.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = dict(r["row"])
            row["_offset"] = r.get("row_idx", off + len(out))
            out.append(row)
        off += len(rows)
        with _print_lock:
            print(f"  已取 {len(out)}/{limit} 行", end="\r", flush=True)
    print()
    return out[:limit]


def screen_one(row: dict) -> dict:
    """判定单条会话的主模型。只下 128KB。"""
    sid = row["session_id"]
    rec = {
        "session_id": sid,
        "row_offset": row.get("_offset"),
        "repo_id": row.get("repo_id"),
        "agent": row.get("agent"),
        "session_success": row.get("session_success"),
        "turn_count": row.get("turn_count"),
        "prompt_count": row.get("prompt_count"),
        "tool_call_count": row.get("tool_call_count"),
        "duration_seconds": row.get("duration_seconds"),
        "user_persona": row.get("user_persona"),
        "main_model": None,
        "all_models": [],
        "screen_error": None,
        "screened_at": _now(),
    }
    try:
        models = hf_client.models_in_head(sid)
        rec["all_models"] = models
        # 第一个出现的是主链模型；子 agent / 摘要常用更小的模型，
        # 实测 haiku 高频伴随 opus 出现，不能拿它当主模型。
        rec["main_model"] = models[0] if models else None
        if not models:
            rec["screen_error"] = "头部 128KB 内未出现模型名"
    except Exception as exc:  # noqa: BLE001
        rec["screen_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    conn = db.connect()

    if not args.report:
        print(f"1) 拉取 sessions 表前 {args.limit} 行…")
        rows = fetch_session_rows(args.limit)
        print(f"   得到 {len(rows)} 行")

        todo = [r for r in rows if not conn.execute(
            "SELECT 1 FROM sessions WHERE session_id=? AND screen_error IS NULL",
            (r["session_id"],)).fetchone()]
        print(f"2) 判定主模型（{len(todo)} 条待筛，已筛过的跳过）"
              f"，{args.workers} 并发，每条只下 128KB…")

        done = 0
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for rec in pool.map(screen_one, todo):
                rec["all_models"] = json.dumps(rec["all_models"],
                                               ensure_ascii=False)
                db.upsert_session(conn, rec)
                done += 1
                if done % 25 == 0:
                    conn.commit()
                    print(f"   {done}/{len(todo)}", end="\r", flush=True)
        conn.commit()
        print(f"   {done}/{len(todo)} 完成")

    print("\n=== 主模型分布 ===")
    q = ("SELECT COALESCE(main_model,'(未知)') m, COUNT(*) n FROM sessions "
         "GROUP BY m ORDER BY n DESC")
    for r in conn.execute(q):
        print(f"  {r['m']:38} {r['n']:5d}")

    print("\n=== 产品分布 ===")
    for r in conn.execute("SELECT COALESCE(agent,'(空)') a, COUNT(*) n "
                          "FROM sessions GROUP BY a ORDER BY n DESC"):
        print(f"  {r['a']:38} {r['n']:5d}")

    err = conn.execute("SELECT COUNT(*) FROM sessions "
                       "WHERE screen_error IS NOT NULL").fetchone()[0]
    print(f"\n筛选失败 {err} 条")
    if err:
        for r in conn.execute("SELECT screen_error e, COUNT(*) n FROM sessions "
                              "WHERE screen_error IS NOT NULL GROUP BY e "
                              "ORDER BY n DESC LIMIT 5"):
            print(f"  {r['n']:4d}  {r['e'][:90]}")

    print("\n=== 库状态 ===")
    for k, v in db.stats(conn).items():
        print(f"  {k:22} {v}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except hf_client.MissingToken as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)
