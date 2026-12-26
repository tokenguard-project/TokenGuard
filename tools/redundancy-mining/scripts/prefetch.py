"""并行预取 transcript 到本地缓存。

单独一步是因为下载是整条流水线里最长的一环（865 条 × 平均 6MB ≈ 5GB），
而它零 LLM 成本、可断点续传（已缓存的跳过）。先把它跑完，后面的候选
生成就全走本地缓存，可以反复重跑而不再触网。

用法:
    export HF_TOKEN=hf_xxx
    python prefetch.py --model-prefix claude-opus --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db  # noqa: E402
import hf_client  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-prefix", default="claude-opus")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    conn = db.connect()
    q = ("SELECT session_id FROM sessions WHERE screen_error IS NULL "
         "AND main_model LIKE ? ORDER BY row_offset")
    if args.limit:
        q += f" LIMIT {args.limit}"
    sids = [r["session_id"] for r in conn.execute(q, (args.model_prefix + "%",))]

    todo = [s for s in sids
            if not os.path.exists(os.path.join(hf_client.CACHE_DIR, f"{s}.jsonl"))]
    print(f"目标 {len(sids)} 条，已缓存 {len(sids)-len(todo)}，待下载 {len(todo)}",
          flush=True)
    if not todo:
        return 0

    t0 = time.time()
    errs: list[str] = []

    def get(sid: str) -> str | None:
        try:
            hf_client.fetch_transcript(sid)
        except Exception as exc:  # noqa: BLE001
            return f"{sid[:8]}: {type(exc).__name__}: {exc}"[:120]
        return None

    done = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for err in ex.map(get, todo):
            done += 1
            if err:
                errs.append(err)
            if done % 20 == 0 or done == len(todo):
                el = time.time() - t0
                rate = done / max(el, 1)
                print(f"  {done}/{len(todo)}  {rate:.1f} 条/秒  "
                      f"剩余约 {(len(todo)-done)/max(rate,.01)/60:.0f} 分钟  "
                      f"失败 {len(errs)}", flush=True)

    print(f"\n完成，用时 {(time.time()-t0)/60:.1f} 分钟，失败 {len(errs)} 条")
    for e in errs[:15]:
        print("  " + e)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except hf_client.MissingToken as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)
