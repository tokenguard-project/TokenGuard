"""Send the pilot intent-judge requests to DeepSeek (ds-claude endpoint/model).

Reads work/send-list.jsonl, sends each unit's request through the r3 product
prompt path, computes the product verdict with _verdict_for_trigger, and
appends results.jsonl.  Concurrency <= 4; every answer is content-cached, so
a rerun only fills units with no usable answer.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pilot_lib as L

HERE = Path(__file__).resolve().parent
WORK = L.DATA / "intent"
OUT = WORK / "results.jsonl"
BLOCK = WORK / "block.txt"
_write = threading.Lock()


def _clean_content(content):
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _case(row, request):
    from src.engine.detection.redundancy.intent import record_from_payload
    from src.engine.detection.redundancy.judge import JudgeCase

    records = tuple(
        rec for rec in (record_from_payload(p) for p in request.get("records", []))
        if rec is not None
    )
    return JudgeCase(
        candidate=SimpleNamespace(node_id=row["node_id"], category="goal_inflation", evidence={}),
        chain=SimpleNamespace(),
        intent_prefix_hash="",
        checklist=(),
        action_summary="",
        order=row.get("order", 0),
        records=records,
        user_entries=tuple(request.get("user_entries", [])),
        checks=tuple(request.get("checks", [])),
        action=request.get("action", {}),
        trigger="unmatched_ask" if "unmatched_ask" in request else "records",
        request=request,
        own_result=tuple(row.get("own_result") or ()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list", default=str(WORK / "send-list.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cohort", choices=("epos", "label0"))
    a = ap.parse_args()
    L.setup_env(WORK / "scratch", cache_db=WORK / "cache.sqlite",
                call_log=WORK / "logs" / "calls.jsonl")
    from src.engine.detection.redundancy.judge import IntentJudge
    from src.engine.mining.causal.analysis_provider import ProviderCallResult

    provider = L.make_provider()
    judge = IntentJudge(SimpleNamespace(is_available=False), None)
    block = {l.strip() for l in BLOCK.read_text(encoding="utf-8").split() if l.strip()}
    out_path = Path(a.out)
    rows = [json.loads(l) for l in Path(a.list).open(encoding="utf-8")]
    if a.cohort:
        rows = [r for r in rows if r.get("cohort") == a.cohort]
    rows.sort(key=lambda r: (r.get("cohort") != "epos", r.get("batch", ""), r["unit"]))
    done = set()
    if out_path.exists():
        for l in out_path.open(encoding="utf-8"):
            r = json.loads(l)
            if os.environ.get("PILOT_RETRY_INVALID") == "1":
                if r.get("error") is None:
                    done.add(r["unit"])
            elif r.get("error") in (None, "invalid_response", "blocked") or r.get("skipped"):
                done.add(r["unit"])
    todo = [r for r in rows if r["unit"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"rows {len(rows)} done {len(done)} todo {len(todo)} workers {a.workers}", flush=True)

    def one(row):
        unit = row["unit"]
        request = row["request"]
        out = {"unit": unit, "trace": row["trace"], "batch": row.get("batch"),
               "cohort": row["cohort"], "harness": row.get("harness"),
               "family": row["family"], "effect": row["effect"], "node_id": row["node_id"],
               "chars": row.get("chars"), "verdict": None, "kind": None,
               "error": None, "content": None, "skipped": None, "seconds": None,
               "model": os.environ.get("PILOT_MODEL", "deepseek-flash")}
        if row["effect"] == "read":
            out.update(skipped="read_only", verdict="NOT_REDUNDANT", reason="read_only")
            with _write, out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            return out
        body = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
        sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if any(sha.startswith(b) or b.startswith(sha) for b in block):
            out.update(error="blocked", verdict=None, content=None)
            with _write, out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            return out
        t0 = time.monotonic()
        try:
            res = provider.judge_triggered_action(request, timeout_seconds=600)
            content, err = res.content, res.error_kind
        except Exception as exc:  # recorded, never raised
            content, err = None, type(exc).__name__
        verdict = kind = rationale = None
        if content and not err:
            cleaned = _clean_content(content)
            if cleaned != content:
                out["stripped_fences"] = True
            try:
                v = judge._verdict_for_trigger(_case(row, request), ProviderCallResult(cleaned))
                verdict, kind, rationale = v.verdict, getattr(v, "kind", None), v.rationale
            except Exception as exc:
                verdict, kind, rationale = f"parse_error:{type(exc).__name__}", None, None
        out.update(error=err, content=content, verdict=verdict, kind=kind,
                   reason=rationale, seconds=round(time.monotonic() - t0, 1))
        with _write, out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        return out

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, r) for r in todo]), 1):
            o = fut.result()
            print(time.strftime("%H:%M:%S"), f"{i}/{len(todo)}", o["cohort"],
                  o["unit"][-24:], o.get("skipped") or o["error"], o["verdict"],
                  o["seconds"], flush=True)
    print("finished", len(todo), "secs", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
