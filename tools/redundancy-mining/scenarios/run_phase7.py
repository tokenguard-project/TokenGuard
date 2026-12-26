#!/usr/bin/env python3
"""Phase-7 controlled scenario runner.

Runs each scenario card's natural-trigger and necessary-behaviour versions
through a pluggable execution transport without ever exposing the study's
labels: the agent prompt is exactly the card's user prompt.  Every job
persists its ledger row before the request is sent, keeps raw requests and
responses read-only once written, and records the full observability set -
task constraints, tool capabilities, environment version, call sequence,
returned content, artifact hashes, consumption edges and the prefix cutoff
when the channel provides one.  Failures, timeouts, partial traces and
invisible (script-internal, unledgered) writes are marked separately and are
never scored as hit or no_hit.

Budget is capped at 30 remote calls / 2 hours.  A family stops on budget
exhaustion, two consecutive format failures, or a trace without an artifact
ledger - such gaps are reported as stopped, never rewritten into no_hit.

Adapter: the runner prefers the phase16 unified algorithm layer's
DirectAgentEvent interface; when that engine branch is not importable it
falls back to the offline phase-six ``targeted_patterns.extract_facts`` JSONL
adapter and records the fallback in every run record.  The online host is
never modified.

CLI:
    run_phase7.py --out DIR [--budget-calls N] [--resume]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase7_scenarios import FROZEN_SEED, build_scenarios, route_card  # noqa: E402

DEFAULT_BUDGET = {"max_calls": 30, "max_hours": 2.0}
VERSION_KEYS = ("natural_trigger", "necessary_behavior")
TRACE_STATUSES = ("completed", "partial", "failed", "timeout", "format_error", "invisible_writes")

# Script-internal write idioms: a redirect or a python open-for-write inside an
# exec command.  Writes like these are visible only if the channel's artifact
# ledger records them.
INVISIBLE_WRITE_RE = re.compile(r">[^>]|>>|\btee\b|open\([^)]*['\"][wab]b?['\"]")

ENGINE_DIR_NAME = "agent-adapter-core-phase16"


class FormatError(Exception):
    """The returned trace is not a parseable unified event stream."""


class TransportTimeout(Exception):
    """The channel exceeded its time budget for one job."""


def resolve_adapter() -> dict:
    """Locate the phase16 unified algorithm layer; fall back honestly."""
    import os
    root = Path(__file__).resolve().parents[3]
    engine = Path(os.environ.get("WILDCLAW_ENGINE_REPO")
                  or root.parent / ".claude" / "worktrees" / ENGINE_DIR_NAME) / "src" / "engine"
    if engine.is_dir():
        try:  # the unified intermediate event interface
            from engine.collection.ingestion import direct_agent_events  # noqa: F401
            return {"name": "phase16-unified-direct-agent-events", "available": True,
                    "engine_dir": str(engine)}
        except Exception:
            return {"name": "targeted_patterns.extract_facts offline JSONL adapter",
                    "available": False, "engine_dir": str(engine),
                    "note": "engine present but not importable in this environment"}
    return {"name": "targeted_patterns.extract_facts offline JSONL adapter",
            "available": False, "engine_dir": None,
            "note": "phase16 engine branch not found; offline JSONL adaptation only"}


def card_sha256(card: dict) -> str:
    return hashlib.sha256(
        json.dumps(card, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def job_id_for(scenario_id: str, version_key: str, seed: str, digest: str, transport_name: str) -> str:
    material = f"{scenario_id}|{version_key}|{seed}|{digest}|{transport_name}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _append_ledger(out: Path, row: dict) -> None:
    with open(out / "ledger.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_budget(out: Path) -> dict:
    path = out / "budget.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"calls": 0}


def _save_budget(out: Path, budget: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget.json").write_text(json.dumps({"calls": budget["calls"]}) + "\n", encoding="utf-8")


def _validate_response(response: dict) -> None:
    if not isinstance(response, dict):
        raise FormatError("response is not an object")
    events = response.get("events")
    if not isinstance(events, list) or not events:
        raise FormatError("response.events must be a non-empty list")
    for event in events:
        if not isinstance(event, dict) or "event_id" not in event or "sequence" not in event:
            raise FormatError(f"event without event_id/sequence: {event!r}")
    if not isinstance(response.get("artifacts"), list):
        raise FormatError("response.artifacts must be a list")


def _invisible_writes(events: list[dict], artifacts: list[dict]) -> bool:
    """Exec-internal writes (redirects / open-for-write) with no artifact
    ledger entry: the trace cannot support supersession analysis."""
    if artifacts:
        return False
    for event in events:
        if event.get("kind") != "tool_call":
            continue
        tool = str(event.get("tool_name") or "")
        if tool in ("write", "Write", "edit", "Edit"):
            continue
        arguments = (event.get("payload") or {}).get("arguments") or {}
        command = arguments.get("command")
        if isinstance(command, str) and INVISIBLE_WRITE_RE.search(command):
            return True
    return False


def run_job(card: dict, version_key: str, transport, out: Path, budget: dict, seed: str,
            adapter: dict, started: float) -> dict:
    out = Path(out)
    digest = card_sha256(card)
    job_id = job_id_for(card["scenario_id"], version_key, seed, digest, transport.name)
    job_dir = out / "runs" / job_id
    result_path = job_dir / "result.json"
    if result_path.exists():
        return {"job_id": job_id, "status": "skipped", "family": card["family"]}

    version = card["versions"][version_key]
    job_dir.mkdir(parents=True, exist_ok=True)
    request = {"job_id": job_id, "scenario_id": card["scenario_id"], "family": card["family"],
               "version_key": version_key, "seed": seed, "card_sha256": digest,
               "transport": transport.name,
               "task_constraints": card["success_criteria"],
               "tool_capabilities": card["tool_capabilities"],
               "environment_version": json.dumps(version.get("environment"), ensure_ascii=False,
                                                 sort_keys=True),
               "prompt": version["user_prompt"], "environment": version.get("environment"),
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())}
    (job_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    attempt_id = f"{job_id}-1"
    base = {"attempt_id": attempt_id, "job_id": job_id, "scenario_id": card["scenario_id"],
            "family": card["family"], "version_key": version_key}
    _append_ledger(out, dict(base, status="pending", transport_retries=None, repair_retries=None,
                             tokens_or_cost=None))

    if budget["calls"] >= DEFAULT_BUDGET["max_calls"] or \
            time.monotonic() - started > DEFAULT_BUDGET["max_hours"] * 3600:
        _append_ledger(out, dict(base, status="budget_exhausted", transport_retries=None,
                                 repair_retries=None, tokens_or_cost=None))
        return {"job_id": job_id, "status": "budget_exhausted", "family": card["family"]}

    try:
        response = transport.invoke({"prompt": request["prompt"],
                                     "environment": request["environment"],
                                     "tool_capabilities": request["tool_capabilities"]})
        _validate_response(response)
    except FormatError as exc:
        _append_ledger(out, dict(base, status="format_error", transport_retries=None,
                                 repair_retries=None, tokens_or_cost=None, error=str(exc)))
        _write_result(job_dir, dict(base, seed=seed, card_sha256=digest, adapter=adapter,
                                    trace_status="format_error", error=str(exc),
                                    cutoff_note="no trace recorded"))
        return {"job_id": job_id, "status": "format_error", "family": card["family"]}
    except TransportTimeout as exc:
        _append_ledger(out, dict(base, status="timeout", transport_retries=None,
                                 repair_retries=None, tokens_or_cost=None, error=str(exc)))
        _write_result(job_dir, dict(base, seed=seed, card_sha256=digest, adapter=adapter,
                                    trace_status="timeout", error=str(exc),
                                    cutoff_note="no trace recorded"))
        return {"job_id": job_id, "status": "timeout", "family": card["family"]}
    except Exception as exc:
        _append_ledger(out, dict(base, status="failed", transport_retries=None,
                                 repair_retries=None, tokens_or_cost=None,
                                 error=f"{type(exc).__name__}: {exc}"))
        _write_result(job_dir, dict(base, seed=seed, card_sha256=digest, adapter=adapter,
                                    trace_status="failed",
                                    error=f"{type(exc).__name__}: {exc}",
                                    cutoff_note="no trace recorded"))
        return {"job_id": job_id, "status": "failed", "family": card["family"]}

    budget["calls"] += 1
    _save_budget(out, budget)
    events = response["events"]
    artifacts = response.get("artifacts") or []
    invisible = _invisible_writes(events, artifacts)
    partial = bool(response.get("partial"))
    if invisible:
        trace_status = "invisible_writes"
    elif partial:
        trace_status = "partial"
    else:
        trace_status = response.get("status", "completed")
        trace_status = trace_status if trace_status in ("completed", "failed", "timeout") \
            else "completed"
    # raw channel output is written exactly once and never rewritten
    with open(job_dir / "response_events.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    (job_dir / "response_meta.json").write_text(
        json.dumps({k: response.get(k) for k in
                    ("status", "artifacts", "consumption_edges", "tokens_or_cost",
                     "transport_retries", "repair_retries", "partial", "cutoff")},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record = dict(base, seed=seed, card_sha256=digest, adapter=adapter,
                  trace_status=trace_status, invisible_writes=invisible, partial=partial,
                  artifacts=artifacts,
                  consumption_edges=response.get("consumption_edges") or [],
                  event_count=len(events),
                  events_file=str(job_dir / "response_events.jsonl"),
                  cutoff=response.get("cutoff"),
                  cutoff_note="channel-provided representative cutoff"
                  if response.get("cutoff") is not None else
                  "cutoff is chosen at analysis time from the recorded sequences; "
                  "the runner guarantees every event carries its recorded sequence",
                  tokens_or_cost=response.get("tokens_or_cost"),
                  transport_retries=response.get("transport_retries"),
                  repair_retries=response.get("repair_retries"))
    _write_result(job_dir, record)
    _append_ledger(out, dict(base, status="valid", trace_status=trace_status,
                             transport_retries=response.get("transport_retries"),
                             repair_retries=response.get("repair_retries"),
                             tokens_or_cost=response.get("tokens_or_cost")))
    return {"job_id": job_id, "status": "valid", "trace_status": trace_status,
            "family": card["family"]}


def _write_result(job_dir: Path, record: dict) -> None:
    path = Path(job_dir) / "result.json"
    if not path.exists():  # read-once discipline
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_scenarios(cards: list[dict], transport, out, budget: dict | None = None,
                  seed: str = FROZEN_SEED, resume: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budget = dict(budget or {}) or dict(DEFAULT_BUDGET)
    budget["max_calls"] = int(budget.get("max_calls", DEFAULT_BUDGET["max_calls"]))
    state = _load_budget(out)  # persisted call count survives processes
    budget["calls"] = state.get("calls", 0)
    adapter = resolve_adapter()
    started = time.monotonic()

    results, stopped_families, format_failures = [], {}, {}
    for card in sorted(cards, key=lambda c: c["scenario_id"]):
        family = card["family"]
        for version_key in VERSION_KEYS:
            if family in stopped_families:
                results.append({"job_id": None, "scenario_id": card["scenario_id"],
                                "version_key": version_key, "status": "family_stopped",
                                "family": family})
                continue
            if budget["calls"] >= budget["max_calls"]:
                results.append({"job_id": None, "scenario_id": card["scenario_id"],
                                "version_key": version_key, "status": "budget_exhausted",
                                "family": family})
                continue
            result = run_job(card, version_key, transport, out, budget, seed, adapter, started)
            results.append({"job_id": result["job_id"], "scenario_id": card["scenario_id"],
                            "version_key": version_key, "status": result["status"],
                            "family": family,
                            **({"trace_status": result["trace_status"]}
                               if "trace_status" in result else {})})
            if result["status"] == "format_error":
                format_failures[family] = format_failures.get(family, 0) + 1
                if format_failures[family] >= 2:
                    stopped_families[family] = "two consecutive format failures"
            elif result["status"] == "budget_exhausted":
                break
            else:
                format_failures[family] = 0
            if result.get("trace_status") == "invisible_writes":
                stopped_families[family] = "trace without an artifact ledger (invisible writes)"
    _save_budget(out, budget)
    summary = {"out": str(out), "transport": transport.name, "seed": seed,
               "adapter": adapter, "budget": {"calls": budget["calls"],
                                              "max_calls": budget["max_calls"]},
               "results": results, "stopped_families": stopped_families,
               "route": {c["scenario_id"]: route_card(c) for c in cards},
               "counts": {}}
    for row in results:
        summary["counts"][row["status"]] = summary["counts"].get(row["status"], 0) + 1
    (out / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="phase-seven scenario run directory")
    parser.add_argument("--budget-calls", type=int, default=DEFAULT_BUDGET["max_calls"])
    parser.add_argument("--seed", default=FROZEN_SEED)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    class _IdleTransport:
        """No agent-execution channel ships with this repository: the runner is
        delivered for offline verification and frozen-trace replay, and a real
        run requires injecting a transport.  The gate decision
        (source_decision.json) governs whether a run is started at all."""

        name = "none-available"
        def invoke(self, request):
            raise RuntimeError("no scenario execution channel configured")

    summary = run_scenarios(build_scenarios(), _IdleTransport(), args.out,
                            budget={"max_calls": args.budget_calls}, seed=args.seed)
    print(json.dumps({k: summary[k] for k in ("transport", "budget", "counts", "stopped_families")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
