#!/usr/bin/env python3
"""Phase-5 targeted discovery and neighbour comparison over the frozen bundle.

Discovery reuses run.py unchanged (transport, budget, ledger, quote gates) and
only swaps the protocol: the discover prompt carries the parent-class work
definitions and the C/F/B exploration questions, never the old small-class
list, detector hits or prior verdicts, and no structural pre-filter decides
which runs are read. Compare is a separate ``p5compare`` job kind with its own
validator: it must review every lead, write differences before considering
merges, and cannot merge on parent-class membership alone because ``alias_of``
must name a concrete small class. Leads stay in the cards with one supporting
trace and no graph rule; a compare disposition only annotates them. The
compare job loop mirrors runner.run_job with the p5compare validator and a
repair that may not add leads; transport, budget and ledger calls are run.py's
own functions.

CLI (P1/P5 are path argument values, not fixed file names):
    targeted_review.py --data P1 --out P5 --discover [--limit-tasks N] [--resume] [--dry-run]
    targeted_review.py --data P1 --out P5 --compare [--resume] [--dry-run]
    targeted_review.py --data P1 --out P5 --cards
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence  # noqa: E402
import run as runner  # noqa: E402
import phase7_inventory as inventory  # noqa: E402

PROTOCOL_PATH = Path(__file__).with_name("targeted_protocol.md")
DEFINITION_VERSION = "p5-v0"
PARENT_CLASSES = {"A", "B", "C", "D", "E", "F", "unmapped"}
OLD_TYPE_IDS = ({f"A.{i}" for i in range(1, 5)} | {f"B.{i}" for i in range(1, 4)}
                | {f"C.{i}" for i in range(1, 3)} | {f"D.{i}" for i in range(1, 4)}
                | {f"E.{i}" for i in range(1, 12)} | {f"F.{i}" for i in range(1, 3)})
DISPOSITIONS = {"lead", "specialization_candidate", "alias", "unresolved"}
_SCHEMA_SECTIONS = (("discover", "### 4.1 "), ("p5compare", "### 4.2 "), ("refine", "### 4.3 "),
                    ("p6verify", "### 4.5 "), ("p7verify", "### 4.6 "))


def load_config(path: str | None) -> dict:
    """run.py's channel defaults with this phase's budget: 100 calls / 4 hours."""
    config = dict(runner.DEFAULT_CONFIG)
    config.update({"max_calls": 100, "max_hours": 4.0})
    if path:
        config.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return config


def _section(text: str, heading_prefix: str) -> str:
    out, level, active = [], None, False
    for line in text.split("\n"):
        if not active and line.startswith(heading_prefix):
            active, level = True, len(line) - len(line.lstrip("#"))
            continue
        if active and line.startswith("#") and (len(line) - len(line.lstrip("#"))) <= level:
            break
        if active:
            out.append(line)
    return "\n".join(out).strip()


def _json_block(section: str) -> str:
    match = re.search(r"```json\n(.*?)\n```", section, re.S)
    return match.group(1) if match else ""


def load_protocol(path=PROTOCOL_PATH) -> dict:
    """evidence.load_protocol plus this protocol's schemas and compare inputs."""
    proto = evidence.load_protocol(path)
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    schemas = {}
    for name, prefix in _SCHEMA_SECTIONS:
        block = _json_block(_section(raw, prefix))
        if block:
            schemas[name] = block
    proto["schemas"] = schemas
    proto["small_classes"] = _section(raw, "## 5. ")
    proto["wide_seed"] = _section(raw, "## 6. ")
    proto["verify_questions"] = _section(raw, "## 9. ")
    proto["p7_questions"] = _section(raw, "## 10. ")
    return proto


# --- discover ------------------------------------------------------------------------------


def discover_specs(data, limit_tasks: int | None = None) -> list[dict]:
    """Every exported allowlist run gets a discovery job; nothing else gates it."""
    return runner.build_discover_specs(data, limit_tasks)


def build_discover_job(spec: dict, data, config: dict, protocol: dict) -> dict:
    return runner.build_job(spec, data, config, protocol)


def _card(out, job_id: str) -> dict | None:
    path = Path(out) / "jobs" / job_id / "card.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_discovery_index(out, specs: list[dict], results: list[dict]) -> list[dict]:
    """One processing row per run: candidates / no_candidates / failed, with
    budget-shortfall kept visible as not_processed (partial, never 'nothing found')."""
    by_run: dict[str, dict] = {}
    for row in results:
        by_run.setdefault(row.get("run_id"), row)
    rows = []
    for spec in specs:
        result = by_run.get(spec["run_id"], {})
        status = result.get("status", "unprocessed")
        row = {"run_id": spec["run_id"], "task_id": spec.get("task_id"), "model": spec.get("model"),
               "job_id": result.get("job_id"), "status": status}
        card = _card(out, result["job_id"]) if result.get("job_id") else None
        if card is not None:
            candidates = card["response"].get("candidates") or []
            row.update(outcome="candidates" if candidates else "no_candidates",
                       candidate_count=len(candidates),
                       no_candidate_reason=card["response"].get("no_candidate_reason"))
        elif status == "budget_exhausted":
            row.update(outcome="not_processed", candidate_count=None, no_candidate_reason=None)
        else:
            row.update(outcome="failed", candidate_count=None, no_candidate_reason=None)
        rows.append(row)
    with open(Path(out) / "discovery_runs.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def run_discover(data, out, config: dict, protocol: dict, limit_tasks: int | None = None,
                 resume: bool = False, transport=None) -> dict:
    specs = runner.build_discover_specs(data, limit_tasks)
    summary = runner.run_jobs(specs, data, out, config, protocol, transport=transport, resume=resume)
    summary["discovery_index"] = write_discovery_index(out, specs, summary["results"])
    return summary


# --- compare ------------------------------------------------------------------------------


def load_cards(out, kind: str) -> list[dict]:
    jobs = Path(out) / "jobs"
    cards = []
    if not jobs.exists():
        return cards
    for path in sorted(jobs.glob("*/card.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        if card.get("kind") == kind and card.get("status") == "valid":
            cards.append(card)
    return cards


def _render_lead(candidate: dict) -> str:
    quotes = "\n".join(f"  - 引文 {q.get('event_id')} {q.get('json_pointer')}：「{q.get('quote')}」"
                       for q in candidate.get("evidence") or [])
    return (f"### lead_id: {candidate.get('candidate_id')}\n"
            f"- 浪费：{candidate.get('waste')}\n"
            f"- 替代：{candidate.get('alternative')}\n"
            f"- 任务不受损：{candidate.get('task_preservation')}\n"
            f"- 机制（发现者原话）：{candidate.get('mechanism')}\n"
            f"- 成员事件：{', '.join(candidate.get('member_event_ids') or [])}\n"
            f"- unknowns：{'；'.join(candidate.get('unknowns') or []) or '（无）'}\n{quotes}")


def build_compare_specs(out) -> list[dict]:
    """One compare job per run that produced leads; runs without candidates and
    failed runs are simply absent, their state lives in discovery_runs.jsonl."""
    specs = []
    for card in load_cards(out, "discover"):
        candidates = card["response"].get("candidates") or []
        if not candidates:
            continue
        specs.append({"kind": "p5compare", "run_id": card["run_id"], "task_id": card.get("task_id"),
                      "lead_ids": [c["candidate_id"] for c in candidates],
                      "input": {"LEADS": "\n\n".join(_render_lead(c) for c in candidates)}})
    specs.sort(key=lambda s: s["run_id"])
    return specs


def build_compare_job(spec: dict, config: dict, protocol: dict) -> dict:
    messages = [{"role": "system", "content": protocol["templates"]["system"]},
                {"role": "user", "content": evidence.build_prompt(
                    "p5compare", protocol, RUN_ID=spec["run_id"], LEADS=spec["input"]["LEADS"],
                    SMALL_CLASSES=protocol["small_classes"], WIDE_SEED=protocol["wide_seed"])}]
    body = {"model": config["model"], "temperature": config["temperature"], "max_tokens": config["max_tokens"],
            "response_format": {"type": "json_object"}, "messages": messages}
    input_hash = evidence.content_sha256({"run_id": spec["run_id"], "LEADS": spec["input"]["LEADS"]})
    prompt_chars = len(messages[0]["content"]) + len(messages[1]["content"])
    return {"kind": "p5compare", "run_id": spec["run_id"], "task_id": spec.get("task_id"),
            "job_id": runner.job_id_for("p5compare", input_hash, protocol["hash"], config),
            "input_hash": input_hash, "messages": messages, "body": body,
            "prompt_chars": prompt_chars,
            "estimated_tokens": evidence.estimate_tokens(runner.prompt_text(messages), config.get("chars_per_token", 2.5)),
            "context": {"run_id": spec["run_id"], "lead_ids": list(spec["lead_ids"])}}


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def validate_p5compare(obj, context: dict) -> list[str]:
    """Every lead reviewed exactly once, differences written for every named
    neighbour, and a merge needs a concrete small class - a bare parent letter
    is rejected so parent-class membership alone can never merge a lead."""
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    errors = []
    if obj.get("run_id") != context.get("run_id"):
        errors.append(f"run_id {obj.get('run_id')!r} != requested {context.get('run_id')!r}")
    lead_ids = set(context.get("lead_ids", []))
    reviews = obj.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        errors.append("reviews must be a non-empty list")
        reviews = []
    seen = set()
    for review in reviews:
        if not isinstance(review, dict):
            errors.append("review is not an object")
            continue
        lead = review.get("lead_id")
        if lead not in lead_ids:
            errors.append(f"unknown lead_id {lead!r}")
            continue
        if lead in seen:
            errors.append(f"lead {lead!r} reviewed more than once")
        seen.add(lead)
        if review.get("parent_class") not in PARENT_CLASSES:
            errors.append(f"lead {lead!r}: parent_class must be one of {sorted(PARENT_CLASSES)}")
        neighbours = review.get("neighbours")
        if not isinstance(neighbours, list) or not neighbours:
            errors.append(f"lead {lead!r}: neighbours must be a non-empty list")
            neighbours = []
        neighbour_ids = set()
        for neighbour in neighbours:
            if not isinstance(neighbour, dict):
                errors.append(f"lead {lead!r}: neighbour is not an object")
                continue
            type_id = neighbour.get("type_id")
            if type_id not in OLD_TYPE_IDS:
                errors.append(f"lead {lead!r}: neighbour type_id {type_id!r} is not a known old small class")
            neighbour_ids.add(type_id)
            for key in ("shared", "difference"):
                if not _is_nonempty_str(neighbour.get(key)):
                    errors.append(f"lead {lead!r}: neighbour {type_id!r} needs a non-empty {key}")
        for key in ("concretization_directions", "counterexample_questions"):
            if not isinstance(review.get(key), list):
                errors.append(f"lead {lead!r}: {key} must be a list")
        disposition = review.get("disposition")
        if disposition not in DISPOSITIONS:
            errors.append(f"lead {lead!r}: disposition must be one of {sorted(DISPOSITIONS)}")
        if not _is_nonempty_str(review.get("disposition_reason")):
            errors.append(f"lead {lead!r}: disposition_reason is required; merge and keep decisions are archived alike")
        alias_of = review.get("alias_of")
        if disposition == "alias":
            if alias_of not in OLD_TYPE_IDS:
                errors.append(f"lead {lead!r}: alias_of {alias_of!r} must name a concrete old small class; "
                              f"parent-class membership alone cannot merge a lead")
            elif alias_of not in neighbour_ids:
                errors.append(f"lead {lead!r}: alias_of {alias_of!r} must appear in neighbours")
        elif alias_of is not None:
            errors.append(f"lead {lead!r}: alias_of must be null unless disposition is alias")
    missing = lead_ids - seen
    if missing:
        errors.append(f"leads never reviewed: {sorted(m for m in missing if m)}")
    return errors


def _review_lead_ids(parsed) -> set:
    if not isinstance(parsed, dict):
        return set()
    return {r.get("lead_id") for r in parsed.get("reviews") or [] if isinstance(r, dict)}


def _repair_no_new_reviews(original_ids: set, repaired, errors: list[str]) -> None:
    added = _review_lead_ids(repaired) - set(original_ids or ())
    if added:
        errors.append(f"repair introduced new leads: {sorted(a for a in added if a)}")


def _run_job(job: dict, config: dict, protocol: dict, out: Path, transport, budget: dict,
             validate_fn, repair_guard) -> dict:
    """One logical remote job: request on disk first, raw responses kept, ledger
    rows written per phase, bounded transport retries and at most one repair
    that ``repair_guard`` keeps from introducing new content. Shared by the
    compare and refine job kinds; transport, budget and ledger calls are
    run.py's own functions."""
    out = Path(out)
    job_dir = out / "jobs" / job["job_id"]
    if (job_dir / "card.json").exists():
        return {"job_id": job["job_id"], "status": "skipped"}
    job_dir.mkdir(parents=True, exist_ok=True)
    base = {"job_id": job["job_id"], "kind": job["kind"], "run_id": job.get("run_id"),
            "protocol_hash": protocol["hash"], **job.get("card_extra", {})}
    prompt = runner.prompt_text(job["messages"])
    try:
        estimated = evidence.check_context(prompt, config)
    except evidence.ContextOverflow as exc:
        runner._append_ledger(out, dict(base, status="context_overflow", attempts=0,
                                        estimated_tokens=exc.estimated_tokens, error=str(exc)))
        return {"job_id": job["job_id"], "status": "context_overflow"}
    if not runner.budget_remaining(config, budget):
        runner._append_ledger(out, dict(base, status="budget_exhausted", attempts=0, estimated_tokens=estimated))
        return {"job_id": job["job_id"], "status": "budget_exhausted"}
    (job_dir / "request.json").write_text(
        json.dumps(dict(base, input_hash=job["input_hash"], body=job["body"], prompt_chars=job["prompt_chars"],
                        estimated_tokens=estimated, created_at=runner._now()), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    phases = [("initial", job["body"], job["context"])]
    original_state = None
    response_index = 0
    while phases:
        phase, body, context = phases.pop(0)
        context = dict(context, job_id=job["job_id"])
        try:
            call = runner.invoke(body, config, transport)
        except runner.InvokeError as exc:
            budget["calls"] += len(exc.records)
            runner.save_budget(out, budget)
            for record in exc.records:
                response_index += 1
                (job_dir / f"failure-{response_index}.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            truncated = bool(exc.records) and all(r.get("kind") == "truncated" for r in exc.records)
            status = "truncated" if truncated else "transport_error"
            runner._append_ledger(out, dict(base, phase=phase, status=status, attempts=len(exc.records),
                                            http_failures=exc.records, estimated_tokens=estimated,
                                            error=f"{len(exc.records)} attempts failed ({status})"))
            return {"job_id": job["job_id"], "status": status}
        budget["calls"] += call["attempts"]
        budget["elapsed_s"] += call["latency_ms"] / 1000.0
        runner.save_budget(out, budget)
        for record in call.get("failures") or []:
            response_index += 1
            (job_dir / f"failure-{response_index}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        response_index += 1
        (job_dir / f"response-{response_index}.json").write_text(
            json.dumps(call["raw"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            parsed = json.loads(call["content"])
        except ValueError:
            parsed, errors = None, ["response content is not a JSON object"]
        else:
            errors = validate_fn(parsed, context)
        if not errors and phase == "repair":
            repair_guard(original_state, parsed, errors)
        row = dict(base, phase=phase, attempts=call["attempts"], model_identity=call["model_identity"],
                   usage=call["usage"], latency_ms=call["latency_ms"], estimated_tokens=estimated,
                   request_hash=evidence.content_sha256(body))
        if errors:
            row.update(status="invalid", errors=errors[:20])
            runner._append_ledger(out, row)
            if phase == "initial" and int(config.get("repair_attempts", 1)) > 0:
                original_state = job["state_fn"](parsed)
                repair_messages = [{"role": "system", "content": protocol["templates"]["system"]},
                                   {"role": "user", "content": evidence.build_prompt(
                                       "repair", protocol,
                                       ORIGINAL_REQUEST=body["messages"][1]["content"],
                                       INVALID_RESPONSE=call["content"],
                                       VALIDATION_ERRORS="\n".join(f"- {e}" for e in errors[:20]))}]
                phases.append(("repair", dict(job["body"], messages=repair_messages), job["context"]))
                continue
            return {"job_id": job["job_id"], "status": "invalid", "errors": errors}
        row.update(status="valid", errors=[])
        runner._append_ledger(out, row)
        card = {"job_id": job["job_id"], "kind": job["kind"], "run_id": job.get("run_id"),
                "task_id": job.get("task_id"), "status": "valid", "response": parsed,
                **job.get("card_extra", {}),
                "audit": {"protocol_hash": protocol["hash"], "input_hash": job["input_hash"],
                          "request_hash": evidence.content_sha256(body), "model_identity": call["model_identity"],
                          "usage": call["usage"], "attempts": call["attempts"], "latency_ms": call["latency_ms"],
                          "prompt_chars": job["prompt_chars"], "estimated_tokens": estimated,
                          "model_config_hash": runner.model_config_hash(config), "phase": phase}}
        (job_dir / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"job_id": job["job_id"], "status": "valid"}
    return {"job_id": job["job_id"], "status": "invalid"}


def _run_batch(specs: list[dict], out, config: dict, protocol: dict, transport, build_fn,
               validate_fn, state_fn, guard_fn) -> dict:
    """Shared batch loop for compare and refine: no directory-level guard
    (discover and compare share one output dir and ledger, and a rerun without
    --resume is harmless because valid jobs are skipped by their card)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budget = runner.load_budget(out)
    results, counts, remaining = [], {}, []
    exhausted = False
    for spec in specs:
        if exhausted:
            remaining.append(spec)
            continue
        job = build_fn(spec, config, protocol)
        job["state_fn"] = state_fn
        if (out / "jobs" / job["job_id"] / "card.json").exists():
            counts["skipped"] = counts.get("skipped", 0) + 1
            results.append({"job_id": job["job_id"], "run_id": job.get("run_id"), "status": "skipped"})
            continue
        result = _run_job(job, config, protocol, out, transport, budget, validate_fn, guard_fn)
        counts[result["status"]] = counts.get(result["status"], 0) + 1
        results.append({"job_id": job["job_id"], "run_id": job.get("run_id"), "status": result["status"]})
        if result["status"] == "budget_exhausted":
            exhausted = True
            remaining.append(spec)
    runner.save_budget(out, budget)
    return {"counts": counts, "results": results, "remaining": remaining,
            "budget": {"calls": budget["calls"], "elapsed_s": round(budget["elapsed_s"], 1)}}


def run_compare(specs: list[dict], out, config: dict, protocol: dict, resume: bool = False,
                transport=None) -> dict:
    return _run_batch(specs, out, config, protocol, transport,
                      build_fn=build_compare_job, validate_fn=validate_p5compare,
                      state_fn=_review_lead_ids, guard_fn=_repair_no_new_reviews)


# --- refine (definition narrowing) ----------------------------------------------------------

DIFFERENCE_KINDS = {"mechanism", "structure", "naming_only", "none"}
BOUNDARY_JUDGMENTS = {"lead_only", "neighbour_only", "both", "neither"}
RULE_FACT_SOURCES = {"error_message", "command_text", "tool_contract", "user_constraint", "event_text",
                     "llm_judgment"}
# Observed natural spellings for recorded-fact sources, normalised before the
# membership check.  Only recording-side categories are aliased: nothing maps
# to or from llm_judgment, so the needs_semantic_fact gate is not weakened.
RULE_FACT_SOURCE_ALIASES = {"tool_result": "event_text", "tool_call": "event_text",
                            "file_content": "event_text", "command": "command_text",
                            "error_text": "error_message", "user_message": "user_constraint"}
REFINE_DISPOSITIONS = {"specialization_candidate", "alias", "rejected", "unresolved"}
MAX_REVISIONS = 2
BATCH_SEED_MARKERS = ("共享前提", "批")


def _cluster_key(review: dict) -> str:
    """Refine clusters by parent class; C leads whose compare round pointed at
    the batch/shared-prerequisite seed form the first-priority cluster."""
    parent = review.get("parent_class") if review.get("parent_class") in PARENT_CLASSES else "unmapped"
    text = json.dumps(review.get("concretization_directions") or [], ensure_ascii=False) + \
        json.dumps(review.get("counterexample_questions") or [], ensure_ascii=False) + \
        json.dumps(review.get("disposition_reason") or "", ensure_ascii=False)
    if parent == "C" and any(marker in text for marker in BATCH_SEED_MARKERS):
        return "C-batch"
    return parent


def _refine_reviews(out) -> dict:
    reviews = {}
    for card in load_cards(out, "p5compare"):
        for review in card["response"].get("reviews") or []:
            if isinstance(review, dict) and review.get("lead_id") \
                    and review.get("disposition") in ("lead", "specialization_candidate"):
                reviews[review["lead_id"]] = review
    return reviews


def build_refine_specs(out, config: dict | None = None) -> list[dict]:
    """One refine job per lead cluster (by parent class, batch seed first), each
    carrying its next revision number; a cluster that already has
    MAX_REVISIONS valid refine cards is left alone (修订上限，不做多轮投票)."""
    reviews = _refine_reviews(out)
    lead_source = {}
    for card in load_cards(out, "discover"):
        for candidate in card["response"].get("candidates") or []:
            lead_source[candidate["candidate_id"]] = card
    clusters: dict[str, list[str]] = {}
    for lead_id in sorted(reviews):
        clusters.setdefault(_cluster_key(reviews[lead_id]), []).append(lead_id)
    existing: dict[str, int] = {}
    for card in load_cards(out, "refine"):
        cid = card.get("cluster_id")
        if cid:
            existing[cid] = existing.get(cid, 0) + 1
    order = sorted(clusters, key=lambda c: (REFINE_PRIORITY.index(c) if c in REFINE_PRIORITY else 99, c))
    specs = []
    for cluster in order:
        revision = existing.get(f"p5refine:{cluster}", 0) + 1
        if revision > MAX_REVISIONS:
            continue
        lead_ids = clusters[cluster]
        leads_text = []
        for lead_id in lead_ids:
            card = lead_source.get(lead_id, {})
            candidate = next((c for c in card.get("response", {}).get("candidates") or []
                              if c.get("candidate_id") == lead_id), {})
            review = reviews[lead_id]
            leads_text.append(_render_lead(candidate) +
                              f"\n- 来源运行：{card.get('run_id') or candidate.get('run_id')}（task {card.get('task_id')}）\n"
                              f"- 对比轮复核：parent_class={review.get('parent_class')}；"
                              f"neighbours={json.dumps(review.get('neighbours') or [], ensure_ascii=False)}；"
                              f"可具体化方向={json.dumps(review.get('concretization_directions') or [], ensure_ascii=False)}；"
                              f"反例问题={json.dumps(review.get('counterexample_questions') or [], ensure_ascii=False)}；"
                              f"对比轮理由：{review.get('disposition_reason')}")
        refine_id = f"p5refine:{cluster}-r{revision}"
        specs.append({"kind": "refine", "cluster_id": f"p5refine:{cluster}", "revision": revision,
                      "refine_id": refine_id, "lead_ids": lead_ids,
                      "input": {"REFINE_ID": refine_id, "LEADS": "\n\n".join(leads_text)}})
    return specs


REFINE_PRIORITY = ("C-batch", "C", "F", "B", "A", "E", "D", "unmapped")


def build_refine_job(spec: dict, config: dict, protocol: dict) -> dict:
    messages = [{"role": "system", "content": protocol["templates"]["system"]},
                {"role": "user", "content": evidence.build_prompt(
                    "refine", protocol, REFINE_ID=spec["input"]["REFINE_ID"], LEADS=spec["input"]["LEADS"])}]
    body = {"model": config["model"], "temperature": config["temperature"], "max_tokens": config["max_tokens"],
            "response_format": {"type": "json_object"}, "messages": messages}
    input_hash = evidence.content_sha256({k: spec["input"][k] for k in ("REFINE_ID", "LEADS")})
    prompt_chars = len(messages[0]["content"]) + len(messages[1]["content"])
    return {"kind": "refine", "run_id": None, "task_id": None,
            "job_id": runner.job_id_for("refine", input_hash, protocol["hash"], config),
            "input_hash": input_hash, "messages": messages, "body": body,
            "prompt_chars": prompt_chars,
            "estimated_tokens": evidence.estimate_tokens(runner.prompt_text(messages), config.get("chars_per_token", 2.5)),
            "card_extra": {"cluster_id": spec["cluster_id"], "revision": spec["revision"],
                           "refine_id": spec["refine_id"]},
            "context": {"refine_id": spec["refine_id"], "cluster_id": spec["cluster_id"],
                        "revision": spec["revision"], "lead_ids": list(spec["lead_ids"])}}


def validate_refine(obj, context: dict) -> list[str]:
    """Narrowed definition contract: kept-necessary vs avoidable-remaining split,
    a boundary example judged differently from a neighbour, concrete rule-fact
    sources (LLM facts force needs_semantic_fact), real vs constructed cases
    separated, and naming-only differences may not pass as a specialization."""
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    errors = []
    if obj.get("refine_id") != context.get("refine_id"):
        errors.append(f"refine_id {obj.get('refine_id')!r} != requested {context.get('refine_id')!r}")
    lead_ids = set(context.get("lead_ids", []))
    covered = obj.get("covered_lead_ids")
    separate = obj.get("separate_lead_ids")
    if not isinstance(covered, list):
        errors.append("covered_lead_ids must be a list")
        covered = []
    if not isinstance(separate, list):
        errors.append("separate_lead_ids must be a list")
        separate = []
    for lid in covered + separate:
        if lid not in lead_ids:
            errors.append(f"unknown lead_id {lid!r}")
    if not covered:
        errors.append("covered_lead_ids must be non-empty")
    overlap = set(covered) & set(separate)
    if overlap:
        errors.append(f"leads both covered and separate: {sorted(overlap)}")
    uncovered = lead_ids - set(covered) - set(separate)
    if uncovered:
        errors.append(f"cluster leads never covered: {sorted(u for u in uncovered if u)}")
    definition = obj.get("definition")
    if not isinstance(definition, dict):
        errors.append("definition must be an object")
        definition = {}
    for key in ("name", "definition_text", "kept_necessary_parts", "avoidable_remaining", "alternative"):
        if not _is_nonempty_str(definition.get(key)):
            errors.append(f"definition.{key} must be a non-empty string")
    for key in ("inclusion_conditions", "exclusions"):
        if not isinstance(definition.get(key), list) or not definition.get(key):
            errors.append(f"definition.{key} must be a non-empty list")
    table = obj.get("neighbour_table")
    if not isinstance(table, list) or not table:
        errors.append("neighbour_table must be a non-empty list")
        table = []
    discriminating = 0
    naming_only_all = bool(table)
    for row in table:
        if not isinstance(row, dict):
            errors.append("neighbour_table row is not an object")
            continue
        type_id = row.get("type_id")
        if type_id not in OLD_TYPE_IDS:
            errors.append(f"neighbour type_id {type_id!r} is not a known old small class")
        for key in ("shared", "difference"):
            if not _is_nonempty_str(row.get(key)):
                errors.append(f"neighbour {type_id!r} needs a non-empty {key}")
        kind = row.get("difference_kind")
        if kind not in DIFFERENCE_KINDS:
            errors.append(f"neighbour {type_id!r}: difference_kind must be one of {sorted(DIFFERENCE_KINDS)}")
        else:
            naming_only_all = naming_only_all and kind == "naming_only"
        boundary = row.get("boundary_example")
        if not isinstance(boundary, dict):
            errors.append(f"neighbour {type_id!r}: boundary_example is required")
            continue
        if not _is_nonempty_str(boundary.get("description")) or not _is_nonempty_str(boundary.get("why")):
            errors.append(f"neighbour {type_id!r}: boundary_example needs description and why")
        judgment = boundary.get("judgment")
        if judgment not in BOUNDARY_JUDGMENTS:
            errors.append(f"neighbour {type_id!r}: boundary judgment must be one of {sorted(BOUNDARY_JUDGMENTS)}")
        elif judgment == "lead_only":
            discriminating += 1
    if not discriminating:
        errors.append("at least one boundary_example must be judged lead_only: the lead must differ "
                      "from its neighbouring small class on a concrete case")
    facts = obj.get("rule_facts")
    if not isinstance(facts, list):
        errors.append("rule_facts must be a list")
        facts = []
    semantic = False
    for fact in facts:
        if not isinstance(fact, dict):
            errors.append("rule_facts entry is not an object")
            continue
        source = fact.get("source")
        source = RULE_FACT_SOURCE_ALIASES.get(source, source)
        if source not in RULE_FACT_SOURCES:
            errors.append(f"rule_fact source {source!r} must be one of {sorted(RULE_FACT_SOURCES)}")
        if not _is_nonempty_str(fact.get("fact")):
            errors.append("rule_fact needs a non-empty fact")
        if source == "llm_judgment":
            semantic = True
        elif not _is_nonempty_str(fact.get("event_id")):
            errors.append("rule facts read from the recording need the event_id they were read from")
    for key in ("real_necessary_behaviors", "constructed_positives", "constructed_negatives"):
        if not isinstance(obj.get(key), list):
            errors.append(f"{key} must be a list")
    for item in obj.get("real_necessary_behaviors") or []:
        if not isinstance(item, dict):
            errors.append("real_necessary_behaviors entry is not an object")
            continue
        if not item.get("run_id") or not isinstance(item.get("event_ids"), list) or not item["event_ids"]:
            errors.append("real_necessary_behaviors need a real run_id and event_ids; "
                          "constructed cases belong to the constructed lists")
        for key in ("why_necessary", "what_it_excludes"):
            if not _is_nonempty_str(item.get(key)):
                errors.append(f"real_necessary_behaviors need a non-empty {key}")
    for key in ("constructed_positives", "constructed_negatives"):
        for item in obj.get(key) or []:
            if not isinstance(item, dict) or not _is_nonempty_str(item.get("description")):
                errors.append(f"{key} entries need a non-empty description")
    graph = obj.get("graph_assessment")
    if not isinstance(graph, dict):
        errors.append("graph_assessment must be an object")
        graph = {}
    for key in ("candidate_fields", "missing"):
        if not isinstance(graph.get(key), list):
            errors.append(f"graph_assessment.{key} must be a list")
    if not isinstance(graph.get("needs_semantic_fact"), bool):
        errors.append("graph_assessment.needs_semantic_fact must be a boolean")
    disposition = obj.get("disposition")
    if disposition not in REFINE_DISPOSITIONS:
        errors.append(f"disposition must be one of {sorted(REFINE_DISPOSITIONS)}")
    if not _is_nonempty_str(obj.get("disposition_reason")):
        errors.append("disposition_reason is required")
    if disposition == "specialization_candidate" and not graph.get("candidate_fields"):
        errors.append("specialization_candidate needs non-empty graph_assessment.candidate_fields: "
                      "a parent-class subcase is kept only with a graph boundary specific to it")
    if naming_only_all and disposition not in ("alias", "rejected"):
        errors.append("when every neighbouring difference is naming_only the disposition must be alias; "
                      "a renamed type is not a specialization")
    if semantic and graph.get("needs_semantic_fact") is not True:
        errors.append("a rule fact sourced from llm_judgment forces needs_semantic_fact=true; "
                      "LLM facts must not pass as graph facts")
    alias_of = obj.get("alias_of")
    if disposition == "alias":
        if alias_of not in OLD_TYPE_IDS:
            errors.append(f"alias_of {alias_of!r} must name a concrete old small class")
    elif alias_of is not None:
        errors.append("alias_of must be null unless disposition is alias")
    if not isinstance(obj.get("open_gaps"), list):
        errors.append("open_gaps must be a list")
    return errors


def _refine_coverage(parsed) -> set:
    if not isinstance(parsed, dict):
        return set()
    return set(parsed.get("covered_lead_ids") or []) | set(parsed.get("separate_lead_ids") or [])


def _repair_no_new_coverage(original: set, repaired, errors: list[str]) -> None:
    added = _refine_coverage(repaired) - set(original or ())
    if added:
        errors.append(f"repair introduced new leads: {sorted(a for a in added if a)}")


def run_refine(specs: list[dict], out, config: dict, protocol: dict, resume: bool = False,
               transport=None) -> dict:
    return _run_batch(specs, out, config, protocol, transport,
                      build_fn=build_refine_job, validate_fn=validate_refine,
                      state_fn=_refine_coverage, guard_fn=_repair_no_new_coverage)


def rank_candidates(out) -> list[dict]:
    """Priority list over refined clusters, sorted by definability and graph-field
    availability - never by instance count (support_count is descriptive)."""
    rows = []
    for card in load_cards(out, "refine"):
        resp = card["response"]
        definition = resp.get("definition") or {}
        graph = resp.get("graph_assessment") or {}
        table = resp.get("neighbour_table") or []
        definability = sum(1 for row in table if isinstance(row, dict)
                           and isinstance(row.get("boundary_example"), dict)
                           and row["boundary_example"].get("judgment") == "lead_only")
        if definition.get("exclusions"):
            definability += 1
        if len(table) >= 2:
            definability += 1
        graph_score = 0
        if graph.get("candidate_fields"):
            graph_score = 1
            if graph.get("needs_semantic_fact") is False:
                graph_score = 2
        covered = resp.get("covered_lead_ids") or []
        rows.append({"cluster_id": card.get("cluster_id"), "refine_id": card.get("refine_id"),
                     "name": definition.get("name"), "parent_class": definition.get("parent_class"),
                     "disposition": resp.get("disposition"), "alias_of": resp.get("alias_of"),
                     "definition_version": f"{DEFINITION_VERSION}-r{card.get('revision')}",
                     "definability_score": definability, "graph_score": graph_score,
                     "graph_status": "needs_semantic_fact" if graph.get("needs_semantic_fact") else "not_formalized",
                     "needs_semantic_fact": graph.get("needs_semantic_fact"),
                     "lead_ids": covered, "support_count": len(set(covered)),
                     "disposition_reason": resp.get("disposition_reason")})
    latest: dict[str, dict] = {}
    for row in rows:  # a cluster's newest valid revision supersedes its older ones
        kept = latest.get(row["cluster_id"])
        if kept is None or (row["refine_id"] or "") > (kept["refine_id"] or ""):
            latest[row["cluster_id"]] = row
    rows = sorted(latest.values(),
                  key=lambda r: (-(r["definability_score"] + r["graph_score"]), r["cluster_id"] or ""))
    return rows


def write_priority(out) -> Path:
    rows = rank_candidates(out)
    path = Path(out) / "candidate_priority.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# --- candidate cards ------------------------------------------------------------------------


def assemble_cards(out) -> list[dict]:
    """Every discovered lead becomes a card row. A single real trace is enough
    (support_count is descriptive, never a gate); leads without any graph rule
    and leads no compare job reached stay in as lead / not_formalized."""
    reviews = {}
    for card in load_cards(out, "p5compare"):
        for review in card["response"].get("reviews") or []:
            if isinstance(review, dict) and review.get("lead_id"):
                reviews[review["lead_id"]] = (review, card["job_id"])
    rows = []
    for card in load_cards(out, "discover"):
        for candidate in card["response"].get("candidates") or []:
            review = reviews.get(candidate.get("candidate_id"))
            rows.append({
                "candidate_id": candidate.get("candidate_id"),
                "run_id": card.get("run_id"), "task_id": card.get("task_id"),
                "local_id": candidate.get("local_id"),
                "waste": candidate.get("waste"), "alternative": candidate.get("alternative"),
                "task_preservation": candidate.get("task_preservation"),
                "mechanism": candidate.get("mechanism"),
                "assumptions": candidate.get("assumptions"), "unknowns": candidate.get("unknowns"),
                "member_event_ids": candidate.get("member_event_ids"),
                "evidence": candidate.get("evidence"),
                "context_event_ids": candidate.get("context_event_ids"),
                "visual_dependency": candidate.get("visual_dependency"),
                "source": {"discover_job_id": card["job_id"], "protocol_hash": card["audit"]["protocol_hash"]},
                "compare": None if review is None else {
                    "job_id": review[1], "parent_class": review[0].get("parent_class"),
                    "neighbours": review[0].get("neighbours"),
                    "concretization_directions": review[0].get("concretization_directions"),
                    "counterexample_questions": review[0].get("counterexample_questions"),
                    "disposition": review[0].get("disposition"),
                    "disposition_reason": review[0].get("disposition_reason"),
                    "alias_of": review[0].get("alias_of")},
                "discovery_status": "lead" if review is None else review[0].get("disposition"),
                "evidence_status": "trace_supported",
                "graph_status": "not_formalized",
                "support_count": 1,
                "definition_version": DEFINITION_VERSION})
    return rows


def write_cards(out) -> Path:
    rows = assemble_cards(out)
    path = Path(out) / "candidate_cards.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# --- phase-6 verify (bounded boundary review) ---------------------------------------------------
#
# One p6verify job per boundary item: a structural finding (rule hit or lead)
# that stays undecided until a semantic fact answers exactly one of the frozen
# questions.  Packets are cut before they are packaged - events after the
# cutoff never enter the prompt - and carry the full task constraints plus the
# ordered relevant calls and results, never just the candidate quotes.  Every
# request also carries one nearest-neighbour hard negative from the frozen
# refine cards.  Budget for this mode is capped at 60 calls / 4 hours.

VERIFY_QUESTIONS = {"results_reusable", "first_write_no_necessary_benefit", "widening_increment_zero",
                    "premise_knowable_before_call", "env_cannot_present_image",
                    "decision_info_before_generation"}
VERDICTS = {"yes", "no", "unknown"}
VERIFY_BUDGET = {"max_calls": 60, "max_hours": 4.0}
VERIFY_LEAD_QUESTIONS = {"first_write_no_necessary_benefit": "p5refine:B-r1",
                         "widening_increment_zero": "p5refine:F-r1",
                         "premise_knowable_before_call": "p5refine:E-r2",
                         "env_cannot_present_image": "p5refine:D-r2",
                         "decision_info_before_generation": "p5refine:D-r2"}


def question_texts(protocol: dict) -> dict:
    """Split protocol section 9 into per-question canonical texts."""
    out, current = {}, None
    for line in protocol.get("verify_questions", "").split("\n"):
        if line.startswith("### "):
            current = line[4:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def _load_jsonl_file(path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8") if path and Path(path).exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _refine_cards(phase5_dir) -> dict:
    """refine_id -> response of the latest valid refine card (read-only)."""
    found = {}
    for path in sorted(Path(phase5_dir).glob("jobs/*/card.json")):
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if card.get("kind") == "refine" and card.get("status") == "valid":
            found[card.get("refine_id")] = card.get("response") or {}
    return found


def _negative_text(refine_response, question):
    """The nearest-neighbour hard negative, verbatim from the frozen refine
    card: a kept-necessary part or a constructed negative, never invented."""
    definition = refine_response.get("definition") or {}
    if question in ("first_write_no_necessary_benefit", "widening_increment_zero"):
        return definition.get("kept_necessary_parts") or ""
    if question == "premise_knowable_before_call":
        negs = refine_response.get("constructed_negatives") or []
        for neg in negs:
            if "瞬时" in neg.get("description", "") or "探测" in neg.get("description", ""):
                return f"{neg.get('description', '')}（范围外理由：{neg.get('why_out_of_scope', '')}）"
        return (negs or [{}])[0].get("description", "") if negs else \
            definition.get("kept_necessary_parts") or ""
    exclusions = definition.get("exclusions") or []
    return exclusions[0] if exclusions else ""


def verify6_specs(data, phase5_dir, replay_path) -> list[dict]:
    """Boundary items: one per real rule hit (results_reusable) and one per
    lead/question pair for the candidates whose decisive facts are semantic."""
    load_events = lambda run_id: runner._run_for(  # noqa: E731
        data, run_id, {"expected_handoff_sha256": None})["events"]
    refine_cards = _refine_cards(phase5_dir)
    cards = _load_jsonl_file(Path(phase5_dir) / "candidate_cards.jsonl")
    by_id = {c["candidate_id"]: c for c in cards}
    specs: list[dict] = []
    for row in _load_jsonl_file(replay_path):
        if row.get("rule_id") != "P6-A-r2-recompute" or row.get("status") != "hits":
            continue
        events = load_events(row["run_id"])
        index = {e["event_id"]: e for e in events}
        for hit in row.get("hits") or []:
            action, prior = index.get(hit["action_event_id"]), index.get(hit["basis"]["prior_action_event_id"])
            if action is None or prior is None:
                continue
            result = next((e for e in events if e.get("kind") == "tool_result"
                           and e.get("call_id") == action.get("call_id")), None)
            cutoff = result["sequence"] if result else action["sequence"]
            specs.append({
                "kind": "p6verify", "question": "results_reusable",
                "refine_id": "p5refine:A-r2", "run_id": row["run_id"], "lead_id": None,
                "item_id": f"A-r2:{row['run_id'][:8]}:{hit['action_event_id']}",
                "cutoff": cutoff, "window": (max(0, prior["sequence"] - 2), cutoff),
                "split_at": None,
                "focus": {"structural_finding": "same-input Bash chain rerun without recorded invalidation",
                          "prior_action_event_id": hit["basis"]["prior_action_event_id"],
                          "action_event_id": hit["action_event_id"],
                          "input_tokens": hit.get("input_tokens"), "command": hit.get("command")},
                "negative_text": _negative_text(refine_cards.get("p5refine:A-r2", {}),
                                                "results_reusable")})
    for lead_id, question in ((cid, q) for q, rid in VERIFY_LEAD_QUESTIONS.items()
                              for cid in _lead_ids_for(phase5_dir, rid)):
        card = by_id.get(lead_id)
        if card is None:
            continue
        events = load_events(card["run_id"])
        seqs = [index_seq(events, eid) for eid in card.get("member_event_ids") or []]
        seqs = [s for s in seqs if s is not None]
        if not seqs:
            continue
        first, last = min(seqs), max(seqs)
        specs.append({
            "kind": "p6verify", "question": question, "refine_id": VERIFY_LEAD_QUESTIONS[question],
            "run_id": card["run_id"], "lead_id": lead_id,
            "item_id": f"{VERIFY_LEAD_QUESTIONS[question].split(':')[-1]}:{lead_id}:{question}",
            "cutoff": last + 3, "window": (max(0, first - 3), last + 3),
            "split_at": first if question == "premise_knowable_before_call" else None,
            "focus": {"lead_id": lead_id, "waste": card.get("waste"),
                      "mechanism": card.get("mechanism"),
                      "member_event_ids": card.get("member_event_ids")},
            "negative_text": _negative_text(refine_cards.get(VERIFY_LEAD_QUESTIONS[question], {}),
                                            question)})
    return specs


def _lead_ids_for(phase5_dir, refine_id) -> list[str]:
    rows = _load_jsonl_file(Path(phase5_dir) / "candidate_priority.jsonl")
    for row in rows:
        if row.get("refine_id") == refine_id:
            return list(row.get("lead_ids") or [])
    return []


def index_seq(events, event_id):
    for e in events:
        if e["event_id"] == event_id:
            return e["sequence"]
    return None


def add_supplement(out, item_id: str, text: str) -> Path:
    """Record supplementary evidence for one item, once: the file lives under
    the phase-six output with new pointers; frozen phase-five quotes are never
    rewritten."""
    path = Path(out) / "review6" / "supplements" / f"{item_id}.md"
    if path.exists():
        raise FileExistsError(f"item {item_id} already has its one allowed supplement")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def build_verify6_job(spec: dict, data, config: dict, protocol: dict) -> dict:
    run = runner._run_for(data, spec["run_id"], config)
    events = run["events"]
    pre = [e for e in events if e["sequence"] <= spec["cutoff"]]
    start, end = spec["window"]
    window = [e for e in pre if start <= e["sequence"] <= end]
    constraints = "\n".join(evidence.render_event(e)[0] for e in pre if e.get("kind") == "user")
    rendered = "\n\n".join(evidence.render_event(e)[0] for e in window)
    if spec.get("split_at"):
        before = "\n\n".join(evidence.render_event(e)[0] for e in window if e["sequence"] < spec["split_at"])
        after = "\n\n".join(evidence.render_event(e)[0] for e in window if e["sequence"] >= spec["split_at"])
        sections = ("## 调用前窗口（判定唯一依据）\n\n"
                    + (before or "（调用前窗口无记录事件）")
                    + "\n\n## 后续事件（仅确认案例身份，不得用作“调用前可知”的证据）\n\n"
                    + (after or "（无）"))
    else:
        sections = "## 事件窗口（按记录顺序，至 cutoff 为止）\n\n" + rendered
    supplement_dir = Path(spec.get("out", ".")) / "review6" / "supplements"
    supp_path = supplement_dir / f"{spec['item_id']}.md"
    if supp_path.exists():
        sections += "\n\n## 补充证据（阶段六新指针，仅冻结包来源；每项至多一次）\n\n" + \
            supp_path.read_text(encoding="utf-8")
    qtext = question_texts(protocol).get(spec["question"], spec["question"])
    messages = [{"role": "system", "content": protocol["templates"]["system"]},
                {"role": "user", "content": evidence.build_prompt(
                    "p6verify", protocol, ITEM_ID=spec["item_id"], REFINE_ID=spec["refine_id"],
                    QUESTION_TEXT=qtext,
                    STRUCTURAL_FINDING=json.dumps(spec["focus"], ensure_ascii=False, indent=1),
                    TASK_CONSTRAINTS=constraints or "（窗口内无用户消息）",
                    EVENT_SECTIONS=sections,
                    NEIGHBOUR_NEGATIVE=spec["negative_text"] or "（冻结卡未提供，缺项如实）")}]
    input_hash = evidence.content_sha256({"item_id": spec["item_id"], "question": spec["question"],
                                          "cutoff": spec["cutoff"], "prompt": messages[1]["content"]})
    body = {"model": config["model"], "temperature": config["temperature"],
            "max_tokens": config["max_tokens"], "response_format": {"type": "json_object"},
            "messages": messages}
    return {"kind": "p6verify", "run_id": spec["run_id"], "item_id": spec["item_id"],
            "question": spec["question"], "refine_id": spec["refine_id"], "lead_id": spec.get("lead_id"),
            "job_id": runner.job_id_for("p6verify", input_hash, protocol["hash"], config),
            "input_hash": input_hash, "messages": messages, "body": body,
            "prompt_chars": len(messages[0]["content"]) + len(messages[1]["content"]),
            "estimated_tokens": evidence.estimate_tokens(
                runner.prompt_text(messages), config.get("chars_per_token", 2.5)),
            "context": {"item_id": spec["item_id"], "question": spec["question"],
                        "events": window, "cutoff": spec["cutoff"]},
            "card_extra": {"item_id": spec["item_id"], "question": spec["question"],
                           "refine_id": spec["refine_id"], "lead_id": spec.get("lead_id"),
                           "cutoff": spec["cutoff"]}}


def validate_p6verify(obj, context) -> list[str]:
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    errors = []
    for banned in ("candidates", "leads", "reviews", "new_leads"):
        if banned in obj:
            errors.append(f"key {banned!r} would add leads; not allowed in a verify response")
    if obj.get("review_id") != context["item_id"]:
        errors.append("review_id must match the requested item_id verbatim")
    if obj.get("question") != context["question"]:
        errors.append("question must match the requested question")
    events_by_id = {e["event_id"]: e for e in context["events"]}
    target = obj.get("target")
    if not isinstance(target, dict):
        errors.append("target block missing")
    else:
        if target.get("verdict") not in VERDICTS:
            errors.append("target.verdict must be one of yes|no|unknown")
        if not str(target.get("reason") or "").strip():
            errors.append("target.reason must be a non-empty string")
        cites = target.get("citations")
        if not isinstance(cites, list) or not cites:
            errors.append("target needs at least one citation")
        else:
            for item in cites:
                errors.extend(evidence.validate_quote(item, events_by_id, context["cutoff"]))
    negative = obj.get("nearest_neighbour_negative")
    if not isinstance(negative, dict):
        errors.append("nearest_neighbour_negative block missing")
    else:
        if negative.get("verdict") not in VERDICTS:
            errors.append("nearest_neighbour_negative.verdict must be one of yes|no|unknown")
        if not str(negative.get("reason") or "").strip():
            errors.append("nearest_neighbour_negative.reason must be a non-empty string")
    incidental = obj.get("incidental_distinction", "")
    if not isinstance(incidental, str):
        errors.append("incidental_distinction must be a string")
    return errors


def _verify_state(parsed):
    return {key for key in ("target", "nearest_neighbour_negative") if isinstance(parsed, dict) and key in parsed}


def _verify_repair_guard(original, repaired, errors):
    if original and not original <= _verify_state(repaired):
        errors.append("repair dropped previously answered blocks")


def run_verify6(specs: list[dict], data, out, config: dict, protocol: dict, resume: bool = False,
                transport=None) -> dict:
    for spec in specs:
        spec.setdefault("out", str(out))

    def _build(spec, cfg, proto):
        return build_verify6_job(spec, data, cfg, proto)

    return _run_batch(specs, out, config, protocol, transport,
                      build_fn=_build, validate_fn=validate_p6verify,
                      state_fn=_verify_state, guard_fn=_verify_repair_guard)


def structural_consumer_scan(data, run_id: str, token: str, after_seq: int) -> dict:
    """Closed-scope final-state check for D-r2: every recorded event after the
    generation whose rendered text references the artifact token.  Absence of
    references means no *recorded* consumer - external use stays unobservable
    and is reported as such."""
    events = runner._run_for(data, run_id, {"expected_handoff_sha256": None})["events"]
    referencing = [e["event_id"] for e in events
                   if e["sequence"] > after_seq and token in evidence.render_event(e)[0]]
    return {"value": not referencing,
            "source_event_ids": referencing[:10],
            "note": "closed scope: recorded events only; consumers outside the recording are unobservable"}


def write_verify6_decisions(out, data=None, consumer_scans=None) -> dict:
    """Valid p6verify cards -> decisions rows for formalize_candidates.py.
    Unprocessed items are reported as unprocessed and never become a verdict."""
    out = Path(out)
    valid_cards = []
    for path in sorted((out / "jobs").glob("*/card.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        if card.get("kind") == "p6verify" and card.get("status") == "valid":
            valid_cards.append(card)
    reviewed_items = {c.get("item_id") for c in valid_cards}
    rows: list[dict] = []
    d_checks: dict[str, dict] = {}
    incidental = 0
    for card in valid_cards:
        resp = card["response"]
        item_id, question = card.get("item_id"), card.get("question")
        refine_id, lead_id = card.get("refine_id"), card.get("lead_id")
        target, negative = resp.get("target") or {}, resp.get("nearest_neighbour_negative") or {}
        verdict = target.get("verdict")
        citations = [{"event_id": c.get("event_id"), "quote": c.get("quote")}
                     for c in target.get("citations") or []]
        if question == "results_reusable":
            rows.append({"candidate_id": refine_id, "kind": "gate_resolution", "item_id": item_id,
                         "gate": "a_r2_results_equivalent", "verdict": verdict,
                         "resolved": verdict != "unknown", "confirmed": verdict == "yes",
                         "reason": target.get("reason"), "citations": citations,
                         "negative_verdict": negative.get("verdict"),
                         "negative_boundary_failure": negative.get("verdict") == "yes"})
        elif question in ("env_cannot_present_image", "decision_info_before_generation") and lead_id:
            d_checks.setdefault(lead_id, {})[question] = {
                "value": None if verdict == "unknown" else verdict == "yes",
                "source_event_ids": [c.get("event_id") for c in citations],
                "verdict": verdict}
        elif question in VERIFY_LEAD_QUESTIONS and lead_id:
            rows.append({"lead_id": lead_id, "kind": "instance", "item_id": item_id,
                         "mapping": "new_candidate" if verdict == "yes" else "unresolved",
                         "accept": verdict == "yes", "reason": target.get("reason"),
                         "citations": citations,
                         "negative_verdict": negative.get("verdict")})
        elif question in ("env_cannot_present_image", "decision_info_before_generation") and lead_id:
            d_checks.setdefault(lead_id, {})[question] = {
                "value": None if verdict == "unknown" else verdict == "yes",
                "source_event_ids": [c.get("event_id") for c in citations],
                "verdict": verdict}
        if str(resp.get("incidental_distinction") or "").strip():
            incidental += 1
            rows.append({"lead_id": f"p6incidental:{item_id}", "kind": "instance", "item_id": item_id,
                         "mapping": "unresolved", "accept": False,
                         "reason": f"incidental distinction, kept as a separate lead: "
                                   f"{resp.get('incidental_distinction')}"})
    for lead_id, checks in d_checks.items():
        scan = (consumer_scans or {}).get(lead_id)
        checks["no_downstream_consumer"] = scan or {
            "value": None, "source_event_ids": [], "note": "structural scan not available"}
        rows.append({"lead_id": lead_id, "kind": "d_r2_checks", "d_r2_checks": checks})
    review_dir = out / "review6"
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / "decisions.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"decisions": str(path), "rows": len(rows), "reviewed_items": len(reviewed_items),
            "incidental_distinctions": incidental}


# --- phase-7 verify (member boundary review) ---------------------------------------------------
#
# One p7verify job per REAL-trace or natural-scenario B/E/F member that actually
# occurred (phase-six ledger members; scenario runs only if they exist).  The
# packet reuses the p6verify discipline: cut before packaging, full task
# constraints, ordered calls/results, one necessary-behaviour hard negative
# from the frozen refine cards, and a split pre/post window when the decisive
# fact is "knowable before the call".  No open discovery: a member that is not
# in the inputs cannot be invented.  Budget capped like p6verify (60 calls /
# 4 hours).

P7_STATUSES = ("trace_supported", "constructed_only", "needs_semantic_fact", "rejected",
               "insufficient")
P7_LAYERS = ("real_benchmark", "natural_scenario")
P7_FAMILY_QUESTIONS = {"B-r1": "first_write_no_necessary_benefit",
                       "E-r2": "premise_knowable_before_call",
                       "F-r1": "widening_increment_zero"}
P7_FAMILY_REFINE = {"B-r1": "p5refine:B-r1", "E-r2": "p5refine:E-r2", "F-r1": "p5refine:F-r1"}


def _family_members(phase6_dir, family):
    confirmed, rejected = inventory.load_members(phase6_dir)
    return ([(m, False) for m in confirmed.get(family, [])]
            + [(m, True) for m in rejected.get(family, [])])


def verify7_specs(data, phase5_dir, phase6_dir, scenario_runs_dir=None) -> list[dict]:
    """One item per member that actually occurred: real ledger members first,
    then completed scenario runs as a separate layer (if any exist)."""
    refine_cards = _refine_cards(phase5_dir)
    specs: list[dict] = []
    for family, question in P7_FAMILY_QUESTIONS.items():
        negative = _negative_text(refine_cards.get(P7_FAMILY_REFINE[family], {}), question)
        cards = {c["candidate_id"]: c
                 for c in _load_jsonl_file(Path(phase5_dir) / "candidate_cards.jsonl")}
        for member, boundary in _family_members(phase6_dir, family):
            if member["run_id"] is None:
                continue
            events = runner._run_for(data, member["run_id"],
                                     {"expected_handoff_sha256": None})["events"]
            seqs = [index_seq(events, eid) for eid in member["member_event_ids"] or []]
            seqs = [s for s in seqs if s is not None]
            if not seqs:
                continue
            first, last = min(seqs), max(seqs)
            card = cards.get(member["lead_id"], {})
            specs.append({
                "kind": "p7verify", "layer": "real_benchmark", "family": family,
                "question": question, "refine_id": P7_FAMILY_REFINE[family],
                "run_id": member["run_id"], "lead_id": member["lead_id"],
                "item_id": f"p7:{member['lead_id']}",
                "cutoff": last + 3, "window": (max(0, first - 3), last + 3),
                "split_at": first if family == "E-r2" else None,
                "boundary_check": boundary,
                "focus": {"lead_id": member["lead_id"],
                          "member_state": "review-rejected boundary member - re-check the boundary"
                          if boundary else "review-confirmed member - re-check phase-seven questions",
                          "waste": card.get("waste"), "quote": member.get("quote"),
                          "member_event_ids": member["member_event_ids"],
                          "phase6_review_reason": member.get("review_reason")},
                "negative_text": negative})
    if scenario_runs_dir is not None:
        specs.extend(_verify7_scenario_specs(scenario_runs_dir, refine_cards))
    return specs


def _verify7_scenario_specs(scenario_runs_dir, refine_cards) -> list[dict]:
    specs = []
    for result_path in sorted(Path(scenario_runs_dir).glob("runs/*/result.json")):
        try:
            record = json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        family = record.get("family")
        if record.get("trace_status") != "completed" or family not in P7_FAMILY_QUESTIONS:
            continue
        events_file = result_path.parent / "response_events.jsonl"
        events = _load_jsonl_file(events_file)
        if not events:
            continue
        question = P7_FAMILY_QUESTIONS[family]
        specs.append({
            "kind": "p7verify", "layer": "natural_scenario", "family": family,
            "question": question, "refine_id": P7_FAMILY_REFINE[family],
            "run_id": None, "lead_id": None,
            "item_id": f"p7:scenario:{record.get('scenario_id')}:{record.get('version_key')}",
            "cutoff": max(e["sequence"] for e in events),
            "window": (0, max(e["sequence"] for e in events)),
            "split_at": None, "boundary_check": False,
            "focus": {"scenario_id": record.get("scenario_id"),
                      "version_key": record.get("version_key"),
                      "note": "scenario-layer member: mechanism evidence only, never a "
                              "benchmark instance"},
            "negative_text": _negative_text(refine_cards.get(P7_FAMILY_REFINE[family], {}),
                                            question),
            "events_file": str(events_file)})
    return specs


def build_verify7_job(spec: dict, data, config: dict, protocol: dict) -> dict:
    if spec["layer"] == "real_benchmark":
        events = runner._run_for(data, spec["run_id"], config)["events"]
    else:
        events = _load_jsonl_file(spec["events_file"])
    pre = [e for e in events if e["sequence"] <= spec["cutoff"]]
    start, end = spec["window"]
    window = [e for e in pre if start <= e["sequence"] <= end]
    constraints = "\n".join(evidence.render_event(e)[0] for e in pre if e.get("kind") == "user")
    if spec.get("split_at"):
        before = "\n\n".join(evidence.render_event(e)[0] for e in window
                             if e["sequence"] < spec["split_at"])
        after = "\n\n".join(evidence.render_event(e)[0] for e in window
                            if e["sequence"] >= spec["split_at"])
        sections = ("## 调用前窗口（判定唯一依据）\n\n"
                    + (before or "（调用前窗口无记录事件）")
                    + "\n\n## 后续事件（仅确认案例身份，不得用作“调用前可知”的证据）\n\n"
                    + (after or "（无）"))
    else:
        sections = "## 事件窗口（按记录顺序，至 cutoff 为止）\n\n" + \
            "\n\n".join(evidence.render_event(e)[0] for e in window)
    qtext = question_texts(protocol).get(spec["question"], spec["question"])
    messages = [{"role": "system", "content": protocol["templates"]["system"]},
                {"role": "user", "content": evidence.build_prompt(
                    "p7verify", protocol, ITEM_ID=spec["item_id"], REFINE_ID=spec["refine_id"],
                    LAYER=spec["layer"], QUESTION_TEXT=qtext,
                    SIX_ANSWER_TEXT=protocol.get("p7_questions", ""),
                    OLD_CLASSES=protocol.get("small_classes", ""),
                    STRUCTURAL_FINDING=json.dumps(spec["focus"], ensure_ascii=False, indent=1),
                    TASK_CONSTRAINTS=constraints or "（窗口内无用户消息）",
                    EVENT_SECTIONS=sections,
                    NEIGHBOUR_NEGATIVE=spec["negative_text"] or "（冻结卡未提供，缺项如实）")}]
    input_hash = evidence.content_sha256({"item_id": spec["item_id"], "cutoff": spec["cutoff"],
                                          "prompt": messages[1]["content"]})
    body = {"model": config["model"], "temperature": config["temperature"],
            "max_tokens": config["max_tokens"], "response_format": {"type": "json_object"},
            "messages": messages}
    return {"kind": "p7verify", "run_id": spec["run_id"], "item_id": spec["item_id"],
            "family": spec["family"], "layer": spec["layer"], "lead_id": spec.get("lead_id"),
            "job_id": runner.job_id_for("p7verify", input_hash, protocol["hash"], config),
            "input_hash": input_hash, "messages": messages, "body": body,
            "prompt_chars": len(messages[0]["content"]) + len(messages[1]["content"]),
            "estimated_tokens": evidence.estimate_tokens(
                runner.prompt_text(messages), config.get("chars_per_token", 2.5)),
            "context": {"item_id": spec["item_id"], "events": window, "cutoff": spec["cutoff"]},
            "card_extra": {"item_id": spec["item_id"], "family": spec["family"],
                           "layer": spec["layer"], "lead_id": spec.get("lead_id"),
                           "cutoff": spec["cutoff"], "boundary_check": spec.get("boundary_check")}}


def validate_p7verify(obj, context) -> list[str]:
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    errors = []
    for banned in ("candidates", "leads", "reviews", "new_leads"):
        if banned in obj:
            errors.append(f"key {banned!r} would add leads; not allowed in a verify response")
    if obj.get("review_id") != context["item_id"]:
        errors.append("review_id must match the requested item_id verbatim")
    if obj.get("member_status") not in P7_STATUSES:
        errors.append(f"member_status must be one of {list(P7_STATUSES)}")
    for key in ("waste", "alternative", "trial_exclusion"):
        if not _is_nonempty_str(obj.get(key)):
            errors.append(f"{key} must be a non-empty string")
    events_by_id = {e["event_id"]: e for e in context["events"]}
    preserved = obj.get("task_preserved")
    if not isinstance(preserved, dict) or preserved.get("verdict") not in VERDICTS \
            or not str(preserved.get("reason") or "").strip():
        errors.append("task_preserved needs a verdict (yes|no|unknown) and a reason")
    premise = obj.get("premise_knowable")
    premise_verdict = None
    if not isinstance(premise, dict):
        errors.append("premise_knowable block missing")
    else:
        premise_verdict = premise.get("verdict")
        if premise_verdict not in VERDICTS:
            errors.append("premise_knowable.verdict must be one of yes|no|unknown")
        if not str(premise.get("reason") or "").strip():
            errors.append("premise_knowable.reason must be a non-empty string")
        cites = premise.get("citations")
        if not isinstance(cites, list) or not cites:
            errors.append("premise_knowable needs at least one citation")
        else:
            for item in cites:
                errors.extend(evidence.validate_quote(item, events_by_id, context["cutoff"]))
    neighbours = obj.get("neighbour_differences")
    if not isinstance(neighbours, list) or len(neighbours) < 2:
        errors.append("neighbour_differences must list at least two old small classes")
        neighbours = []
    for row in neighbours:
        if not isinstance(row, dict):
            errors.append("neighbour_differences entry is not an object")
            continue
        if row.get("type_id") not in OLD_TYPE_IDS:
            errors.append(f"neighbour type_id {row.get('type_id')!r} is not a known old small class")
        for key in ("shared", "difference"):
            if not _is_nonempty_str(row.get(key)):
                errors.append(f"neighbour {row.get('type_id')!r} needs a non-empty {key}")
    negative = obj.get("nearest_neighbour_negative")
    negative_verdict = None
    if not isinstance(negative, dict) or negative.get("verdict") not in VERDICTS \
            or not str(negative.get("reason") or "").strip():
        errors.append("nearest_neighbour_negative needs a verdict (yes|no|unknown) and a reason")
    else:
        negative_verdict = negative.get("verdict")
    if not errors:
        status = obj["member_status"]
        if status == "trace_supported" and not (premise_verdict == "yes"
                                                and preserved.get("verdict") == "yes"
                                                and negative_verdict == "no"):
            errors.append("trace_supported requires premise_knowable=yes, task_preserved=yes "
                          "and the hard negative judged out of scope (no)")
        if status == "needs_semantic_fact" and premise_verdict != "unknown":
            errors.append("needs_semantic_fact requires premise_knowable=unknown")
        if status == "rejected" and not (premise_verdict == "no"
                                         or preserved.get("verdict") == "no"
                                         or negative_verdict == "yes"):
            errors.append("rejected requires at least one decisive no "
                          "(premise_knowable / task_preserved / hard negative)")
    incidental = obj.get("incidental_distinction", "")
    if not isinstance(incidental, str):
        errors.append("incidental_distinction must be a string")
    return errors


def _p7_state(parsed):
    keys = ("premise_knowable", "task_preserved", "nearest_neighbour_negative")
    return {key for key in keys if isinstance(parsed, dict) and key in parsed}


def _p7_repair_guard(original, repaired, errors):
    if original and not original <= _p7_state(repaired):
        errors.append("repair dropped previously answered blocks")


def run_verify7(specs: list[dict], data, out, config: dict, protocol: dict, resume: bool = False,
                transport=None) -> dict:
    for spec in specs:
        spec.setdefault("out", str(out))

    def _build(spec, cfg, proto):
        return build_verify7_job(spec, data, cfg, proto)

    return _run_batch(specs, out, config, protocol, transport,
                      build_fn=_build, validate_fn=validate_p7verify,
                      state_fn=_p7_state, guard_fn=_p7_repair_guard)


def write_verify7_decisions(out, specs=None) -> dict:
    """Valid p7verify cards -> review7/decisions.jsonl, one row per member with
    its six boundary answers, layer and status.  Items without a valid card are
    reported as semantic_review_deferred and never become rows."""
    out = Path(out)
    valid_cards = []
    for path in sorted((out / "jobs").glob("*/card.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        if card.get("kind") == "p7verify" and card.get("status") == "valid":
            valid_cards.append(card)
    # a rerun after a protocol change leaves the older valid cards in place:
    # keep only each item's newest protocol so decisions never mix two rounds
    by_item: dict[str, dict] = {}
    for card in valid_cards:
        item = card.get("item_id")
        kept = by_item.get(item)
        if kept is None or str(card.get("audit", {}).get("protocol_hash") or "") >                 str(kept.get("audit", {}).get("protocol_hash") or ""):
            by_item[item] = card
    valid_cards = list(by_item.values())
    reviewed = {c.get("item_id") for c in valid_cards}
    rows: list[dict] = []
    for card in valid_cards:
        resp = card["response"]
        premise, preserved = resp.get("premise_knowable") or {}, resp.get("task_preserved") or {}
        negative = resp.get("nearest_neighbour_negative") or {}
        rows.append({
            "kind": "p7_member", "item_id": card.get("item_id"),
            "lead_id": card.get("lead_id"), "family": card.get("family"),
            "layer": card.get("layer"), "job_id": card.get("job_id"),
            "member_status": resp.get("member_status"),
            "waste": resp.get("waste"), "alternative": resp.get("alternative"),
            "task_preserved_verdict": preserved.get("verdict"),
            "task_preserved_reason": preserved.get("reason"),
            "premise_knowable_verdict": premise.get("verdict"),
            "premise_knowable_reason": premise.get("reason"),
            "citations": [{"event_id": c.get("event_id"), "quote": c.get("quote")}
                          for c in premise.get("citations") or []],
            "trial_exclusion": resp.get("trial_exclusion"),
            "neighbour_differences": resp.get("neighbour_differences"),
            "negative_verdict": negative.get("verdict"),
            "boundary_failure": negative.get("verdict") == "yes",
            "boundary_check": card.get("boundary_check"),
            "incidental_distinction": resp.get("incidental_distinction") or ""})
    review_dir = out / "review7"
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / "decisions.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    deferred = sorted({s["item_id"] for s in (specs or [])} - reviewed) if specs else []
    return {"decisions": str(path), "rows": len(rows), "reviewed_items": len(reviewed),
            "semantic_review_deferred": deferred}


# --- CLI --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None, transport=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="phase-one bundle directory (read-only)")
    parser.add_argument("--out", required=True, help="phase-five output directory")
    parser.add_argument("--config", default=None, help="non-secret config JSON; keys come from the environment")
    parser.add_argument("--protocol", default=str(PROTOCOL_PATH))
    parser.add_argument("--discover", action="store_true", help="one open-discovery job per exported run")
    parser.add_argument("--compare", action="store_true", help="compare each run's leads with the old small classes")
    parser.add_argument("--refine", action="store_true", help="narrow promising lead clusters with boundary challenges")
    parser.add_argument("--priority", action="store_true", help="rank refined clusters into candidate_priority.jsonl")
    parser.add_argument("--cards", action="store_true", help="assemble candidate_cards.jsonl from existing cards")
    parser.add_argument("--verify6", action="store_true",
                        help="phase-6 bounded boundary review (budget capped at 60 calls / 4 hours)")
    parser.add_argument("--verify7", action="store_true",
                        help="phase-7 member boundary review (budget capped at 60 calls / 4 hours)")
    parser.add_argument("--phase5", default=None,
                        help="phase-five directory holding candidate cards, priority list and refine cards")
    parser.add_argument("--phase6", default=None,
                        help="phase-six directory holding the formalized instance ledger and review decisions")
    parser.add_argument("--scenario-runs", default=None,
                        help="optional phase-seven scenario run directory (natural-scenario layer)")
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="continue an existing batch, filling gaps only")
    parser.add_argument("--dry-run", action="store_true", help="build requests and check context, call nothing")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(args.config)
    protocol = load_protocol(args.protocol)
    if args.discover:
        specs = runner.build_discover_specs(args.data, args.limit_tasks)
        if args.dry_run:
            rows = [{"spec": spec} | {k: build_discover_job(spec, args.data, config, protocol)[k]
                                      for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
            print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"], "jobs": rows},
                             ensure_ascii=False, indent=2))
            return 0
        summary = run_discover(args.data, args.out, config, protocol, limit_tasks=args.limit_tasks,
                               resume=args.resume, transport=transport)
    elif args.compare:
        specs = build_compare_specs(args.out)
        if args.dry_run:
            rows = [{"spec": {k: spec[k] for k in ("kind", "run_id")}} |
                    {k: build_compare_job(spec, config, protocol)[k]
                     for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
            print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"], "jobs": rows},
                             ensure_ascii=False, indent=2))
            return 0
        summary = run_compare(specs, args.out, config, protocol, resume=args.resume, transport=transport)
    elif args.refine:
        specs = build_refine_specs(args.out, config)
        if args.dry_run:
            rows = [{"spec": {k: spec[k] for k in ("kind", "cluster_id", "revision", "refine_id")}} |
                    {k: build_refine_job(spec, config, protocol)[k]
                     for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
            print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"], "jobs": rows},
                             ensure_ascii=False, indent=2))
            return 0
        summary = run_refine(specs, args.out, config, protocol, resume=args.resume, transport=transport)
    elif args.verify6:
        if not args.phase5:
            parser.error("--verify6 needs --phase5 (directory with candidate cards, priority list and refine cards)")
        for key, cap in VERIFY_BUDGET.items():
            config[key] = min(int(config.get(key, cap)), cap)
        specs = verify6_specs(args.data, args.phase5, Path(args.out) / "replay" / "prefix_replay.jsonl")
        if args.dry_run:
            rows = [{"spec": {k: spec[k] for k in ("kind", "item_id", "question", "refine_id")}} |
                    {k: build_verify6_job(spec, args.data, config, protocol)[k]
                     for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
            print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"],
                              "budget": {"max_calls": config["max_calls"], "max_hours": config["max_hours"]},
                              "jobs": rows}, ensure_ascii=False, indent=2))
            return 0
        summary = run_verify6(specs, args.data, args.out, config, protocol, resume=args.resume,
                              transport=transport)
        decisions = write_verify6_decisions(args.out)
        summary["review6"] = decisions
        summary["specs"] = len(specs)
        summary["unprocessed_items"] = sorted({s["item_id"] for s in specs} - {
            c.get("item_id") for c in (json.loads(p.read_text(encoding="utf-8"))
                                       for p in sorted((Path(args.out) / "jobs").glob("*/card.json")))
            if c.get("kind") == "p6verify" and c.get("status") == "valid"})
    elif args.verify7:
        if not args.phase5 or not args.phase6:
            parser.error("--verify7 needs --phase5 (refine cards) and --phase6 (instance ledger "
                         "with the review decisions)")
        for key, cap in VERIFY_BUDGET.items():
            config[key] = min(int(config.get(key, cap)), cap)
        specs = verify7_specs(args.data, args.phase5, args.phase6, args.scenario_runs)
        if args.dry_run:
            rows = [{"spec": {k: spec[k] for k in ("kind", "item_id", "family", "layer")}} |
                    {k: build_verify7_job(spec, args.data, config, protocol)[k]
                     for k in ("job_id", "prompt_chars", "estimated_tokens")} for spec in specs]
            print(json.dumps({"dry_run": True, "protocol_hash": protocol["hash"],
                              "budget": {"max_calls": config["max_calls"], "max_hours": config["max_hours"]},
                              "jobs": rows}, ensure_ascii=False, indent=2))
            return 0
        summary = run_verify7(specs, args.data, args.out, config, protocol, resume=args.resume,
                              transport=transport)
        decisions = write_verify7_decisions(args.out, specs)
        summary["review7"] = decisions
        summary["specs"] = len(specs)
    elif args.priority:
        path = write_priority(args.out)
        print(json.dumps({"priority": str(path), "clusters": len(rank_candidates(args.out))},
                         ensure_ascii=False, indent=2))
        return 0
    elif args.cards:
        rows = write_cards(args.out)
        counts: dict[str, int] = {}
        for row in assemble_cards(args.out):
            counts[row["discovery_status"]] = counts.get(row["discovery_status"], 0) + 1
        print(json.dumps({"cards": str(rows), "by_discovery_status": counts}, ensure_ascii=False, indent=2))
        return 0
    else:
        parser.error("nothing to do: pass --discover, --compare, --refine, --priority, --cards, "
                     "--verify6 or --verify7")
        return 2
    summary["protocol_hash"] = protocol["hash"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
