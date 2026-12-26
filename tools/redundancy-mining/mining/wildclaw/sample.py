#!/usr/bin/env python3
"""Freeze the WildClaw task split and select pilot runs from catalog metadata.

Only directory columns (task_id / model / category / mapping status) are read.
Outcome fields, trace contents, scores and tool statistics never influence the
split or the selection. Runs whose model->session mapping is still unresolved
are listed as pending; nothing here guesses a download path.

CLI:
    sample.py --catalog D/catalog.jsonl --out D --seed wildclaw-phase1-v1-20260916
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SEED_DEFAULT = "wildclaw-phase1-v1-20260916"
HOLDOUT_FRACTION = 0.2
# Bound to the official task_category strings observed in the frozen catalog
# (revision d2816016, 2026-09-16). "coordination" is the plan's shorthand for
# the only social/coordination category WildClawBench publishes.
PRIORITY_CATEGORIES = (
    ("productivity", "Productivity Flow"),
    ("search", "Search & Retrieval"),
    ("coordination", "Social Interaction"),
)
PRIORITY_QUOTA = 4
OTHER_QUOTA = 3
TARGET_TASKS = 15
RUNS_PER_TASK = 2
SCHEMA_PROBE_MAX = 6
ALLOWED_CATALOG_KEYS = {
    "task_id", "model", "category", "source_path", "status", "reason", "candidates",
}


class SampleError(Exception):
    """Catalog conflicts or frozen-split drift."""


# --- deterministic keys --------------------------------------------------------


def task_hash(seed: str, task_id: str) -> str:
    return hashlib.sha256((seed + "\n" + task_id).encode("utf-8")).hexdigest()


def model_hash(seed: str, task_id: str, model: str) -> str:
    return hashlib.sha256(
        (seed + "\n" + task_id + "\n" + model).encode("utf-8")
    ).hexdigest()


def canonical_run_id(repo_id: str, revision: str, source_path: str) -> str:
    payload = json.dumps(
        {"repo_id": repo_id, "revision": revision, "source_path": source_path},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- catalog loading ---------------------------------------------------------------


def load_catalog(path) -> tuple[list[dict], list[str]]:
    """Read catalog rows keeping only directory keys; report what was ignored."""
    rows = []
    ignored = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            ignored.update(k for k in raw if k not in ALLOWED_CATALOG_KEYS)
            rows.append({k: raw.get(k) for k in ALLOWED_CATALOG_KEYS})
    return rows, sorted(ignored)


def _sanitize(rows: list[dict]) -> tuple[list[dict], list[str]]:
    ignored = set()
    clean = []
    for raw in rows:
        ignored.update(k for k in raw if k not in ALLOWED_CATALOG_KEYS)
        clean.append({k: raw.get(k) for k in ALLOWED_CATALOG_KEYS})
    return clean, sorted(ignored)


def merge_tasks(rows: list[dict]) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for row in rows:
        task_id, model, category = row["task_id"], row["model"], row["category"]
        if task_id is None or model is None:
            raise SampleError(f"catalog_conflict: null task/model in row {row!r}")
        entry = tasks.setdefault(task_id, {"category": category, "models": {}})
        if entry["category"] != category:
            raise SampleError(
                f"catalog_conflict: task {task_id!r} has categories "
                f"{entry['category']!r} and {category!r}"
            )
        if model in entry["models"] and entry["models"][model] != row:
            raise SampleError(
                f"catalog_conflict: task {task_id!r} model {model!r} listed twice with different rows"
            )
        entry["models"][model] = row
    return tasks


# --- split ------------------------------------------------------------------------------


def split_tasks(tasks: dict[str, dict], seed: str) -> dict:
    ordered = sorted(tasks, key=lambda t: (task_hash(seed, t), t))
    categories: dict[str, dict] = {}
    for task_id in ordered:
        cat = tasks[task_id]["category"]
        categories.setdefault(cat, {"n": 0, "holdout": [], "development": []})
        categories[cat]["n"] += 1
    per_cat_order: dict[str, list[str]] = {}
    for task_id in ordered:
        per_cat_order.setdefault(tasks[task_id]["category"], []).append(task_id)

    development, holdout, missing = [], [], []
    for cat in sorted(categories):
        members = per_cat_order[cat]
        n = len(members)
        k = n if n == 1 else math.ceil(HOLDOUT_FRACTION * n)
        categories[cat]["holdout"] = members[:k]
        categories[cat]["development"] = members[k:]
        if not categories[cat]["development"]:
            missing.append(cat)
    for task_id in ordered:
        cat = tasks[task_id]["category"]
        (holdout if task_id in categories[cat]["holdout"] else development).append(task_id)
    return {
        "seed": seed,
        "holdout_fraction": HOLDOUT_FRACTION,
        "order_rule": "sha256(seed + '\\n' + task_id), ties by task_id",
        "categories": categories,
        "development": development,
        "holdout": holdout,
        "development_missing_categories": missing,
        "hash_by_task": {t: task_hash(seed, t) for t in ordered},
    }


# --- task selection --------------------------------------------------------------------


def select_tasks(split: dict, tasks: dict[str, dict]) -> tuple[list[dict], dict]:
    dev_by_cat = {cat: list(info["development"]) for cat, info in split["categories"].items()}
    priority_names = {cat for _, cat in PRIORITY_CATEGORIES}
    selected: list[dict] = []
    shortfalls: dict[str, int] = {}
    chosen = set()

    for key, cat in PRIORITY_CATEGORIES:
        available = dev_by_cat.get(cat, [])
        take = available[:PRIORITY_QUOTA]
        for task_id in take:
            selected.append({"task_id": task_id, "category": cat, "quota": key,
                             "reason": "priority_quota"})
            chosen.add(task_id)
        if len(take) < PRIORITY_QUOTA:
            shortfalls[cat] = PRIORITY_QUOTA - len(take)

    others = sorted(cat for cat in dev_by_cat if cat not in priority_names)
    queues = {cat: list(dev_by_cat[cat]) for cat in others}
    other_taken = 0
    while other_taken < OTHER_QUOTA and any(queues.values()):
        for cat in others:
            if other_taken >= OTHER_QUOTA:
                break
            if queues[cat]:
                task_id = queues[cat].pop(0)
                selected.append({"task_id": task_id, "category": cat, "quota": "other",
                                 "reason": "other_round_robin"})
                chosen.add(task_id)
                other_taken += 1
    if other_taken < OTHER_QUOTA:
        for task_id in split["development"]:
            if other_taken >= OTHER_QUOTA:
                break
            if task_id in chosen:
                continue
            selected.append({"task_id": task_id, "category": tasks[task_id]["category"],
                             "quota": "other", "reason": "development_order_fill"})
            chosen.add(task_id)
            other_taken += 1
    if other_taken < OTHER_QUOTA:
        shortfalls["other"] = OTHER_QUOTA - other_taken
    for index, item in enumerate(selected):
        item["order"] = index
    return selected, shortfalls


# --- run selection ---------------------------------------------------------------------


def _model_key(model: str, row: dict | None) -> tuple[str, str]:
    if row and row.get("source_path"):
        parts = row["source_path"].split("/")
        if len(parts) >= 3:
            return parts[1], "session_dir"
    return model, "display_name"


def _availability(row: dict | None) -> str:
    if row is None:
        return "missing"
    if row.get("source_path"):
        return "resolved"
    if row.get("candidates"):
        return "pending"
    return "missing"


def select_runs(selected: list[dict], tasks: dict[str, dict], seed: str, identity):
    selected_ids = [t["task_id"] for t in selected]
    models = sorted({m for t in selected_ids for m in tasks[t]["models"]})
    coverage = {}
    keys = {}
    for model in models:
        count = 0
        basis_key = None
        for task_id in selected_ids:
            row = tasks[task_id]["models"].get(model)
            if _availability(row) == "resolved":
                count += 1
            if basis_key is None and row is not None:
                basis_key = _model_key(model, row)
        coverage[model] = count
        keys[model] = basis_key or (model, "display_name")
    ranked = sorted(models, key=lambda m: (-coverage[m], keys[m][0], m))
    common = ranked[:RUNS_PER_TASK]
    common_models = [
        {"model": m, "model_key": keys[m][0], "model_key_basis": keys[m][1],
         "coverage": coverage[m]}
        for m in common
    ]

    runs: list[dict] = []
    single_run_tasks: list[str] = []
    no_run_tasks: list[str] = []
    for item in selected:
        task_id, category = item["task_id"], item["category"]
        rows = tasks[task_id]["models"]
        chosen: list[tuple[str, str, str | None]] = []
        unavailable = []
        for model in common:
            avail = _availability(rows.get(model))
            if avail in ("resolved", "pending"):
                chosen.append((model, "common_model", None))
            else:
                unavailable.append(model)
        pool = sorted(
            (m for m in rows if m not in common and _availability(rows[m]) in ("resolved", "pending")),
            key=lambda m: (model_hash(seed, task_id, m), m),
        )
        while len(chosen) < RUNS_PER_TASK and pool:
            model = pool.pop(0)
            reason = "common model(s) unavailable for this task: " + ", ".join(unavailable)
            chosen.append((model, "fallback", reason))
        if not chosen:
            no_run_tasks.append(task_id)
            continue
        if len(chosen) == 1:
            single_run_tasks.append(task_id)
        for model, selection, reason in chosen:
            row = rows[model]
            source_path = row.get("source_path")
            key, basis = _model_key(model, row)
            run_id = None
            if source_path and identity:
                run_id = canonical_run_id(identity["repo_id"], identity["revision"], source_path)
            runs.append({
                "selection_id": f"{task_id}::{model}",
                "run_id": run_id,
                "task_id": task_id,
                "model": model,
                "model_key": key,
                "model_key_basis": basis,
                "category": category,
                "source_path": source_path,
                "mapping_status": _availability(row),
                "candidates": list(row.get("candidates") or []),
                "group": "development",
                "schema_probe": False,
                "selection": selection,
                "fallback_reason": reason,
                "single_run": len(chosen) == 1,
            })
    return runs, common_models, single_run_tasks, no_run_tasks


def _mark_schema_probe(selected: list[dict], runs: list[dict]) -> list[str]:
    probe_tasks = []
    for key, _cat in PRIORITY_CATEGORIES:
        first = next((t for t in selected if t["quota"] == key), None)
        if first is not None:
            probe_tasks.append(first["task_id"])
    marked = 0
    for run in runs:
        if run["task_id"] in probe_tasks and marked < SCHEMA_PROBE_MAX:
            run["schema_probe"] = True
            marked += 1
    return probe_tasks


def _mapping_probes(selected: list[dict], runs: list[dict], tasks: dict, identity) -> list[dict]:
    pending_probe_tasks = []
    for run in runs:
        if run["schema_probe"] and run["mapping_status"] == "pending":
            if run["task_id"] not in pending_probe_tasks:
                pending_probe_tasks.append(run["task_id"])
    if not pending_probe_tasks:
        return []
    task_id = pending_probe_tasks[0]
    dirs = sorted({
        d for row in tasks[task_id]["models"].values() for d in (row.get("candidates") or [])
    })
    probes = []
    for directory in dirs:
        source_path = f"sessions/{directory}/{task_id}.jsonl"
        run_id = None
        if identity:
            run_id = canonical_run_id(identity["repo_id"], identity["revision"], source_path)
        probes.append({
            "selection_id": f"probe::{task_id}::{directory}",
            "run_id": run_id,
            "task_id": task_id,
            "model": None,
            "candidate_dir": directory,
            "category": tasks[task_id]["category"],
            "source_path": source_path,
            "group": "development",
            "schema_probe": True,
            "purpose": "mapping_probe",
        })
    return probes


# --- assembly ----------------------------------------------------------------------------


def build_sample(rows: list[dict], seed: str, identity=None) -> tuple[dict, dict, dict]:
    clean, ignored = _sanitize(rows)
    tasks = merge_tasks(clean)
    split = split_tasks(tasks, seed)
    selected, shortfalls = select_tasks(split, tasks)
    runs, common_models, single_run_tasks, no_run_tasks = select_runs(
        selected, tasks, seed, identity
    )
    probe_tasks = _mark_schema_probe(selected, runs)
    probes = _mapping_probes(selected, runs, tasks, identity)

    holdout = set(split["holdout"])
    assert not any(r["task_id"] in holdout for r in runs)
    assert not any(p["task_id"] in holdout for p in probes)

    pending = sum(1 for r in runs if r["mapping_status"] == "pending")
    counts = {
        "tasks": len(selected),
        "runs": len(runs),
        "schema_probe_runs": sum(1 for r in runs if r["schema_probe"]),
        "development_tasks": len(split["development"]),
        "holdout_tasks": len(split["holdout"]),
    }
    status = "target_met" if counts["tasks"] == TARGET_TASKS and counts["runs"] == TARGET_TASKS * RUNS_PER_TASK else "partial"
    result = {
        "seed": seed,
        "source": identity,
        "targets": {"tasks": TARGET_TASKS, "runs": TARGET_TASKS * RUNS_PER_TASK,
                    "priority_quota": PRIORITY_QUOTA, "other_quota": OTHER_QUOTA,
                    "runs_per_task": RUNS_PER_TASK, "schema_probe_max": SCHEMA_PROBE_MAX},
        "priority_categories": {k: c for k, c in PRIORITY_CATEGORIES},
        "selected_tasks": selected,
        "common_models": common_models,
        "runs": runs,
        "schema_probe_tasks": probe_tasks,
        "single_run_tasks": single_run_tasks,
        "no_run_tasks": no_run_tasks,
        "shortfalls": shortfalls,
        "development_missing_categories": split["development_missing_categories"],
        "runs_status": "provisional_pending_mapping" if pending else "resolved",
        "pending_runs": pending,
        "counts": counts,
        "status": status,
        "ignored_catalog_keys": ignored,
    }
    return split, result, {"purpose": "mapping_probe", "runs": probes}


def write_outputs(out_dir, split: dict, result: dict, probes: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / "split.json"
    if split_path.exists():
        old = json.loads(split_path.read_text(encoding="utf-8"))
        if (old.get("seed"), old.get("development"), old.get("holdout")) != (
            split["seed"], split["development"], split["holdout"]
        ):
            raise SampleError(
                "split_drift: existing split.json differs from the new split; "
                "refusing to overwrite a frozen split (use a new run directory)"
            )
    split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "sample.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "mapping_probes.json").write_text(
        json.dumps(probes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", default=SEED_DEFAULT)
    parser.add_argument("--source", default=None,
                        help="source.json providing repo_id/revision (default: <out>/source.json)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    source_path = Path(args.source) if args.source else out_dir / "source.json"
    identity = None
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        identity = {"repo_id": source["repo_id"], "revision": source["revision"]}

    rows, ignored = load_catalog(args.catalog)
    split, result, probes = build_sample(rows, args.seed, identity=identity)
    result["ignored_catalog_keys"] = sorted(set(result["ignored_catalog_keys"]) | set(ignored))
    result["catalog_sha256"] = _sha256_bytes(Path(args.catalog).read_bytes())
    write_outputs(out_dir, split, result, probes)
    summary = {
        "status": result["status"],
        "runs_status": result["runs_status"],
        "counts": result["counts"],
        "shortfalls": result["shortfalls"],
        "pending_runs": result["pending_runs"],
        "mapping_probes": len(probes["runs"]),
        "common_models": result["common_models"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
