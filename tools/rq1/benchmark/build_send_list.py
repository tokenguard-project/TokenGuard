"""Combine the eight batches' pools, draw the capped label-0 sample, write the list.

Sampling follows model_call-1114/make_lists (stratified by check family,
proportional, minimum 30 per family, seed 1114) with the 11-28 commander
change: total sample capped at 400, not 6.37% of the frame.  The 6.37% number
is written to the stats as a comparison only.

Structural exclusion uses final-1127's replay hits (run old dicts), which is
the structural layer the E line is paired with for this data.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import random
from pathlib import Path

import pilot_lib as L

HERE = Path(__file__).resolve().parent
WORK = L.DATA / "intent"
SEED = 1114
CAP = 400
ORIG_TOTAL = 15700
ORIG_SAMPLE = 1000

HARNESS = {
    "Antigravity": "Antigravity",
    "OpenCode": "OpenCode",
    "Pi": "Pi",
    "Cursor IDE": "Cursor",
    "Copilot IDE": "Copilot",
    "Copilot CLI": "Copilot",
}


def harness_of(stratum):
    if stratum in HARNESS:
        return HARNESS[stratum]
    if stratum.startswith("Codex"):
        return "Codex"
    if stratum.startswith("Claude Code"):
        return "Claude Code"
    return stratum


def allocate(sizes, n, minimum=30):
    total = sum(sizes.values())
    quotas = {}
    small = [f for f, s in sizes.items() if n * s / total < minimum]
    big = [f for f in sizes if f not in small]
    for f in small:
        quotas[f] = min(minimum, sizes[f])
    budget = n - sum(quotas.values())
    infeasible = budget < 0
    if infeasible:
        # The cap wins when the per-family minimum cannot fit (e.g. 14+
        # families x 30 > 400).  Take the largest common floor m < minimum
        # that fits, fill the rest proportionally; the feasible branch above
        # is unchanged (same draw as the pilot).
        quotas = {}
        for m in range(minimum - 1, 0, -1):
            trial = {f: min(sizes[f], max(m, int(n * sizes[f] / total)))
                     for f in sizes}
            if sum(trial.values()) <= n:
                quotas = trial
                break
        if not quotas:
            quotas = {f: min(sizes[f], max(1, int(n * sizes[f] / total)))
                      for f in sizes}
        left = n - sum(quotas.values())
        fracs = {f: n * sizes[f] / total - int(n * sizes[f] / total) for f in sizes}
        for f in sorted(sizes, key=lambda f: -fracs[f]):
            while left > 0 and quotas[f] < sizes[f]:
                quotas[f] += 1
                left -= 1
    if budget > 0 and big:
        big_total = sum(sizes[f] for f in big)
        fracs = {}
        for f in big:
            ideal = budget * sizes[f] / big_total
            quotas[f] = min(sizes[f], int(ideal))
            fracs[f] = ideal - int(ideal)
        left = n - sum(quotas.values())
        for f in sorted(big, key=lambda f: -fracs[f]):
            if left <= 0:
                break
            if quotas[f] < sizes[f]:
                quotas[f] += 1
                left -= 1
    elif budget > 0 and not big:
        for f in sorted(sizes, key=lambda f: -sizes[f]):
            if budget <= 0:
                break
            add = min(sizes[f] - quotas.get(f, 0), budget)
            quotas[f] = quotas.get(f, 0) + add
            budget -= add
    return {f: min(quotas.get(f, 0), sizes[f]) for f in sizes}, infeasible


def main():
    pool = {}
    batch_of = {}
    missing_batches = []
    for batch, conf in L.BATCHES.items():
        d = WORK / "requests" / batch
        if not d.exists():
            missing_batches.append(batch)
            continue
        for gz in sorted(d.glob("*.jsonl.gz")):
            try:
                with gzip.open(gz, "rt", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        row["batch"] = batch
                        pool[row["unit"]] = row
                        batch_of[row["unit"]] = batch
            except (EOFError, OSError, json.JSONDecodeError) as exc:
                print("WARN unreadable", gz, type(exc).__name__, flush=True)
    labels = {}
    labels_by_batch = {}
    for batch, conf in L.BATCHES.items():
        rows = list(csv.DictReader(open(conf["labels"], encoding="utf-8-sig"),
                                   delimiter="\t"))
        for r in rows:
            r["batch"] = batch
            r["harness"] = harness_of(r.get("stratum", ""))
            labels[r["unit"]] = r
        labels_by_batch[batch] = rows

    hits = collections.defaultdict(set)
    done_traces = collections.defaultdict(set)
    for batch, conf in L.BATCHES.items():
        for path in Path(conf["run"]).glob("*.json"):
            if path.name == "run-manifest.json":
                continue
            j = json.loads(path.read_text(encoding="utf-8"))
            done_traces[batch].add(j["trace"])
            hits[batch] |= set(j["old"])

    epos_all = {u: r for u, r in labels.items()
                if r["y"] == "1" and r["type"].startswith("E")}
    epos_in_pool = {u for u in epos_all if u in pool}
    epos_missing = sorted(set(epos_all) - epos_in_pool)

    frame = []          # (batch, unit)
    family_of = {}
    for batch, rows in labels_by_batch.items():
        for r in rows:
            u = r["unit"]
            if r["y"] != "0" or u not in pool or u in hits[batch]:
                continue
            frame.append((batch, u))
            family_of[u] = pool[u]["family"]
    total0 = len(frame)
    n_sample = min(CAP, total0)
    sizes = collections.Counter(family_of[u] for _, u in frame)
    quotas, infeasible = allocate(dict(sizes), n_sample, 30)

    by_family = collections.defaultdict(list)
    for batch, u in frame:
        by_family[family_of[u]].append(u)
    rng = random.Random(SEED)
    sample = []
    for f in sorted(by_family):
        units = sorted(by_family[f])
        rng.shuffle(units)
        take = min(quotas.get(f, 0), len(units))
        sample.extend((u, f) for u in units[:take])
    sample_units = [u for u, _ in sample]

    chosen = {}
    for u in epos_in_pool:
        chosen[u] = "epos"
    for u in sample_units:
        chosen.setdefault(u, "label0")
    out = WORK / "send-list.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for u in sorted(chosen):
            row = dict(pool[u])
            row["cohort"] = chosen[u]
            row["batch"] = batch_of[u]
            row["trace"] = labels.get(u, {}).get("trace_id") or row.get("trace")
            row["label_y"] = labels.get(u, {}).get("y")
            row["label_type"] = labels.get(u, {}).get("type") or ""
            row["harness"] = labels.get(u, {}).get("harness", "")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def cnt(rows, key):
        return dict(collections.Counter(r[key] for r in rows))

    sel = [dict(pool[u], cohort=chosen[u]) for u in chosen]
    frame_bh = collections.Counter(
        (b, labels[u]["harness"]) for b, u in frame)
    sample_bh = collections.Counter(
        (batch_of[u], labels[u]["harness"]) for u in sample_units)
    epos_bh = collections.Counter(
        (r["batch"], r["harness"]) for r in epos_all.values())
    stats = {
        "pool_units": len(pool),
        "batch_traces": {b: len(json.loads(Path(conf["index"]).read_text(encoding="utf-8"))["index"])
                         for b, conf in L.BATCHES.items()},
        "pool_by_batch": dict(collections.Counter(batch_of[u] for u in pool)),
        "label0_frame": total0,
        "label0_frame_by_batch": dict(collections.Counter(b for b, _ in frame)),
        "label0_frame_by_batch_harness": {
            f"{b}|{h}": n for (b, h), n in sorted(frame_bh.items())},
        "sample_by_batch_harness": {
            f"{b}|{h}": n for (b, h), n in sorted(sample_bh.items())},
        "epos_by_batch_harness": {
            f"{b}|{h}": n for (b, h), n in sorted(epos_bh.items())},
        "sample_requested_6_37pct": round(total0 * ORIG_SAMPLE / ORIG_TOTAL),
        "sample_cap": CAP,
        "sample_drawn": len(sample_units),
        "sample_rate_of_frame": round(len(sample_units) / total0, 4) if total0 else None,
        "sample_by_batch": cnt([r for r in sel if r["cohort"] == "label0"], "batch"),
        "sample_by_family": dict(collections.Counter(f for _, f in sample)),
        "family_quotas": {f: quotas.get(f, 0) for f in sorted(by_family)},
        "family_frame": dict(sorted(sizes.items())),
        "min30_infeasible": infeasible,
        "epos_total": len(epos_all),
        "epos_in_pool": len(epos_in_pool),
        "epos_in_pool_by_batch": dict(collections.Counter(
            epos_all[u]["batch"] for u in epos_in_pool)),
        "epos_in_pool_by_batch_harness": {
            f"{b}|{h}": n for (b, h), n in sorted(collections.Counter(
                (epos_all[u]["batch"], epos_all[u]["harness"]) for u in epos_in_pool).items())},
        "epos_all_by_batch": dict(collections.Counter(
            r["batch"] for r in epos_all.values())),
        "epos_missing": epos_missing,
        "epos_by_batch": dict(collections.Counter(epos_all[u]["batch"] for u in epos_all)),
        "send_units": len(chosen),
        "send_by_cohort": dict(collections.Counter(chosen.values())),
        "send_by_batch": cnt(sel, "batch"),
        "send_epos_by_batch": dict(collections.Counter(
            r["batch"] for r in sel if r["cohort"] == "epos")),
        "send_epos_by_batch_harness": {
            f"{b}|{h}": n for (b, h), n in sorted(collections.Counter(
                (r["batch"], labels.get(r["unit"], {}).get("harness", ""))
                for r in sel if r["cohort"] == "epos").items())},
        "send_by_effect": cnt(sel, "effect"),
        "send_chars": sum(r["chars"] for r in sel),
        "send_chars_by_cohort": {
            c: sum(r["chars"] for r in sel if r["cohort"] == c)
            for c in ("epos", "label0")},
        "send_api_units": sum(1 for r in sel if r["effect"] != "read"),
        "send_chars_api": sum(r["chars"] for r in sel if r["effect"] != "read"),
        "missing_batches": missing_batches,
        "traces": sum(len(v) for v in done_traces.values()),
    }
    (WORK / "sample-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
