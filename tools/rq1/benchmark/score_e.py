"""E-line scoring for e-new-1128, following refactor/analysis/score_main.py.

Structural hits: final-1127 replay hits (each batch's run old dicts).  Model
hits: REDUNDANT verdicts whose kind is not intent_violation:v1 (main line);
the violation branch is reported separately.  Label-0 false alarms use the
capped sample and are extrapolated to the batch's label-0 frame.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import re
from pathlib import Path

import pilot_lib as L
from build_send_list import harness_of

HERE = Path(__file__).resolve().parent
WORK = L.DATA / "intent"
ORIG_TOTAL = 15700
CRIT = re.compile(r"criteria=([A-Z0-9,]+)")


def gated_hit(entry):
    """score.py's R3 rule: verification_gap, or known_premise with K9."""
    m = CRIT.search(str(entry[4] or ""))
    return entry[0] == "verification_gap" or (
        entry[0] == "known_premise" and bool(m) and "K9" in m.group(1).split(","))


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, cen - half), min(1.0, cen + half))


def hit_main(r):
    return r is not None and r.get("verdict") == "REDUNDANT" and r.get("kind") != "intent_violation:v1"


def hit_any(r):
    return r is not None and r.get("verdict") == "REDUNDANT"


def main():
    labels = {}
    labels_by_batch = {}
    for batch, conf in L.BATCHES.items():
        rows = list(csv.DictReader(open(conf["labels"], encoding="utf-8-sig"),
                                   delimiter="\t"))
        for r in rows:
            r["batch"] = batch
            r["harness"] = harness_of(r.get("stratum", ""))
        labels_by_batch[batch] = rows
        for r in rows:
            labels[r["unit"]] = r
    hits = collections.defaultdict(set)
    hits_hard = collections.defaultdict(set)
    done = collections.defaultdict(set)
    for batch, conf in L.BATCHES.items():
        for path in Path(conf["run"]).glob("*.json"):
            if path.name == "run-manifest.json":
                continue
            j = json.loads(path.read_text(encoding="utf-8"))
            done[batch].add(j["trace"])
            hits[batch] |= set(j["old"])
            for unit, entries in j["old"].items():
                if any(not gated_hit(x) for x in entries):
                    hits_hard[batch].add(unit)

    results = {}
    if (WORK / "results.jsonl").exists():
        for line in (WORK / "results.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            results[r["unit"]] = r  # last wins
    send_list = [json.loads(l) for l in (WORK / "send-list.jsonl").open(encoding="utf-8")]
    send_by_unit = {r["unit"]: r for r in send_list}
    stats = json.loads((WORK / "sample-stats.json").read_text(encoding="utf-8"))

    red = {u for u, r in results.items() if hit_main(r)}
    red_any = {u for u, r in results.items() if hit_any(r)}
    red_viol = red_any - red

    per_batch = {}
    epos_rows = []
    for batch, rows in labels_by_batch.items():
        epos_all = [r for r in rows if r["y"] == "1" and r["type"].startswith("E")]
        epos_done = [r for r in epos_all if r["trace_id"] in done[batch]]
        not_replayed = [r["unit"] for r in epos_all if r["trace_id"] not in done[batch]]
        units_done = {r["unit"] for r in epos_done}
        st = units_done & hits[batch]
        st_hard = units_done & hits_hard[batch]
        gated_only = st - st_hard
        mt = units_done & red
        mta = units_done & red_any
        tp = st | mt
        tp_hard = st_hard | mt
        epos_r3 = [r for r in epos_done if r["unit"] not in gated_only]
        by_type = collections.defaultdict(lambda: {
            "positives": 0, "structural": 0, "model_adds": 0, "TP": 0,
            "violation_only": 0, "missing_answer": 0, "no_request": 0,
            "cannot_decide": 0, "answered_miss": 0})
        for r in epos_done:
            u, t = r["unit"], r["type"]
            d = by_type[t]
            d["positives"] += 1
            if u in st:
                d["structural"] += 1
            if u in mt and u not in st:
                d["model_adds"] += 1
            if u in tp:
                d["TP"] += 1
                continue
            res = results.get(u)
            if u not in send_by_unit:
                d["no_request"] += 1
            elif res is None or res.get("verdict") is None:
                d["missing_answer"] += 1
            elif res.get("verdict") == "CANNOT_DECIDE":
                d["cannot_decide"] += 1
            elif u in red_viol:
                d["violation_only"] += 1
            else:
                d["answered_miss"] += 1
        # per harness
        by_h = collections.defaultdict(lambda: {
            "positives": 0, "structural": 0, "model_adds": 0, "TP": 0,
            "violation_only": 0})
        for r in epos_done:
            u = r["unit"]
            d = by_h[r["harness"]]
            d["positives"] += 1
            if u in st:
                d["structural"] += 1
            if u in mt and u not in st:
                d["model_adds"] += 1
            if u in tp:
                d["TP"] += 1
            if u in red_viol and u not in tp:
                d["violation_only"] += 1
        per_batch[batch] = {
            "epos_all": len(epos_all),
            "positives": len(epos_done),
            "not_replayed": not_replayed,
            "structural": len(st),
            "model_adds": len(mt - st),
            "TP": len(tp),
            "R": round(100 * len(tp) / len(epos_done), 2) if epos_done else None,
            "TP_with_violation": len(tp | (units_done & red_any)),
            "R_with_violation": round(100 * len(tp | (units_done & red_any)) / len(epos_done), 2)
            if epos_done else None,
            "structural_hard": len(st_hard),
            "gated_only": sorted(gated_only),
            "TP_r3first": len(tp_hard),
            "positives_r3first": len(epos_r3),
            "R_r3first": round(100 * len(tp_hard) / len(epos_r3), 2) if epos_r3 else None,
            "missing_answer": sorted(u for u in units_done
                                     if u not in results or results[u].get("verdict") is None),
            "model_adds_units": sorted(mt - st),
            "by_type": {t: dict(v) for t, v in sorted(by_type.items())},
            "by_harness": {h: dict(v) for h, v in sorted(by_h.items())},
        }
        for r in epos_done:
            u = r["unit"]
            res = results.get(u) or {}
            epos_rows.append({
                "unit": u, "batch": batch, "harness": r["harness"], "type": r["type"],
                "trace": r["trace_id"],
                "structural": "1" if u in st else "",
                "verdict": res.get("verdict") or "",
                "kind": res.get("kind") or "",
                "error": res.get("error") or "",
                "skipped": res.get("skipped") or "",
                "sent": "1" if u in send_by_unit else "",
                "hit_main": "1" if u in tp else "",
                "hit_any": "1" if u in (tp | (units_done & red_any)) else "",
                "evidence": (r.get("evidence") or "").replace("\t", " ").replace("\n", " ")[:300],
                "reason": (res.get("reason") or "").replace("\t", " ").replace("\n", " ")[:300],
            })

    # label-0 sample
    sample_units = [r["unit"] for r in send_list if r["cohort"] == "label0"]
    sample_rows = [(u, results.get(u)) for u in sample_units]
    answered = [(u, r) for u, r in sample_rows if r is not None and r.get("verdict") is not None]
    fp_units = [u for u, r in sample_rows if hit_main(r)]
    fp_units_any = [u for u, r in sample_rows if hit_any(r)]
    n = len(answered)
    rate = len(fp_units) / n if n else 0.0
    lo, hi = wilson(len(fp_units), n)

    def group_rates(keyfn):
        groups = collections.defaultdict(lambda: {"n": 0, "fp": 0, "fp_any": 0, "frame": 0})
        for u, r in answered:
            g = groups[keyfn(u)]
            g["n"] += 1
            if hit_main(r):
                g["fp"] += 1
            if hit_any(r):
                g["fp_any"] += 1
        return groups

    by_batch = group_rates(lambda u: send_by_unit[u]["batch"])
    by_harness = group_rates(lambda u: send_by_unit[u].get("harness") or "")
    by_family = group_rates(lambda u: send_by_unit[u]["family"])

    def frame_lookup(mapping, group):
        return mapping.get(group, 0)

    frame_bh = stats.get("label0_frame_by_batch_harness", {})
    frame_batch = stats.get("label0_frame_by_batch", {})
    frame_family = stats.get("family_frame", {})
    frame_total = stats["label0_frame"]
    out_groups = {}
    for name, groups, frame_map, fmt in (
            ("batch", by_batch, frame_batch, lambda g: g),
            ("harness", by_harness, {}, lambda g: g),
            ("family", by_family, frame_family, lambda g: g)):
        rows = {}
        for g, v in sorted(groups.items()):
            if name == "batch":
                frame = frame_lookup(frame_batch, g)
            elif name == "family":
                frame = frame_lookup(frame_family, g)
            else:
                # keys are "batch|harness" strings in sample-stats.json
                frame = sum(n for k, n in frame_bh.items() if k.split("|", 1)[1] == g)
            r = v["fp"] / v["n"] if v["n"] else 0.0
            r_any = v["fp_any"] / v["n"] if v["n"] else 0.0
            w = wilson(v["fp"], v["n"])
            rows[g] = {
                "sampled": v["n"], "fp": v["fp"], "fp_any": v["fp_any"],
                "rate": round(r, 4), "rate_any": round(r_any, 4),
                "wilson95": [round(w[0], 4), round(w[1], 4)],
                "frame": frame, "extrapolated": round(r * frame, 1),
                "extrapolated_any": round(r_any * frame, 1),
            }
        out_groups[name] = rows

    fam_weighted = sum(
        frame_family.get(f, 0) * (v["fp"] / v["n"])
        for f, v in by_family.items() if v["n"])

    sample = {
        "frame": frame_total,
        "frame_by_batch": frame_batch,
        "sampled": len(sample_units),
        "answered": n,
        "unanswered": len(sample_units) - n,
        "fp": len(fp_units),
        "fp_any": len(fp_units_any),
        "rate": round(rate, 4),
        "rate_any": round(len(fp_units_any) / n, 4) if n else 0.0,
        "wilson95": [round(lo, 4), round(hi, 4)],
        "extrapolated": round(rate * frame_total, 1),
        "extrapolated_95": [round(lo * frame_total, 1), round(hi * frame_total, 1)],
        "extrapolated_any": round(len(fp_units_any) / n * frame_total, 1) if n else 0.0,
        "extrapolated_family_weighted": round(fam_weighted, 1),
        "sample_rate_of_frame": round(len(sample_units) / frame_total, 4) if frame_total else None,
        "rate_6_37pct_would_be": stats.get("sample_requested_6_37pct"),
        "by_batch": out_groups["batch"],
        "by_harness": out_groups["harness"],
        "by_family": out_groups["family"],
    }

    totals = {
        "positives": sum(v["positives"] for v in per_batch.values()),
        "structural": sum(v["structural"] for v in per_batch.values()),
        "model_adds": sum(v["model_adds"] for v in per_batch.values()),
        "TP": sum(v["TP"] for v in per_batch.values()),
        "TP_with_violation": sum(v["TP_with_violation"] for v in per_batch.values()),
    }
    totals["R"] = round(100 * totals["TP"] / totals["positives"], 2) if totals["positives"] else None
    totals["R_with_violation"] = round(
        100 * totals["TP_with_violation"] / totals["positives"], 2) if totals["positives"] else None
    totals["structural_hard"] = sum(v["structural_hard"] for v in per_batch.values())
    totals["gated_only"] = sum(len(v["gated_only"]) for v in per_batch.values())
    totals["TP_r3first"] = sum(v["TP_r3first"] for v in per_batch.values())
    totals["positives_r3first"] = sum(v["positives_r3first"] for v in per_batch.values())
    totals["R_r3first"] = round(100 * totals["TP_r3first"] / totals["positives_r3first"], 2) \
        if totals["positives_r3first"] else None
    by_type_total = collections.defaultdict(lambda: collections.Counter())
    by_harness_total = collections.defaultdict(lambda: collections.Counter())
    for v in per_batch.values():
        for t, d in v["by_type"].items():
            by_type_total[t].update(d)
        for h, d in v["by_harness"].items():
            by_harness_total[h].update(d)

    out = {
        "labels": {"epos_all": sum(v["epos_all"] for v in per_batch.values())},
        "E": {"total": totals,
              "by_batch": per_batch,
              "by_type": {t: dict(v) for t, v in sorted(by_type_total.items())},
              "by_harness": {h: dict(v) for h, v in sorted(by_harness_total.items())}},
        "label0_sample": sample,
        "results": {
            "rows": len(results),
            "errors": dict(collections.Counter(
                (r.get("error") or ("skipped:" + r["skipped"] if r.get("skipped") else "ok"))
                for r in results.values())),
        },
    }
    (WORK / "score.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    with (WORK / "E-detail.tsv").open("w", encoding="utf-8", newline="") as f:
        cols = list(epos_rows[0].keys()) if epos_rows else ["unit"]
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(epos_rows)
    with (WORK / "sample-fp.tsv").open("w", encoding="utf-8", newline="") as f:
        f.write("unit\tbatch\tharness\tfamily\tverdict\tkind\treason\n")
        for u, r in sample_rows:
            if hit_main(r):
                row = send_by_unit[u]
                res = results[u]
                f.write("\t".join([
                    u, row["batch"], row.get("harness", ""), row["family"],
                    str(res.get("verdict")), str(res.get("kind")),
                    (res.get("reason") or "").replace("\t", " ").replace("\n", " ")[:300],
                ]) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
