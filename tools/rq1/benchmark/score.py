r"""Score a structural replay of bench1123 traces against labels (11-25, user: rule/graph layer first, no model).

Counting as in the supplement benchmark (refactor\analysis\len1112\fix1118_score.py):
- units with y = x are not scored; E positives are not in the main score (E needs the model's intent step: own line);
- a unit is a hit when any structural detector judged it; hits that need a model "yes" in the product
  (known_premise with criterion K9, verification_gap) are not hits; a unit whose ONLY hits are such is not scored
  (rule R3 of labels v1.0, refactor\jobs\labels-v10-note.md) and is counted separately;
- scored traces: all replayed traces (main score = traces with at least one positive, like the PPT; also all traces).
Outputs (next to the runs dir, prefix = runs dir name):
  <name>.units.tsv   every scored unit: outcome, harness, stratum, label type, detectors (kind:category), gated?
  printed tables: totals, per harness, per label type (TP/FN), per detector kind (TP/FP), gated hits.
Usage: python -X utf8 score.py <labels.tsv> <runs dir>"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(1 << 30)
labels_p, runs = Path(sys.argv[1]), Path(sys.argv[2])
CRIT = re.compile(r"criteria=([A-Z0-9,]+)")


def gated(r):
    m = CRIT.search(str(r[4] or ""))
    return r[0] == "verification_gap" or (r[0] == "known_premise" and bool(m) and "K9" in m.group(1).split(","))


det, done, run_units = {}, set(), set()
for f in runs.glob("*.json"):
    if f.name == "run-manifest.json":
        continue
    j = json.loads(f.read_text(encoding="utf-8"))
    done.add(j["trace"])
    run_units.update(j["units"])
    for u, rs in j["old"].items():
        det[u] = rs
labels = list(csv.DictReader(open(labels_p, encoding="utf-8"), delimiter="\t"))


def harness(r):
    return (r.get("stratum") or "?").split("/")[0]


rows, not_in_run, e_rows, r3 = [], 0, [], []
for r in labels:
    if r["trace_id"] not in done:
        continue
    if r["unit"] not in run_units and r["unit"] not in det:
        not_in_run += 1
    rs = det.get(r["unit"], [])
    hard = [x for x in rs if not gated(x)]
    soft = [x for x in rs if gated(x)]
    p = bool(hard)
    if r["y"] == "x":
        continue
    if soft and not hard:  # filter rule R3 of labels v1.0 (labels-v10-note.md): only a model-gated path -> not scored
        r3.append((r, soft))
        continue
    if r["y"] == "1" and r["type"].startswith("E"):
        e_rows.append((r, p))
        continue
    y = r["y"] == "1"
    oc = "TP" if y and p else "FP" if p else "FN" if y else "TN"
    rows.append({"unit": r["unit"], "trace_id": r["trace_id"], "outcome": oc, "harness": harness(r), "stratum": r.get("stratum", ""),
                 "label_type": r["type"] if y else "", "detectors": ";".join(sorted({f"{x[0]}:{x[3]}" for x in hard})),
                 "gated_only": ";".join(sorted({x[0] for x in soft})) if soft and not hard else "",
                 "label_evidence": r.get("evidence", "")[:300], "label_reason": r.get("reason", "")[:300]})
pos_traces = {x["trace_id"] for x in rows if x["outcome"] in ("TP", "FN")}
out = runs.parent / f"{runs.name}.units.tsv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, list(rows[0].keys()), delimiter="\t")
    w.writeheader()
    w.writerows(rows)


def pr(c):
    tp, fp, fn = c["TP"], c["FP"], c["FN"]
    p = 100 * tp / (tp + fp) if tp + fp else float("nan")
    r = 100 * tp / (tp + fn) if tp + fn else float("nan")
    return f"pos {tp + fn:5d}  TP {tp:5d}  FP {fp:4d}  FN {fn:4d}  P {p:5.1f}  R {r:5.1f}"


def table(title, key, sel):
    c = collections.defaultdict(collections.Counter)
    for x in rows:
        if sel(x):
            c[key(x)][x["outcome"]] += 1
            c["ALL"][x["outcome"]] += 1
    print(f"\n== {title}")
    for k in sorted(c, key=lambda k: (k != "ALL", -(c[k]["TP"] + c[k]["FN"]))):
        print(f"  {k:22s} {pr(c[k])}")


print(f"replayed traces {len(done)}; labeled units in those traces not seen by the replay: {not_in_run}")
table("traces with a positive (PPT scope), per harness", lambda x: x["harness"], lambda x: x["trace_id"] in pos_traces)
table("all replayed traces, per harness", lambda x: x["harness"], lambda x: True)
table("per stratum (positive traces)", lambda x: x["stratum"], lambda x: x["trace_id"] in pos_traces)
tl = collections.defaultdict(collections.Counter)
for x in rows:
    if x["outcome"] in ("TP", "FN"):
        tl[x["label_type"]][x["outcome"]] += 1
print("\n== label type (recall)")
for k in sorted(tl):
    t = tl[k]
    print(f"  {k:6s} pos {t['TP'] + t['FN']:4d}  TP {t['TP']:4d}  FN {t['FN']:4d}  R {100 * t['TP'] / (t['TP'] + t['FN']):5.1f}")
dk = collections.defaultdict(collections.Counter)
for x in rows:
    if x["outcome"] in ("TP", "FP"):
        for d in {d.split(":")[0] for d in x["detectors"].split(";") if d}:
            dk[d][x["outcome"]] += 1
print("\n== detector kind (precision; a unit counts under each kind that hit it)")
for k in sorted(dk, key=lambda k: -(dk[k]["TP"] + dk[k]["FP"])):
    t = dk[k]
    print(f"  {k:24s} TP {t['TP']:4d}  FP {t['FP']:4d}  P {100 * t['TP'] / (t['TP'] + t['FP']):5.1f}")
g = collections.Counter((";".join(sorted({s[0] for s in soft})), "pos" if r["y"] == "1" and not r["type"].startswith("E") else "E" if r["y"] == "1" else "neg") for r, soft in r3)
print("\n== R3 (labels v1.0 rule): units whose only hit needs a model yes, not scored:", len(r3), dict(g))
ep = collections.Counter(p for _, p in e_rows)
print(f"\n== E positives (own line, model intent step not run): {len(e_rows)}, structurally hit anyway {ep[True]}")
print(f"\nunits table: {out}")
