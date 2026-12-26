#!/usr/bin/env python3
"""Unified scorer for bench-unify-1130 release v1.  Read-only; stdlib only."""
import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path

csv.field_size_limit(1 << 30)
CRIT = re.compile(r"criteria=([A-Z0-9,]+)")
TYPE_MAP = {"F.5": "A.3", "F.2": "B.2", "F.1": "D.2", "F.3": "E.4", "F.4": "E.5", "F.6": "E.6"}

RED_DET_TO_SUBTYPE = {
    "repetition_read": "A.1",
    "web_repeat": "A.1",
    "reply_repeat": "A.1",
    "reply_conditions": "A.1",
    "zero_info_repeat": "A.1",
    "idle_loop": "A.1",
    "noop_write": "B.1",
    "zero_info_undo": "B.1",
    "wrapper_configuration_retry": "C.1",
    "known_premise": "C.2",
    "contract_violation": "C.2",
    "replace_mismatch": "C.2",
    "d1_lines": "D.1",
}

def infer_red_subtype(hard_entries):
    # Priority order: C.1, B.1, C.2, D.1, A.1 (or first mapped detector)
    mapped = []
    for x in hard_entries:
        det_name = x[0] if x else ""
        st = RED_DET_TO_SUBTYPE.get(det_name)
        if st and st not in mapped:
            mapped.append(st)
    if not mapped:
        return "A.1"
    # Choose primary predicted subtype deterministically
    for pref in ("C.1", "C.2", "B.1", "D.1", "A.1"):
        if pref in mapped:
            return pref
    return mapped[0]

BATCH_PARTS = {"pilot", "b1", "b2", "topup", "o3-antigravity", "o3-opencode", "o3-pi", "pi2"}
RESTORE_TP = {
 'gh-native_claude-Mharbulous__ClaudeCustomizations-3797a618-f1dd-4df7-8c2e-6ccf2ece0a7c-m0083c00',
 'gh-native_claude-Someone728__harnessworkshop-7c3e9b15-4a02-4d68-9e51-b83f1c60d7a9-m0018c00',
 'gh-native_claude-drjcf__edaisystems-b603d7fe-7df0-4050-9613-726ccb446ae4-m0045c00',
 'gh-native_claude-drjcf__edaisystems-b603d7fe-7df0-4050-9613-726ccb446ae4-m0051c00',
 'gh-native_claude-schicks__zig-advent-of-code-1a6904f8-2a8c-4105-9311-5f5f2f3224a0-m0044c00',
 'gh-native_claude-schicks__zig-advent-of-code-e672d945-0b5f-4812-8262-93f69b57418c-m0041c00',
 'gh-native_claude-winksaville__iiac-perf.claude-72be7605-6b4f-47be-b724-5da6670416a6-m0285c00'}
RESTORE_TN = {
 'gh-native_claude-monigarr__praxis-b4f45517-f859-49a4-8ea7-c96fbfae3d6d-m0131c00',
 'gh-native_claude-wutongabc__trainium-3e0b8d1c-3339-4668-8029-48df43ee6967-m0045c00',
 'model:gh-native_claude-Mharbulous__ClaudeCustomizations-3797a618-f1dd-4df7-8c2e-6ccf2ece0a7c:m0010',
 'model:gh-native_claude-happysasha18__live-spec-a930d83b-8f64-4d5b-8461-0c0a4d95eece:m0855',
 'model:gh-native_claude-happysasha18__live-spec-a930d83b-8f64-4d5b-8461-0c0a4d95eece:m0859',
 'model:gh-native_claude-happysasha18__live-spec-a930d83b-8f64-4d5b-8461-0c0a4d95eece:m0867',
 'model:gh-native_claude-happysasha18__live-spec-a930d83b-8f64-4d5b-8461-0c0a4d95eece:m0914',
 'model:gh-native_claude-happysasha18__live-spec-a930d83b-8f64-4d5b-8461-0c0a4d95eece:m0939',
 'model:gh-specstory-Gamas27__g8-fair-launchpad-a1334d6f-5672-4098-8568-60821189a257:m0001'}


def read_tsv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def gated(entry):
    m = CRIT.search(str(entry[4] if len(entry) > 4 else ""))
    return entry[0] == "verification_gap" or (entry[0] == "known_premise" and bool(m) and "K9" in m.group(1).split(","))


def det_string(entries):
    return ";".join(sorted({f"{x[0]}:{x[3]}" for x in entries if len(x) > 3}))


def hit_main(r):
    if r is None or r.get("verdict") != "REDUNDANT":
        return False
    if r.get("kind") != "intent_violation:v1":
        return True
    return bool(
        r.get("evidence_status") == "proven"
        and r.get("source_is_user") is True
        and r.get("e_scope_eligible") is True
    )


def part_group(part):
    return "八批" if part in BATCH_PARTS else part


def load_ad_runs(dirs):
    det, done, run_units = {}, set(), set()
    for d in dirs or []:
        for f in Path(d).glob("*.json"):
            if f.name == "run-manifest.json":
                continue
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "trace" not in j or "old" not in j:
                continue
            done.add(j["trace"])
            run_units.update(j.get("units") or [])
            for u, rs in (j.get("old") or {}).items():
                det[u] = rs
    return det, done, run_units


def load_intent(dirs):
    res = {}
    send = []
    stats = {}
    for d in dirs or []:
        d = Path(d)
        for name in ("results.jsonl", "cache-results.jsonl"):
            p = d / name
            if p.exists():
                for line in p.open(encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line)
                        if "unit" in r:
                            res[r["unit"]] = r
        p = d / "send-list.jsonl"
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    send.append(json.loads(line))
        p = d / "sample-stats.json"
        if p.exists():
            stats.update(json.loads(p.read_text(encoding="utf-8")))
    return res, send, stats


def load_low_hits(files):
    hits = collections.defaultdict(list)
    hit_rows = []
    for p in files or []:
        for r in read_tsv(p):
            typ = TYPE_MAP.get(r.get("type", ""), r.get("type", ""))
            hits[r["unit"]].append(typ)
            hit_rows.append((r["unit"], typ, r.get("detector", "")))
    return hits, hit_rows


def score_v1(args):
    release = Path(args.release)
    labels = read_tsv(release / "labels.tsv")
    manifest = read_tsv(release / "manifest.tsv")
    scope_by_key = {(r["trace_id"], r["segment"]): r.get("in_scope", "1") for r in manifest}
    det, done, run_units = load_ad_runs(args.ad_runs)
    res, send, sample_stats = load_intent(args.intent)
    low_hits, low_hit_rows = load_low_hits(args.ineff_hits)
    gate_cache = {}
    if args.cache:
        for line in open(args.cache, encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                a = j.get("old_answer", j)
                if "unit" in a and "group" in a:
                    gate_cache[(a["unit"], a["group"])] = a.get("verdict")
    baseline = {}
    if args.baseline_units:
        baseline = {r["unit"]: r for r in read_tsv(args.baseline_units)}
    baseline_existing = {}
    if args.baseline_existing:
        baseline_existing = {r["unit"]: r for r in read_tsv(args.baseline_existing)}

    counts = collections.Counter()
    unit_rows = []
    missing = collections.Counter()

    def scope_of(r):
        return scope_by_key.get((r["trace_id"], r["segment"]), "1")

    def add_count(r, outcome, typ=None):
        pg = part_group(r["part"]) if scope_of(r) == "1" else "范围外"
        counts[(pg, r["family"], typ if typ is not None else (r["type"] or "<blank>"), r["harness"], outcome)] += 1

    def outrow(r, outcome, detectors=""):
        unit_rows.append({
            "uid": r["uid"], "result": outcome, "detectors": detectors,
            "family": r["family"], "type": r["type"], "type_old": r["type_old"], "trace_id": r["trace_id"],
            "segment": r["segment"], "unit": r["unit"], "part": r["part"], "batch": r.get("batch", ""),
            "in_scope": scope_of(r), "harness": r["harness"], "y": r["y"], "how": r.get("how", ""),
        })

    # Redundancy A-D.  As in score.py, the main score is restricted to traces
    # that contain a scored positive unit (R3/x/E rows do not make a trace positive).
    red_records = []
    for r in labels:
        if r["family"] != "redundancy":
            continue
        if r["y"] == "x":
            outrow(r, "x")
            continue
        if args.original_mode == "baseline" and r["part"] == "原有" and r["unit"] in baseline:
            src = baseline[r["unit"]]
            if src.get("set") == "existing":
                e = baseline_existing.get(r["unit"])
                if e is None:
                    oc = "未判"
                    dets = ""
                else:
                    hit = e.get("outcome") in ("TP", "FP") and e.get("by") in ("structural", "rule", "rule1")
                    dets = "existing:" + (e.get("by") or "")
            else:
                entries = det.get(r["unit"], [])
                hit = any((not gated(x)) or gate_cache.get((r["unit"], "k9" if x[0] == "known_premise" else "vgap"), "").lower() == "yes" for x in entries)
                dets = det_string([x for x in entries if not gated(x)])
            if r["type"] == "A.2":
                hit = False
            if src.get("set") != "existing" or baseline_existing.get(r["unit"]) is not None:
                y = r["y"] == "1"
                oc = "TP" if y and hit else "FP" if hit else "FN" if y else "TN"
            outrow(r, oc, dets)
            red_records.append((r, oc))
            if oc == "未判":
                missing["redundancy"] += 1
            continue
        if r["trace_id"] not in done:
            outrow(r, "未判")
            red_records.append((r, "未判"))
            missing["redundancy"] += 1
            continue
        entries = det.get(r["unit"], [])
        hard = [x for x in entries if not gated(x)]
        soft = [x for x in entries if gated(x)]
        corrected = args.original_mode == "corrected" and r["part"] == "原有"
        if corrected:
            hit = bool(hard)
            if soft:
                # Product semantics for original benchmark: cached model yes can make a gated hit count.
                hit = hit or any((gate_cache.get((r["unit"], "k9" if x[0] == "known_premise" else "vgap")) or "").lower() == "yes" for x in soft)
            y = r["y"] == "1"
            oc = "TP" if y and hit else "FP" if hit else "FN" if y else "TN"
            # Static adjudicated corrections from oldbench-1127 final_scores.json.
            if oc == "FN" and r["unit"] in RESTORE_TP:
                oc = "TP"
            elif oc == "FP" and r["unit"] in RESTORE_TN:
                oc = "TN"
        else:
            if soft and not hard:
                oc = "R3"
                outrow(r, oc, ";".join(sorted({x[0] for x in soft})))
                red_records.append((r, oc))
                continue
            hit = bool(hard)
            y = r["y"] == "1"
            oc = "TP" if y and hit else "FP" if hit else "FN" if y else "TN"
        outrow(r, oc, det_string(hard))
        red_records.append((r, oc))
    pos_traces = {r["trace_id"] for r, oc in red_records if oc in ("TP", "FN")}
    for r, oc in red_records:
        if oc == "未判":
            add_count(r, "未判")
        elif r["part"] == "原有" or r["trace_id"] in pos_traces:
            # oldbench-1127's original-benchmark tables count the whole non-E scope;
            # batch score.py tables use the positive-trace main scope.
            add_count(r, oc)

    # Intent E: positives are recall-scored; negative-side precision comes from the label0 sample.
    for r in labels:
        if r["family"] != "intent":
            continue
        if r["y"] == "x":
            outrow(r, "x")
            continue
        replayed = r["trace_id"] in done
        ans = res.get(r["unit"])
        if (not replayed and ans is None) or (r["part"] == "原有" and ans is None):
            outrow(r, "未判")
            add_count(r, "未判")
            missing["intent"] += 1
            continue
        st = r["unit"] in det
        mr = hit_main(ans)
        if r["y"] == "1":
            oc = "TP" if (st or mr) else "FN"
        else:
            oc = "FP" if (st or mr) else "TN"
        outrow(r, oc, "structural" if st else "")
        add_count(r, oc)

    # Inefficiency: type-specific detector counts exactly as score_v2.py.
    ineff_labels = [r for r in labels if r["family"] == "ineff"]
    by_unit = {r["unit"]: r for r in ineff_labels}
    hit_type_by_unit = collections.defaultdict(set)
    for u, typ, detector in low_hit_rows:
        hit_type_by_unit[u].add(typ)
    # TP/FN from positive labels.
    for r in ineff_labels:
        types = hit_type_by_unit.get(r["unit"], set())
        dets = ";".join(sorted(types))
        if r["y"] == "x":
            outrow(r, "x", dets)
            continue
        if not types:
            oc = "FN" if r["y"] == "1" else "TN"
            outrow(r, oc, dets)
            if r["y"] == "1":
                add_count(r, "FN")
            continue
        if r["y"] == "1":
            oc = "TP" if r["type"] in types else "FN"
            outrow(r, oc, dets)
            add_count(r, oc)
        else:
            oc = "FP"
            outrow(r, oc, dets)
    # score_v2's precision denominator is type-specific selected units:
    # for each hit type, every labelled unit that is not a TP of that same type is FP
    # (this covers y=0, y=x, and units whose positive label is another type).
    # Hits outside the label table are ignored, exactly as score_v2.py does.
    for r in ineff_labels:
        for typ in hit_type_by_unit.get(r["unit"], set()):
            if not (r["y"] == "1" and r["type"] == typ):
                pg = part_group(r["part"])
                counts[(pg, "ineff", typ, r["harness"], "FP")] += 1

    # label0 sample for intent precision.
    sample_rows = []
    for s in send:
        if s.get("cohort") != "label0":
            continue
        ans = res.get(s.get("unit"))
        fp = hit_main(ans)
        sample_rows.append({"harness": s.get("harness") or s.get("harness_guess") or "?", "fp": fp, "answered": ans is not None and ans.get("verdict") is not None})
    sample_by_h = collections.defaultdict(lambda: [0, 0, 0])  # answered, fp, total
    for x in sample_rows:
        a = sample_by_h[x["harness"]]
        a[2] += 1
        if x["answered"]:
            a[0] += 1
            a[1] += 1 if x["fp"] else 0

    # Aggregate count events to class x type x harness, class totals, and three-class total.
    agg = collections.Counter()
    for (part, fam, typ, harness, oc), n in counts.items():
        keys = [
            (part, fam, typ, harness, oc),
            (part, fam, "ALL", harness, oc),
            (part, fam, typ, "ALL", oc),
            (part, fam, "ALL", "ALL", oc),
            (part, "ALL", "ALL", "ALL", oc),
        ]
        if part != "范围外":
            keys += [
                ("全部", fam, typ, harness, oc),
                ("全部", fam, "ALL", "ALL", oc),
                ("全部", "ALL", "ALL", "ALL", oc),
            ]
        for key in keys:
            agg[key] += n

    def metric(part, fam, typ, harness):
        g = lambda oc: agg[(part, fam, typ, harness, oc)]
        tp, fp, fn, tn, r3, unj = g("TP"), g("FP"), g("FN"), g("TN"), g("R3"), g("未判")
        p = tp / (tp + fp) if tp + fp else None
        rr = tp / (tp + fn) if tp + fn else None
        return tp, fp, fn, tn, r3, unj, p, rr

    score_rows = []
    keys = sorted({k[:4] for k in agg}, key=lambda x: (x[0], x[1], x[2], x[3]))
    for part, fam, typ, harness in keys:
        tp, fp, fn, tn, r3, unj, p, rr = metric(part, fam, typ, harness)
        row = {"part": part, "family": fam, "type": typ, "harness": harness,
               "TP": tp, "FP": fp, "FN": fn, "TN": tn, "R3": r3, "未判": unj,
               "P": "" if p is None else f"{p:.6f}", "R": "" if rr is None else f"{rr:.6f}",
               "sample_n": "", "sample_answered": "", "sample_fp": "", "sample_fp_rate": ""}
        if fam in ("intent", "ALL") and typ == "ALL" and part in ("八批", "全部"):
            if harness == "ALL":
                ans = sum(v[0] for v in sample_by_h.values()); fps = sum(v[1] for v in sample_by_h.values()); tot = sum(v[2] for v in sample_by_h.values())
            else:
                ans, fps, tot = sample_by_h.get(harness, [0, 0, 0])
            if tot:
                row.update({"sample_n": tot, "sample_answered": ans, "sample_fp": fps,
                            "sample_fp_rate": "" if not ans else f"{fps/ans:.6f}"})
        score_rows.append(row)

    write_tsv(Path(args.out) / "units.tsv", unit_rows,
              ["uid", "result", "detectors", "family", "type", "type_old", "trace_id", "segment", "unit", "part", "batch", "in_scope", "harness", "y", "how"])
    write_tsv(Path(args.out) / "score.tsv", score_rows,
              ["part", "family", "type", "harness", "TP", "FP", "FN", "TN", "R3", "未判", "P", "R", "sample_n", "sample_answered", "sample_fp", "sample_fp_rate"])
    if args.prev:
        prev_rows = read_tsv(args.prev)
        prev_by_uid = {r.get("uid", ""): r for r in prev_rows if r.get("uid")}
        prev_by_unit = {r.get("unit", ""): r for r in prev_rows if r.get("unit")}
        diffs = []
        for r in unit_rows:
            old = prev_by_uid.get(r["uid"]) or prev_by_unit.get(r["unit"])
            if not old:
                continue
            before = old.get("result") or old.get("outcome") or ""
            if before != r["result"]:
                diffs.append({"uid": r["uid"], "unit": r["unit"], "before": before, "after": r["result"],
                              "family": r["family"], "type": r["type"], "part": r["part"], "harness": r["harness"]})
        write_tsv(Path(args.out) / "diff.tsv", diffs,
                  ["uid", "unit", "before", "after", "family", "type", "part", "harness"])
    meta = {"labels": len(labels), "units_out": len(unit_rows), "missing": dict(missing),
            "ad_traces": len(done), "intent_answers": len(res), "ineff_hit_rows": len(low_hit_rows),
            "sample_label0": len(sample_rows)}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "score-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


# ---------------------------------------------------------------------------
# v2 scoring.  v1 above is frozen: the default entrance must keep producing
# exactly the old score.tsv/units.tsv columns and values.
# ---------------------------------------------------------------------------

V1_TO_F = {"A.3": "F.5", "B.2": "F.2", "D.2": "F.1", "E.4": "F.3",
           "E.5": "F.4", "E.6": "F.6"}
F_TO_V1 = {v: k for k, v in V1_TO_F.items()}
KNOWN_V2_TYPES = {"A.2", "F.1", "F.2", "F.3", "F.4", "F.5", "F.6"}

# 分类2.1 附录D（2026-11-29）的展示编号。来源编号（type/type_old）
# 原样保留；这里只从来源类型派生展示列，多标逐项映射。
APPENDIX_D_TYPES = {
    "A.1": "A.1", "A.2": "A.2", "A.3": "A.3",
    "B.1": "B.1", "B.2": "B.2",
    "C.1": "C.1", "C.2": "C.2",
    "D.1": "D.1", "D.2": "D.2",
    "E.1": "E.1", "E.2": "E.2", "E.3": "E.3",
    "E.4": "E.4", "E.5": "E.5", "E.6": "E.6",
    "F.1": "D.2", "F.2": "B.2", "F.3": "E.4",
    "F.4": "E.5", "F.5": "A.3", "F.6": "E.6",
}
FAMILY_TYPES = {
    "redundancy": {"A.1", "A.2", "B.1", "C.1", "C.2", "D.1"},
    "ineff": {"A.2", "F.1", "F.2", "F.3", "F.4", "F.5", "F.6", "F.7"},
    "intent": {"E.1", "E.2", "E.3"},
}
UNTYPED_TOKENS = {"", "-", "?(no hit)", "未注明", "<blank>"}


def _display_one(family, raw):
    """Return (appendix-D display type, note) for one source type."""
    t = str(raw or "").strip()
    if t in UNTYPED_TOKENS:
        return "", "unannotated" if t else "untyped"
    if t == "F.7":
        return "", "withdrawn_F7"
    notes = []
    if family == "redundancy" and t == "A.2":
        # 2.1 附录A：旧A.2“重复查询”已并入A.1；来源和family保留追溯。
        return "A.1", "historical_redundancy_A.2->A.1"
    expected = FAMILY_TYPES.get(family)
    if expected is not None and canon_type(t) not in expected:
        notes.append("family_mismatch")
    if t in APPENDIX_D_TYPES:
        return APPENDIX_D_TYPES[t], ";".join(notes)
    notes.append("unknown_type")
    return "", ";".join(notes)


def display_types(family, value):
    """Map a (possibly multi-label) source string to appendix-D display types.
    The source string is never modified; untyped/unannotated/withdrawn types
    stay empty rather than being given a fabricated number."""
    displays, notes = [], []
    for part in str(value or "").split(","):
        display, note = _display_one(family, part)
        if display and display not in displays:
            displays.append(display)
        for item in note.split(";"):
            if item and item not in notes:
                notes.append(item)
    return ",".join(displays), ";".join(notes)


COMPLETE_BAD = {"missing", "todo", "pending", "failed", "error", "skipped",
                "0", "no", "false", "未跑", "未完成", "缺回放", "not_run"}


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon_type(value):
    """Canonical low-efficiency type: v2 F.* names; v1 aliases accepted."""
    t = str(value or "").strip()
    if not t:
        return ""
    return V1_TO_F.get(t, t)


def canon_types(values):
    out = []
    for value in values or []:
        for part in str(value).split(","):
            t = canon_type(part)
            if t and t not in out:
                out.append(t)
    return out


def load_gate_cache(path):
    cache = {}
    if not path:
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            j = json.loads(line)
            a = j.get("old_answer", j)
            if "unit" in a and "group" in a:
                cache[(a["unit"], a["group"])] = a.get("verdict")
    return cache


def load_low_hits_v2(files):
    """Return {unit: set(F.*)}, flat rows, F.7 predictions dropped, and hits
    whose unit is not in the label table (ignored, only counted)."""
    hits = collections.defaultdict(set)
    rows = []
    f7 = collections.Counter()
    for p in files or []:
        for r in read_tsv(p):
            unit = r.get("unit", "")
            for raw in str(r.get("type", "")).split(","):
                t = canon_type(raw)
                if not t:
                    continue
                if t == "F.7":
                    f7[unit] += 1
                    continue
                if t not in hits[unit]:
                    hits[unit].add(t)
                    rows.append((unit, t, r.get("detector", "")))
    return hits, rows, f7


def load_complete(path):
    """Completion list. Header optional; required trace_id, optional segment,
    status/completed, units, hits, reason. A blank segment covers every
    segment of that trace. Status is done unless explicitly missing/failed."""
    if not path:
        return None
    p = Path(path)
    lines = p.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        rows = []
    else:
        head = lines[0].lower()
        if "trace_id" in head or head.startswith("trace\t") or "\tsegment" in head:
            with open(p, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
        else:
            rows = [{"trace_id": line.strip()} for line in lines if line.strip()]
    completed, seen, status = set(), set(), {}
    for r in rows:
        trace = (r.get("trace_id") or r.get("trace") or "").strip()
        if not trace:
            continue
        seg = str(r.get("segment", "")).strip()
        raw_status = (r.get("status") or "").strip().lower()
        raw_done = (r.get("completed") or "").strip().lower()
        if raw_done:
            ok = raw_done not in COMPLETE_BAD
        elif raw_status:
            ok = raw_status not in COMPLETE_BAD
        else:
            ok = True
        key = (trace, seg)
        seen.add(key)
        status[key] = raw_status or ("done" if ok else "missing")
        if ok:
            completed.add(key)
    return {"rows": len(rows), "completed": completed, "seen": seen,
            "status": status}


def completion_state(comp, trace, segment):
    """Legacy v2 helper kept for the frozen pre-closure code path."""
    if comp is None:
        return True, "fallback:no-completion-list"
    seg = str(segment)
    if (trace, seg) in comp["completed"] or (trace, "") in comp["completed"]:
        return True, "done"
    if (trace, seg) in comp["seen"] or (trace, "") in comp["seen"]:
        return False, comp["status"].get((trace, seg)) or comp["status"].get((trace, "")) or "missing"
    return False, "not_listed"


# ---------------------------------------------------------------------------
# score-closure-1205: evidence-based completion and strict output contracts.
# A trace/segment "done" row only means the replay was attempted.  A unit-level
# row, a confirmed hit, or a verified source is required before a zero-hit unit
# can be called FN/TN; everything else stays 未判 with a reason.
# ---------------------------------------------------------------------------

SUCCESS_TOKENS = {
    "done", "ok", "success", "completed", "complete", "passed", "1", "yes",
    "true", "完成", "跑完", "已跑", "已完成",
}
FAIL_TOKENS = {
    "missing", "todo", "pending", "failed", "error", "skipped", "0", "no",
    "false", "未跑", "未完成", "缺回放", "not_run", "not-run", "not run",
    "missing_replay", "timeout", "cancelled", "canceled",
}
NO_CASE_TOKENS = {
    "no_case", "no-case", "nocase", "no case", "无case", "无 case",
    "open_authorization", "open-authorization", "openauthorization",
    "no_change", "no-change", "nochange", "no change",
}
CANNOT_TOKENS = {
    "cannot_decide", "cannot-decide", "cannotdecide", "cannot decide",
    "不能判定", "cannot_decide:",
}
MISSING_ANSWER_TOKENS = {
    "missing_answer", "missing-answer", "no_answer", "no-answer", "缺答",
    "答案缺失", "答案未生成", "no_model_answer",
}
PARSE_TOKENS = {
    "parse_failed", "parse-fail", "parse_error", "parse-error", "解析失败",
}
VERDICT_NONE_TOKENS = {
    "verdict_none", "verdict-none", "verdict=none", "verdict is none",
    "none", "null", "无verdict", "no_verdict",
}
HARNESS_ALIASES = {
    "copilot cli": "Copilot",
    "copilot ide": "Copilot",
    "github copilot": "Copilot",
    "cursor ide": "Cursor",
}


def norm_token(value):
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def status_category(token):
    token = norm_token(token)
    if not token:
        return "done"
    if token in SUCCESS_TOKENS or token.startswith("done"):
        return "done"
    if token in NO_CASE_TOKENS or token.startswith("no_case") or token.startswith("no-case"):
        return "no_case"
    if token in CANNOT_TOKENS or token.startswith("cannot_decide") or token.startswith("cannot-decide"):
        return "cannot_decide"
    if token in MISSING_ANSWER_TOKENS or token.startswith("missing_answer") or token.startswith("missing-answer"):
        return "missing_answer"
    if token in PARSE_TOKENS or token.startswith("parse_"):
        return "parse_failed"
    if token in VERDICT_NONE_TOKENS or token.startswith("verdict_none"):
        return "verdict_none"
    if token in FAIL_TOKENS or token.startswith(("failed", "error", "missing", "not_run", "not-run")):
        return "failed"
    return "unknown"


def _ad_run_failed(payload):
    """True when a run JSON explicitly says the replay did not complete.

    Real run files carry verification.cli_completion; older formats only carry
    trace/units/old and stay valid.  A parse failure is handled by the caller.
    """
    def bad_status(value):
        token = norm_token(value)
        return bool(token) and status_category(token) != "done"

    verification = payload.get("verification")
    if isinstance(verification, dict):
        cli = verification.get("cli_completion")
        if cli is not None and str(cli).strip().lower() in (
                "0", "false", "no", "未完成", "未跑", "not_run", "not-run"):
            return True
        for key in ("ok", "success"):
            if verification.get(key) is False:
                return True
        if verification.get("failed") or verification.get("error"):
            return True
        if bad_status(verification.get("status") or verification.get("state")
                      or verification.get("result")):
            return True
    for key in ("ok", "success"):
        if payload.get(key) is False:
            return True
    if payload.get("failed") or payload.get("error"):
        return True
    return bad_status(payload.get("status") or payload.get("state")
                      or payload.get("result"))


def load_ad_runs_v2(dirs):
    """Load AD runs for v2 with per-trace unit coverage.

    A trace is done only when a readable run completed (not explicitly failed)
    and reported at least one unit or prediction.  Every label unit is then
    checked against that trace's own units/old; a global unit union would let
    unrelated traces cover each other.  Hits from a readable but failed run are
    still predictions, but they cannot make a zero-hit unit scoreable.
    """
    det = {}
    traces = {}
    stats = collections.Counter()
    parse_hints, invalid_hints = set(), set()
    for d in dirs or []:
        for f in Path(d).glob("*.json"):
            if f.name == "run-manifest.json":
                continue
            stats["files"] += 1
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                stats["parse_failed_files"] += 1
                parse_hints.add(f.stem)
                continue
            if not isinstance(payload, dict) or "trace" not in payload:
                stats["invalid_files"] += 1
                invalid_hints.add(f.stem)
                continue
            trace = str(payload["trace"])
            t = traces.setdefault(trace, {
                "units": set(), "old": set(), "det": {},
                "files": 0, "ok_runs": 0, "failed_runs": 0,
                "legacy_runs": 0, "empty_runs": 0,
            })
            t["files"] += 1
            old = payload.get("old")
            if not isinstance(old, dict):
                old = {}
            for unit, entries in old.items():
                det[unit] = entries
                t["det"][unit] = entries
            if _ad_run_failed(payload):
                t["failed_runs"] += 1
                stats["failed_runs"] += 1
                continue
            t["ok_runs"] += 1
            stats["ok_runs"] += 1
            if "verification" not in payload:
                t["legacy_runs"] += 1
                stats["legacy_runs"] += 1
            units = payload.get("units")
            if not isinstance(units, list):
                units = []
            t["units"].update(str(u) for u in units)
            t["old"].update(str(u) for u in old)
            if not units and not old:
                t["empty_runs"] += 1
                stats["empty_runs"] += 1
    done = {trace for trace, t in traces.items()
            if t["ok_runs"] and (t["units"] or t["old"])}
    stats["traces"] = len(traces)
    stats["done_traces"] = len(done)
    stats["parse_failed_traces"] = len(parse_hints - set(traces))
    stats["invalid_traces"] = len(invalid_hints - set(traces))
    for key in ("files", "ok_runs", "failed_runs", "legacy_runs", "empty_runs",
                "parse_failed_files", "invalid_files"):
        stats.setdefault(key, 0)
    return {"det": det, "done": done, "traces": traces,
            "parse_hints": parse_hints, "invalid_hints": invalid_hints,
            "stats": dict(stats)}


def ad_unit_state(ad, trace, unit):
    """Per-label AD replay state: (state, miss_reason, done, covered).

    `done` is trace-level replay evidence; `covered` additionally means this
    unit is in that trace's units or old.  A readable hit is always covered,
    even when the run that produced it did not complete.
    """
    trace, unit = str(trace), str(unit)
    t = ad["traces"].get(trace)
    if t is None:
        if trace in ad["parse_hints"]:
            return "parse_failed", "ad_run_parse_failed", False, False
        if trace in ad["invalid_hints"]:
            return "invalid", "ad_run_invalid", False, False
        return "trace_missing", "missing_ad_replay", False, False
    entries = t["det"].get(unit)
    if entries:
        return ("done_hit" if trace in ad["done"] else "hit_only",
                "", trace in ad["done"], True)
    if trace in ad["done"]:
        if unit in t["units"] or unit in t["old"]:
            return "done_no_hit", "", True, True
        return "unit_missing", "ad_unit_missing", True, False
    if t["ok_runs"] and not (t["units"] or t["old"]):
        return "empty", "ad_run_empty", False, False
    if t["failed_runs"]:
        return "failed", "ad_run_failed", False, False
    if trace in ad["parse_hints"]:
        return "parse_failed", "ad_run_parse_failed", False, False
    return "invalid", "ad_run_invalid", False, False


def normalize_harness(value):
    text = str(value or "").strip()
    return HARNESS_ALIASES.get(text.lower(), text)


def classify_unit(unit, calls):
    u = str(unit or "")
    c = str(calls or "")
    if u.startswith("model:") or c.startswith("m"):
        return "reply"
    if c.startswith("e"):
        return "event"
    return "other"


def verify_completion_source(source):
    """A source is verified only when it is a readable JSON that does not say
    the run failed.  Empty/symbolic sources stay 'declared'; path-like sources
    that do not exist are 'missing'.  This is deliberately conservative: a
    fake ok is not accepted, but an old completion list without source is not
    retroactively invalidated."""
    text = str(source or "").strip()
    if not text:
        return "declared"
    p = Path(text)
    if not p.exists():
        if "/" in text or "\\" in text or text.lower().endswith((".json", ".jsonl", ".gz")):
            return "missing"
        return "declared"
    payload = None
    try:
        if p.is_dir():
            return "declared"
        if p.suffix.lower() == ".gz":
            import gzip
            with gzip.open(p, "rt", encoding="utf-8") as f:
                payload = json.load(f)
        elif p.suffix.lower() in (".json", ".jsonl"):
            if p.suffix.lower() == ".jsonl":
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                payload = rows[-1] if rows else {}
            else:
                payload = json.loads(p.read_text(encoding="utf-8"))
        else:
            return "declared"
    except Exception:
        return "unreadable"
    if isinstance(payload, list):
        return "verified"
    if isinstance(payload, dict):
        if payload.get("ok") is False or payload.get("success") is False:
            return "failed"
        if payload.get("failed"):
            return "failed"
        if payload.get("error"):
            return "failed"
        status = status_category(payload.get("status") or payload.get("state") or payload.get("result") or "")
        if status in ("failed", "not_run"):
            return "failed"
        for key in ("returncode", "exit_code", "rc"):
            value = payload.get(key)
            if value not in (None, 0, "0", ""):
                return "failed"
        return "verified"
    return "declared"


def load_complete(path):
    """Load the unit/trace completion list.

    Recognised columns: trace_id/trace, segment, unit, uid, status/outcome,
    completed, stage, source, reason.  A header is optional for legacy lists.
    Rows are kept in order; the resolver picks the most specific row and, at
    equal specificity, the last row (so a retry's final status wins)."""
    if not path:
        return None
    p = Path(path)
    lines = p.read_text(encoding="utf-8-sig").splitlines()
    rows = []
    if lines:
        head = lines[0].lower()
        if "\t" in lines[0] and any(h in head for h in (
                "trace_id", "trace", "segment", "unit", "uid", "status",
                "completed", "stage", "source", "reason", "outcome")):
            with open(p, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
        else:
            rows = [{"trace_id": line.strip()} for line in lines if line.strip()]
    records = []
    by_category = collections.Counter()
    for index, raw in enumerate(rows):
        trace = (raw.get("trace_id") or raw.get("trace") or "").strip()
        if not trace:
            continue
        seg = (raw.get("segment") or "").strip()
        if seg.lower() in ("*", "all", "全部"):
            seg = ""
        unit = (raw.get("unit") or "").strip()
        uid = (raw.get("uid") or "").strip()
        raw_status = raw.get("status") or raw.get("outcome") or ""
        raw_done = raw.get("completed")
        token = norm_token(raw_status)
        if raw_done is not None and str(raw_done).strip() != "":
            done_token = norm_token(raw_done)
            if done_token in ("0", "no", "false", "未完成", "未跑"):
                token = "failed"
            elif done_token in ("1", "yes", "true", "完成"):
                token = token or "done"
        category = status_category(token)
        if token and category == "unknown":
            category = "failed" if token in FAIL_TOKENS else "unknown"
        rec = {
            "index": index, "trace": trace, "segment": seg,
            "unit": unit, "uid": uid, "raw_status": str(raw_status),
            "token": token, "category": category,
            "completed": category == "done",
            "stage": (raw.get("stage") or "").strip(),
            "source": (raw.get("source") or "").strip(),
            "reason": (raw.get("reason") or "").strip(),
        }
        records.append(rec)
        by_category[category] += 1
    unit_idx = collections.defaultdict(list)
    uid_idx = collections.defaultdict(list)
    unit_wild = collections.defaultdict(list)
    uid_wild = collections.defaultdict(list)
    seg_idx = collections.defaultdict(list)
    trace_idx = collections.defaultdict(list)
    for rec in records:
        trace, seg = rec["trace"], rec["segment"]
        if rec["unit"]:
            (unit_idx if seg else unit_wild)[(trace, seg, rec["unit"])].append(rec)
        if rec["uid"]:
            (uid_idx if seg else uid_wild)[(trace, seg, rec["uid"])].append(rec)
        if not rec["unit"] and not rec["uid"]:
            (seg_idx if seg else trace_idx)[(trace, seg) if seg else trace].append(rec)
    return {
        "rows": len(rows), "records": records, "by_category": dict(by_category),
        "unit_idx": unit_idx, "uid_idx": uid_idx,
        "unit_wild": unit_wild, "uid_wild": uid_wild,
        "seg_idx": seg_idx, "trace_idx": trace_idx,
    }


def _latest(records):
    return max(records, key=lambda r: r["index"]) if records else None


def resolve_completion(comp, trace, segment, unit, uid):
    """Resolve one label unit to the most specific/latest completion row.

    Specificity: exact unit+segment (6) > unit with wildcard segment (5) >
    segment row (4) > trace-wide row (3).  A specific failure therefore cannot
    be overwritten by a broader done, while a later unit-level retry can
    override an earlier segment failure."""
    if comp is None:
        return {"state": "no_completion_list", "completed": False,
                "source": "", "stage": "", "reason": "", "record": None,
                "specificity": 0}
    trace = str(trace)
    seg = str(segment)
    unit = str(unit or "")
    uid = str(uid or "")
    candidates = []
    for idx, spec in ((comp["unit_idx"].get((trace, seg, unit)), 6),
                      (comp["uid_idx"].get((trace, seg, uid)), 6),
                      (comp["unit_wild"].get((trace, "", unit)), 5),
                      (comp["uid_wild"].get((trace, "", uid)), 5),
                      (comp["seg_idx"].get((trace, seg)), 4),
                      (comp["trace_idx"].get(trace), 3)):
        rec = _latest(idx or [])
        if rec is not None:
            candidates.append((spec, rec["index"], rec))
    if not candidates:
        return {"state": "not_listed", "completed": False,
                "source": "", "stage": "", "reason": "", "record": None,
                "specificity": 0}
    spec, _, rec = max(candidates, key=lambda x: (x[0], x[1]))
    state = rec["category"]
    completed = state == "done"
    source = rec["source"]
    if state == "done":
        evidence = verify_completion_source(source)
        if evidence == "failed":
            state, completed = "source_failed", False
        elif evidence == "missing":
            state, completed = "source_missing", False
        elif evidence == "unreadable":
            state, completed = "source_unreadable", False
    elif state == "no_case":
        evidence = verify_completion_source(source)
        if evidence in ("failed", "missing", "unreadable"):
            state, completed = "source_" + evidence, False
        elif not source and not rec["reason"]:
            state, completed = "no_case_unverified", False
    return {"state": state, "completed": completed, "source": source,
            "stage": rec["stage"], "reason": rec["reason"], "record": rec,
            "specificity": spec}


def intent_verdict_state(ans):
    """Classify a model answer record.  CANNOT_DECIDE, parse failures and a
    missing verdict are undecided; only a real NOT_REDUNDANT answer is a
    determined negative."""
    if ans is None:
        return "missing_answer"
    if ans.get("error"):
        return "parse_failed"
    verdict = norm_token(ans.get("verdict"))
    if verdict in ("cannot_decide", "cannot-decide", "cannotdecide"):
        return "cannot_decide"
    if verdict in PARSE_TOKENS:
        return "parse_failed"
    if verdict in ("", "none", "null"):
        return "verdict_none"
    if verdict in ("redundant", "not_redundant", "not-redundant"):
        return "answered"
    if verdict in ("error", "failed"):
        return "parse_failed"
    return "unknown_verdict"


def scope_status(manifest_map, r):
    key = (r["trace_id"], str(r["segment"]))
    if key not in manifest_map:
        return "nokey"
    return "in" if str(manifest_map[key]) == "1" else "out"


def effective_part(r, manifest_map):
    status = scope_status(manifest_map, r)
    if status == "nokey":
        return "无键", status
    if status == "out":
        return "范围外", status
    return part_group(r["part"]), status


def write_v2_diff(out, prev_path, unit_rows):
    """Strict UID diff.  Never falls back to a shared unit id: the same unit can
    carry labels in two families and must not be borrowed across families."""
    prev_rows = read_tsv(prev_path)
    prev_by_uid, prev_without_uid = {}, []
    for r in prev_rows:
        uid = r.get("uid", "")
        if uid:
            prev_by_uid[uid] = r
        else:
            prev_without_uid.append(r)
    cur_by_uid = {r["uid"]: r for r in unit_rows if r.get("uid")}
    diffs, added, removed, unmatched = [], [], [], []
    result_changes = desc_only = matched = 0
    for uid, cur in cur_by_uid.items():
        old = prev_by_uid.get(uid)
        if old is None:
            added.append({"uid": uid, "unit": cur.get("unit", ""),
                          "family": cur.get("family", ""), "type": cur.get("type", ""),
                          "result": cur.get("result", ""), "part": cur.get("part", ""),
                          "harness": cur.get("harness", ""),
                          "reason": "not_in_prev"})
            continue
        matched += 1
        before = old.get("result") or old.get("outcome") or ""
        after = cur.get("result", "")
        fields = []
        if before != after:
            fields.append("result")
        for f in ("family", "type", "part", "harness"):
            if str(old.get(f, "")) != str(cur.get(f, "")):
                fields.append(f)
        for f in ("detectors", "pred_types", "masked", "miss_reason"):
            if str(old.get(f, "")) != str(cur.get(f, "")):
                fields.append(f)
        if not fields:
            continue
        rc = before != after
        dc = any(f != "result" for f in fields)
        if rc:
            result_changes += 1
        elif dc:
            desc_only += 1
        diffs.append({
            "uid": uid, "unit": cur.get("unit", ""),
            "family": cur.get("family", ""), "type": cur.get("type", ""),
            "before": before, "after": after,
            "result_changed": "1" if rc else "",
            "desc_changed": "1" if dc else "",
            "changed_fields": ",".join(fields),
            "part": cur.get("part", ""), "harness": cur.get("harness", ""),
            "before_type": old.get("type", ""), "after_type": cur.get("type", ""),
            "before_detectors": old.get("detectors", ""),
            "after_detectors": cur.get("detectors", ""),
            "before_masked": old.get("masked", ""),
            "after_masked": cur.get("masked", ""),
            "before_miss": old.get("miss_reason", ""),
            "after_miss": cur.get("miss_reason", ""),
        })
    for uid, old in prev_by_uid.items():
        if uid not in cur_by_uid:
            removed.append({"uid": uid, "unit": old.get("unit", ""),
                            "family": old.get("family", ""),
                            "type": old.get("type", ""),
                            "result": old.get("result") or old.get("outcome") or "",
                            "part": old.get("part", ""),
                            "harness": old.get("harness", ""),
                            "reason": "not_in_current"})
    for old in prev_without_uid:
        unmatched.append({"uid": "", "unit": old.get("unit", ""),
                          "reason": "prev_without_uid"})
    write_tsv(out / "diff.tsv", diffs,
              ["uid", "unit", "family", "type", "before", "after",
               "result_changed", "desc_changed", "changed_fields", "part",
               "harness", "before_type", "after_type", "before_detectors",
               "after_detectors", "before_masked", "after_masked",
               "before_miss", "after_miss"])
    write_tsv(out / "diff-added.tsv", added,
              ["uid", "unit", "family", "type", "result", "part", "harness", "reason"])
    write_tsv(out / "diff-removed.tsv", removed,
              ["uid", "unit", "family", "type", "result", "part", "harness", "reason"])
    write_tsv(out / "diff-unmatched.tsv", unmatched,
              ["uid", "unit", "reason"])
    return {"diff_matched": matched, "diff_result_changes": result_changes,
            "diff_desc_only": desc_only, "diff_added": len(added),
            "diff_removed": len(removed), "diff_unmatched_prev": len(unmatched)}


def score_v2(args):
    release = Path(args.release)
    labels_p = Path(getattr(args, "labels", None) or release / "labels.tsv")
    manifest_p = Path(getattr(args, "manifest", None) or release / "manifest.tsv")
    labels = read_tsv(labels_p)
    manifest = read_tsv(manifest_p)
    manifest_map = {(r["trace_id"], str(r["segment"])): r.get("in_scope", "1")
                    for r in manifest}
    harness_map = {(r["trace_id"], str(r["segment"])): normalize_harness(r.get("harness", ""))
                   for r in manifest}
    trace_in_scope = collections.defaultdict(bool)
    for (trace, _seg), scope in manifest_map.items():
        if str(scope) == "1":
            trace_in_scope[trace] = True
    ad = load_ad_runs_v2(args.ad_runs)
    det, done = ad["det"], ad["done"]
    res, send, sample_stats = load_intent(args.intent)
    low_hits, low_hit_rows, f7_pred_hits = load_low_hits_v2(args.ineff_hits)
    detector_by_unit = collections.defaultdict(set)
    for unit, _typ, detector in low_hit_rows:
        if detector:
            detector_by_unit[unit].add(detector)
    gate_cache = load_gate_cache(args.cache)
    comp_ineff = load_complete(getattr(args, "ineff_complete", None))
    comp_intent = load_complete(getattr(args, "intent_complete", None))
    mask_mode = getattr(args, "mask_mode", "exclude") or "exclude"
    send_units = {s.get("unit") for s in send if s.get("unit")}

    raw = collections.Counter()
    unit_rows = []
    missing = collections.Counter()
    miss_reasons = collections.Counter()
    unit_kinds = collections.Counter()
    completion_states = collections.Counter()
    ad_cov = collections.Counter()
    ad_cov_reasons = collections.Counter()
    harness_raw = collections.Counter()
    harness_unified = collections.Counter()
    masked_seen = set()

    def harness_of(r):
        raw_h = str(r.get("harness", ""))
        h = harness_map.get((r["trace_id"], str(r["segment"]))) or raw_h
        return normalize_harness(h) or "?"

    def add(part, family, typ, harness, basis, outcome, n=1):
        raw[(part, family, typ or "<blank>", harness, basis, outcome)] += n

    def record_miss(part, family, reason):
        miss_reasons[(part, family, reason or "unknown")] += 1

    def outrow(r, result, detectors="", part=None, masked=False, miss="",
               pred_types="", completion=None, ad_state="", ad_reason=""):
        completion = completion or {}
        kind = classify_unit(r["unit"], r.get("calls", ""))
        unit_kinds[kind] += 1
        raw_h = str(r.get("harness", ""))
        if raw_h:
            harness_raw[raw_h] += 1
        harness_unified[harness_of(r)] += 1
        source_types = r.get("type", "")
        label_display, label_note = display_types(r["family"], source_types)
        pred_display, _ = display_types("ineff", pred_types)
        unit_rows.append({
            "uid": r["uid"], "result": result, "detectors": detectors,
            "family": r["family"], "type": r["type"],
            "type_old": r.get("type_old", ""),
            "trace_id": r["trace_id"], "segment": r["segment"], "unit": r["unit"],
            "part": part if part is not None else r.get("part", ""),
            "batch": r.get("batch", ""),
            "in_scope": manifest_map.get((r["trace_id"], str(r["segment"])), ""),
            "harness": harness_of(r), "y": r["y"], "how": r.get("how", ""),
            "label_types": ",".join(canon_types([r.get("type", "")]))
            if r["family"] == "ineff" else r.get("type", ""),
            "pred_types": pred_types, "masked": "1" if masked else "",
            "miss_reason": miss,
            "completion_state": completion.get("state", ""),
            "completion_source": completion.get("source", ""),
            "completion_stage": completion.get("stage", ""),
            "unit_kind": kind,
            "label_source_types": source_types,
            "label_display_types": label_display,
            "label_display_note": label_note,
            "pred_source_types": pred_types,
            "pred_display_types": pred_display,
            "ad_run_state": ad_state,
            "ad_run_reason": ad_reason,
        })

    # ---- redundancy A-D -------------------------------------------------
    red_records = []
    for r in labels:
        if r["family"] != "redundancy":
            continue
        eff_part, _ = effective_part(r, manifest_map)
        harness = harness_of(r)
        ad_state, ad_reason, _, ad_covered = ad_unit_state(
            ad, r["trace_id"], r["unit"])
        if r["y"] == "x":
            ad_cov["x_labels"] += 1
            outrow(r, "x", part=eff_part, ad_state=ad_state, ad_reason=ad_reason)
            if eff_part not in ("范围外", "无键"):
                add(eff_part, "redundancy", "ALL", harness, "unit", "x")
            continue
        in_scope = eff_part not in ("范围外", "无键")
        if in_scope:
            ad_cov["labels"] += 1
        else:
            ad_cov["out_of_scope_labels"] += 1
        if ad_covered:
            if in_scope:
                ad_cov["covered_hit" if ad_state in ("done_hit", "hit_only")
                       else "covered_no_hit"] += 1
        else:
            if in_scope:
                if ad_reason == "ad_unit_missing":
                    ad_cov["missing_unit"] += 1
                else:
                    ad_cov["not_done"] += 1
                    ad_cov_reasons[ad_reason] += 1
            outrow(r, "未判", part=eff_part, miss=ad_reason,
                   ad_state=ad_state, ad_reason=ad_reason)
            missing["redundancy"] += 1
            record_miss(eff_part, "redundancy", ad_reason)
            red_records.append((r, "未判", eff_part, harness))
            continue
        entries = ad["traces"][r["trace_id"]]["det"].get(r["unit"], [])
        hard = [x for x in entries if not gated(x)]
        soft = [x for x in entries if gated(x)]
        corrected = args.original_mode == "corrected" and r["part"] == "原有"
        ad_kw = {"ad_state": ad_state, "ad_reason": ""}
        if corrected:
            hit = bool(hard)
            if soft:
                hit = hit or any((gate_cache.get((r["unit"], "k9" if x[0] == "known_premise" else "vgap")) or "").lower() == "yes" for x in soft)
            y = r["y"] == "1"
            oc = "TP" if y and hit else "FP" if hit else "FN" if y else "TN"
            if oc == "FN" and r["unit"] in RESTORE_TP:
                oc = "TP"
            elif oc == "FP" and r["unit"] in RESTORE_TN:
                oc = "TN"
        else:
            if soft and not hard:
                outrow(r, "R3", ";".join(sorted({x[0] for x in soft})),
                       part=eff_part, **ad_kw)
                red_records.append((r, "R3", eff_part, harness))
                continue
            hit = bool(hard)
            y = r["y"] == "1"
            oc = "TP" if y and hit else "FP" if hit else "FN" if y else "TN"
        pred_red_sub = infer_red_subtype(hard) if oc == "FP" else ""
        outrow(r, oc, det_string(hard), part=eff_part, pred_types=pred_red_sub, **ad_kw)
        red_records.append((r, oc, eff_part, harness, pred_red_sub))

    pos_traces = {r["trace_id"] for r, oc, p, _h, *_ in red_records
                  if oc in ("TP", "FN") and p not in ("范围外", "无键")}
    for rec in red_records:
        r, oc, eff_part, harness = rec[0], rec[1], rec[2], rec[3]
        pred_red_sub = rec[4] if len(rec) > 4 else ""
        if getattr(args, "exclude_a2", False) and r.get("type") == "A.2":
            continue
        typ = r["type"] or "<blank>"
        if oc == "FP" and typ not in ("A.1", "B.1", "C.1", "C.2", "D.1") and pred_red_sub:
            typ = pred_red_sub
        if (eff_part in ("范围外", "无键") or eff_part == "原有"
                or r["trace_id"] in pos_traces or oc == "未判"):
            add(eff_part, "redundancy", typ, harness, "unit", oc)

    # ---- intent ---------------------------------------------------------
    for r in labels:
        if r["family"] != "intent":
            continue
        eff_part, _ = effective_part(r, manifest_map)
        harness = harness_of(r)
        if r["y"] == "x":
            outrow(r, "x", part=eff_part)
            continue
        entries = det.get(r["unit"], [])
        hard = any(not gated(x) for x in entries)
        soft = any(gated(x) for x in entries) and not hard
        ans = res.get(r["unit"])
        ans_state = intent_verdict_state(ans)
        mr = hit_main(ans)
        mra = bool(ans is not None and ans.get("verdict") == "REDUNDANT")
        cres = resolve_completion(comp_intent, r["trace_id"], r["segment"],
                                  r["unit"], r["uid"])
        state = cres["state"]
        completion_states["intent:" + state] += 1
        if hard or mr:
            oc = "TP" if r["y"] == "1" else "FP"
        elif soft or mra:
            oc = "R3"
        elif ans_state == "answered":
            oc = "FN" if r["y"] == "1" else "TN"
        elif ans_state == "cannot_decide":
            oc, perr = "未判", "cannot_decide"
        elif ans_state == "parse_failed":
            oc, perr = "未判", "parse_failed"
        elif ans_state == "verdict_none":
            oc, perr = "未判", "verdict_none"
        elif ans_state == "unknown_verdict":
            oc, perr = "未判", "unknown_verdict"
        elif state == "no_case":
            oc = "FN" if r["y"] == "1" else "TN"
        elif state in ("cannot_decide", "missing_answer", "parse_failed",
                       "verdict_none", "no_case_unverified",
                       "source_failed", "source_missing", "source_unreadable"):
            oc, perr = "未判", state
        elif state in ("failed", "not_run"):
            oc, perr = "未判", "missing_replay" if state == "failed" else "not_run"
        elif state == "done":
            if r["unit"] in send_units:
                oc, perr = "未判", "missing_answer"
            else:
                oc, perr = "未判", "no_unit_completion"
        elif state == "no_completion_list":
            if r["trace_id"] in done:
                if r["unit"] in send_units:
                    oc, perr = "未判", "missing_answer"
                else:
                    oc, perr = "未判", "no_unit_completion"
            else:
                oc, perr = "未判", "missing_replay"
        else:
            oc, perr = "未判", state
        dets = "structural" if hard else ("soft" if soft else "")
        outrow(r, oc, dets, part=eff_part, miss=perr if oc == "未判" else "",
               completion=cres)
        add(eff_part, "intent", r["type"] or "<blank>", harness, "unit", oc)
        if oc != "R3":
            add(eff_part, "intent", r["type"] or "<blank>", harness, "r3first", oc)
        if oc == "未判":
            missing["intent"] += 1
            record_miss(eff_part, "intent", perr)

    # ---- low efficiency -------------------------------------------------
    ineff_labels = [r for r in labels if r["family"] == "ineff"]
    ineff_units = {r["unit"] for r in ineff_labels}
    hit_units = set(low_hits)
    meta = {"low_hits_unknown_unit": len(hit_units - ineff_units)}
    ad_mask_units = set(det)

    for r in ineff_labels:
        eff_part, _ = effective_part(r, manifest_map)
        harness = harness_of(r)
        raw_type = r.get("type", "")
        label_types = canon_types([raw_type])
        pred = sorted(low_hits.get(r["unit"], set()))
        if getattr(args, "exclude_a2", False):
            pred = [p for p in pred if p != "A.2"]
            if label_types == ["A.2"]:
                outrow(r, "EXCLUDED_A2", part=eff_part, pred_types=",".join(pred))
                continue
            if "A.2" in label_types:
                label_types = [t for t in label_types if t != "A.2"]
        if getattr(args, "exclude_f5", False):
            pred = [p for p in pred if p != "F.5"]
            if label_types == ["F.5"]:
                outrow(r, "EXCLUDED_F5", part=eff_part, pred_types=",".join(pred))
                continue
            if "F.5" in label_types:
                label_types = [t for t in label_types if t != "F.5"]
        pred_text = ",".join(pred)
        det_text = ";".join(sorted(detector_by_unit.get(r["unit"], set())))
        y = r["y"]
        is_domestic = r["part"] == "国产"
        masked = r["unit"] in ad_mask_units
        if "F.7" not in label_types and f7_pred_hits.get(r["unit"]):
            add(eff_part, "ineff", "ALL", harness, "unit", "F7",
                f7_pred_hits[r["unit"]])

        if "F.7" in label_types:
            outrow(r, "F7", part=eff_part, pred_types=pred_text)
            add(eff_part, "ineff", "ALL", harness, "unit", "F7")
            continue
        if y == "x":
            if is_domestic:
                outrow(r, "x", part=eff_part, pred_types=pred_text)
                add(eff_part, "ineff", "ALL", harness, "unit", "x")
                continue
            outrow(r, "FP" if pred else "x", part=eff_part, pred_types=pred_text)
            add(eff_part, "ineff", "ALL", harness, "unit", "x")
            if pred:
                add(eff_part, "ineff", "ALL", harness, "unit", "FP")
            continue

        cres = resolve_completion(comp_ineff, r["trace_id"], r["segment"],
                                  r["unit"], r["uid"])
        state = cres["state"]
        completion_states["ineff:" + state] += 1
        completed = cres["completed"] or state == "no_case"
        if not completed and pred:
            unit_specific_failure = (cres["specificity"] in (5, 6)
                                     and state not in ("not_listed", "no_completion_list"))
            if not unit_specific_failure:
                state, completed = "hit_confirmed", True
                cres = dict(cres)
                cres["state"] = "hit_confirmed"
        if not completed:
            reason = state
            if state == "no_completion_list":
                reason = "no_completion_evidence"
            elif state == "failed":
                reason = cres["reason"] or "failed"
            outrow(r, "未判", part=eff_part, miss=reason,
                   pred_types=pred_text, completion=cres)
            add(eff_part, "ineff", "ALL", harness, "unit", "未判")
            for t in label_types:
                if len(label_types) == 1:
                    add(eff_part, "ineff", t, harness, "single_type", "未判")
                add(eff_part, "ineff", t, harness, "per_label", "未判")
            missing["ineff"] += 1
            record_miss(eff_part, "ineff", reason)
            continue

        if masked:
            masked_seen.add(r["unit"])
            add(eff_part, "ineff", "ALL", harness, "unit", "遮罩")
            for t in label_types:
                if len(label_types) == 1:
                    add(eff_part, "ineff", t, harness, "single_type", "遮罩")
                add(eff_part, "ineff", t, harness, "per_label", "遮罩")
            if mask_mode == "exclude":
                outrow(r, "遮罩", part=eff_part, masked=True,
                       pred_types=pred_text, completion=cres)
                continue

        positive = y == "1"
        if positive:
            hit_any = bool(set(pred) & set(label_types))
            oc = "TP" if hit_any else "FN"
            outrow(r, oc, det_text, part=eff_part, masked=masked,
                   pred_types=pred_text, completion=cres)
            add(eff_part, "ineff", "ALL", harness, "unit", oc)
            if not hit_any and pred:
                add(eff_part, "ineff", "ALL", harness, "unit", "FP")
            if len(label_types) == 1:
                t = label_types[0]
                add(eff_part, "ineff", t, harness, "single_type",
                    "TP" if t in pred else "FN")
                for p in pred:
                    if p != t:
                        add(eff_part, "ineff", p, harness, "single_type", "FP")
            for t in label_types:
                add(eff_part, "ineff", t, harness, "per_label",
                    "TP" if t in pred else "FN")
            for p in pred:
                if p not in label_types:
                    add(eff_part, "ineff", p, harness, "per_label", "FP")
        else:
            oc = "FP" if pred else "TN"
            outrow(r, oc, det_text, part=eff_part, masked=masked,
                   pred_types=pred_text, completion=cres)
            add(eff_part, "ineff", "ALL", harness, "unit", oc)
            if len(label_types) <= 1:
                for p in pred:
                    add(eff_part, "ineff", p, harness, "single_type", "FP")
                if not pred:
                    for t in label_types:
                        add(eff_part, "ineff", t, harness, "single_type", "TN")
            for p in pred:
                add(eff_part, "ineff", p, harness, "per_label", "FP")
            if not pred:
                for t in label_types:
                    add(eff_part, "ineff", t, harness, "per_label", "TN")

    # ---- aggregate ------------------------------------------------------
    agg = collections.Counter()
    for (part, fam, typ, harness, basis, outcome), n in raw.items():
        keys = {(part, fam, typ, harness, basis, outcome)}
        if typ != "ALL":
            keys.add((part, fam, "ALL", harness, basis, outcome))
        if harness != "ALL":
            keys.add((part, fam, typ, "ALL", basis, outcome))
        if typ != "ALL" or harness != "ALL":
            keys.add((part, fam, "ALL", "ALL", basis, outcome))
        if part not in ("范围外", "无键"):
            keys.add(("全部", fam, typ, harness, basis, outcome))
            if typ != "ALL":
                keys.add(("全部", fam, "ALL", harness, basis, outcome))
            if harness != "ALL":
                keys.add(("全部", fam, typ, "ALL", basis, outcome))
            if typ != "ALL" or harness != "ALL":
                keys.add(("全部", fam, "ALL", "ALL", basis, outcome))
        for k in keys:
            agg[k] += n
    extra = collections.Counter()
    for (part, fam, typ, harness, basis, outcome), n in list(agg.items()):
        if (fam != "ALL" and typ == "ALL" and harness == "ALL"
                and basis == "unit" and part != "全部"):
            extra[(part, "ALL", "ALL", "ALL", "unit", outcome)] += n
            if part not in ("范围外", "无键"):
                extra[("全部", "ALL", "ALL", "ALL", "unit", outcome)] += n
    agg.update(extra)

    # label0 sample: deduplicate units, drop out-of-scope traces and non-zero
    # labels, and normalise harness names.
    sample_by_h = collections.defaultdict(lambda: [0, 0, 0, 0])
    sample_seen = set()
    sample_duplicates = sample_out_of_scope = sample_nonzero = 0
    for s in send:
        if s.get("cohort") != "label0":
            continue
        unit = s.get("unit")
        if not unit:
            continue
        label_y = str(s.get("label_y", ""))
        if label_y not in ("", "0", "0.0"):
            sample_nonzero += 1
            continue
        trace = s.get("trace")
        if trace and not trace_in_scope.get(trace, False):
            sample_out_of_scope += 1
            continue
        if unit in sample_seen:
            sample_duplicates += 1
            continue
        sample_seen.add(unit)
        ans = res.get(unit)
        state = intent_verdict_state(ans)
        answered = state in ("answered", "cannot_decide")
        fp = hit_main(ans)
        fp_any = bool(ans is not None and ans.get("verdict") == "REDUNDANT")
        h = normalize_harness(s.get("harness") or s.get("harness_guess") or "?")
        a = sample_by_h[h]
        a[3] += 1
        if answered:
            a[0] += 1
            a[1] += 1 if fp else 0
            a[2] += 1 if fp_any else 0

    def metric(part, fam, typ, harness, basis):
        g = lambda oc: agg[(part, fam, typ, harness, basis, oc)]
        tp, fp, fn, tn = g("TP"), g("FP"), g("FN"), g("TN")
        r3, unj, masked = g("R3"), g("未判"), g("遮罩")
        p = tp / (tp + fp) if tp + fp else None
        if fam == "intent" and basis == "unit":
            r_den = tp + fn + r3
        else:
            r_den = tp + fn
        rr = tp / r_den if r_den else None
        all_den = tp + fn + r3 + unj
        r_all = tp / all_den if all_den else None
        g2 = lambda oc: agg[(part, fam, typ, harness, "r3first", oc)]
        tp2, fn2 = g2("TP"), g2("FN")
        r3_den = tp2 + fn2
        r3_r = tp2 / r3_den if r3_den else None
        return (tp, fp, fn, tn, r3, unj, masked, g("x"), g("F7"),
                tp + fp, r_den, rr, r_all, tp2, r3_den, r3_r)

    score_rows = []
    keys = sorted({k[:5] for k in agg}, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
    for part, fam, typ, harness, basis in keys:
        (tp, fp, fn, tn, r3, unj, masked, xcnt, f7cnt,
         p_den, r_den, rr, r_all, r3_tp, r3_den, r3_r) = metric(
            part, fam, typ, harness, basis)
        if typ == "ALL":
            display, display_note = "ALL", ""
        else:
            display, display_note = display_types(fam, typ)
        row = {"part": part, "family": fam, "type": typ, "harness": harness,
               "basis": basis, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
               "R3": r3, "未判": unj, "遮罩": masked, "x": xcnt, "F7": f7cnt,
               "P": "" if p_den == 0 else f"{tp / p_den:.6f}",
               "R": "" if rr is None else f"{rr:.6f}",
               "P_denom": p_den, "R_denom": r_den,
               "R_all": "" if r_all is None else f"{r_all:.6f}",
               "R3_first_TP": r3_tp if fam == "intent" else "",
               "R3_first_denom": r3_den if fam == "intent" else "",
               "R3_first_R": "" if r3_r is None else f"{r3_r:.6f}",
               "sample_n": "", "sample_answered": "", "sample_fp": "",
               "sample_fp_any": "", "sample_fp_rate": "",
               "source_type": typ, "display_type": display,
               "display_note": display_note}
        if (fam in ("intent", "ALL") and typ == "ALL" and basis == "unit"
                and part in ("八批", "全部")):
            if harness == "ALL":
                ans = sum(v[0] for v in sample_by_h.values())
                fps = sum(v[1] for v in sample_by_h.values())
                fps_any = sum(v[2] for v in sample_by_h.values())
                tot = sum(v[3] for v in sample_by_h.values())
            else:
                ans, fps, fps_any, tot = sample_by_h.get(harness, [0, 0, 0, 0])
            if tot:
                row.update({"sample_n": tot, "sample_answered": ans,
                            "sample_fp": fps, "sample_fp_any": fps_any,
                            "sample_fp_rate": "" if not ans else f"{fps/ans:.6f}"})
        score_rows.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "units.tsv", unit_rows,
              ["uid", "result", "detectors", "family", "type", "type_old",
               "trace_id", "segment", "unit", "part", "batch", "in_scope",
               "harness", "y", "how", "label_types", "pred_types", "masked",
               "miss_reason", "completion_state", "completion_source",
               "completion_stage", "unit_kind", "label_source_types",
               "label_display_types", "label_display_note",
               "pred_source_types", "pred_display_types",
               "ad_run_state", "ad_run_reason"])
    write_tsv(out / "score.tsv", score_rows,
              ["part", "family", "type", "harness", "basis", "TP", "FP", "FN",
               "TN", "R3", "未判", "遮罩", "x", "F7", "P", "R", "P_denom",
               "R_denom", "R_all", "R3_first_TP", "R3_first_denom",
               "R3_first_R", "sample_n", "sample_answered", "sample_fp",
               "sample_fp_any", "sample_fp_rate", "source_type",
               "display_type", "display_note"])

    diff_meta = {}
    if args.prev:
        diff_meta = write_v2_diff(out, args.prev, unit_rows)

    undecided_rows = [
        {"part": part, "family": fam, "miss_reason": reason, "count": n}
        for (part, fam, reason), n in sorted(miss_reasons.items())
    ]
    write_tsv(out / "undecided.tsv", undecided_rows,
              ["part", "family", "miss_reason", "count"])

    scope_counts = collections.Counter(scope_status(manifest_map, r) for r in labels)
    meta.update({
        "version": "v2", "labels": len(labels), "units_out": len(unit_rows),
        "missing": dict(missing), "ad_traces": len(done),
        "ad_run_stats": ad["stats"],
        "ad_unit_coverage": {
            "labels": ad_cov["labels"],
            "x_labels": ad_cov["x_labels"],
            "out_of_scope_labels": ad_cov["out_of_scope_labels"],
            "covered_hit": ad_cov["covered_hit"],
            "covered_no_hit": ad_cov["covered_no_hit"],
            "missing_unit": ad_cov["missing_unit"],
            "not_done": ad_cov["not_done"],
            "not_done_by_reason": dict(ad_cov_reasons),
        },
        "intent_answers": len(res), "ineff_hit_rows": len(low_hit_rows),
        "ineff_hit_units": len(hit_units), "f7_pred_dropped": sum(f7_pred_hits.values()),
        "mask_mode": mask_mode, "masked_units": len(masked_seen),
        "sample_label0": len(sample_seen),
        "sample_duplicates_removed": sample_duplicates,
        "sample_out_of_scope_removed": sample_out_of_scope,
        "sample_nonzero_label_removed": sample_nonzero,
        "scope": dict(scope_counts),
        "ineff_complete": None if comp_ineff is None else comp_ineff["rows"],
        "intent_complete": None if comp_intent is None else comp_intent["rows"],
        "completion_states": dict(completion_states),
        "completion_by_category": {
            "ineff": None if comp_ineff is None else comp_ineff["by_category"],
            "intent": None if comp_intent is None else comp_intent["by_category"],
        },
        "undecided_by_family": dict(missing),
        "undecided_by_reason": {f"{p}|{f}|{m}": n
                                for (p, f, m), n in sorted(miss_reasons.items())},
        "unit_kind": {"reply": unit_kinds["reply"],
                      "event": unit_kinds["event"],
                      "other": unit_kinds["other"]},
        "harness_raw": dict(harness_raw),
        "harness": dict(harness_unified),
        "fingerprints": {
            "labels": sha256_file(labels_p), "manifest": sha256_file(manifest_p),
            "score_all": sha256_file(Path(__file__).resolve()),
        },
    })
    meta.update(diff_meta)
    (out / "score-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


# The old module-level entry used by finalize_fullrun.py and other callers.
score = score_v1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--ad-runs", nargs="*", default=[])
    ap.add_argument("--intent", nargs="*", default=[])
    ap.add_argument("--ineff-hits", nargs="*", default=[])
    ap.add_argument("--cache")
    ap.add_argument("--prev")
    ap.add_argument("--baseline-units")
    ap.add_argument("--baseline-existing")
    ap.add_argument("--original-mode", choices=["strict", "corrected", "baseline"], default="corrected")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--labels")
    ap.add_argument("--manifest")
    ap.add_argument("--ineff-complete")
    ap.add_argument("--intent-complete")
    ap.add_argument("--mask-mode", choices=["wide", "exclude"], default="exclude")
    ap.add_argument("--exclude-a2", action="store_true")
    ap.add_argument("--exclude-f5", action="store_true")
    args = ap.parse_args()
    if args.version == "v2":
        score_v2(args)
    else:
        score_v1(args)


if __name__ == "__main__":
    main()
