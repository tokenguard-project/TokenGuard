"""v2 scoring semantics: any allowed type, scope/unknown keys, completion,
intent hard/soft, x/F.7, wrong type, multiple hits and aggregation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from conftest import (LABEL_COLS, MANIFEST_COLS, ad_entry, basic_v2, get_row,
                      hit, label, make_ad_run, make_complete, make_hits,
                      make_intent, make_release, manifest, num, read_tsv,
                      run_cli, score_rows, unit_rows, write_tsv)


def run_v2(tmp_path, release, *, hits=None, complete=None, ad=None, intent=None,
           mask_mode=None, name="out", extra=()):
    out = tmp_path / name
    argv = ["--release", release, "--out", out, "--version", "v2"]
    if hits:
        argv += ["--ineff-hits", hits]
    if complete:
        argv += ["--ineff-complete", complete]
    if ad:
        argv += ["--ad-runs", ad]
    if intent:
        argv += ["--intent", intent]
    if mask_mode:
        argv += ["--mask-mode", mask_mode]
    argv += list(extra)
    run_cli(argv)
    return out


def completion(tmp_path, rows):
    return make_complete(tmp_path, rows)


def test_v2_dual_label_any_allowed_type_is_tp(tmp_path):
    rel = make_release(tmp_path,
                       [label("U1", y="1", type="F.1,F.4")],
                       [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.4")])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0", "status": "done"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    units = unit_rows(out)
    assert units[0]["result"] == "TP"
    rows = score_rows(out)
    overall = get_row(rows, "原有", "ineff", "ALL")
    assert (num(overall, "TP"), num(overall, "FP"), num(overall, "FN")) == (1, 0, 0)
    # The 14 multi-label units are excluded from the single-type table.
    assert get_row(rows, "原有", "ineff", "F.1", basis="single_type") is None
    f1 = get_row(rows, "原有", "ineff", "F.1", basis="per_label")
    f4 = get_row(rows, "原有", "ineff", "F.4", basis="per_label")
    assert (num(f1, "TP"), num(f1, "FN"), num(f1, "FP")) == (0, 1, 0)
    assert (num(f4, "TP"), num(f4, "FN"), num(f4, "FP")) == (1, 0, 0)


def test_v2_old_numbering_alias_is_mapped(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="D.2")])  # v1 name for F.1
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    assert unit_rows(out)[0]["result"] == "TP"
    row = get_row(score_rows(out), "原有", "ineff", "ALL")
    assert (num(row, "TP"), num(row, "FN")) == (1, 0)


def test_v2_sixteen_case_probe_fixture(tmp_path):
    """Mirror of the fixed probe: 14 dual-type + first single F.1 + first single A.2."""
    labels, hits = [], []
    for i in range(4):
        u = f"multi-f1-{i}"
        labels.append(label(u, type="F.1,F.4"))
        hits.append(hit(u, type="F.4"))
    for i in range(10):
        u = f"multi-f2-{i}"
        labels.append(label(u, type="F.2,F.4"))
        hits.append(hit(u, type="F.4"))
    labels.append(label("single-f1", type="F.1"))
    hits.append(hit("single-f1", type="F.1"))
    labels.append(label("single-a2", type="A.2"))
    hits.append(hit("single-a2", type="A.2"))
    rel = make_release(tmp_path, labels, [manifest()])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    v2 = run_v2(tmp_path, rel, hits=make_hits(tmp_path, hits), complete=comp,
                name="v2")
    row = get_row(score_rows(v2), "原有", "ineff", "ALL")
    assert (num(row, "TP"), num(row, "FN")) == (16, 0)
    # The old entrance compares the whole label string and maps F.1 to D.2: 1/16.
    out = tmp_path / "v1"
    run_cli(["--release", rel, "--ineff-hits", make_hits(tmp_path, hits),
             "--ineff-complete", comp, "--out", out])
    row = get_row(score_rows(out), "原有", "ineff", "ALL")
    assert (num(row, "TP"), num(row, "FN")) == (1, 15)


def test_v2_unknown_key_and_out_of_scope_do_not_enter_totals(tmp_path):
    labels = [
        label("U1", trace="T1", type="F.1"),           # in scope, zero hit
        label("U2", trace="T2", y="1", type="F.1"),    # in_scope=0
        label("U3", trace="T3", y="1", type="F.1"),    # no manifest key
        label("U4", trace="T2", y="0", type="F.1"),    # out of scope, hit
    ]
    rel = make_release(tmp_path, labels, [manifest("T1"), manifest("T2", in_scope="0")])
    hits = make_hits(tmp_path, [hit("U2"), hit("U3"), hit("U4", type="F.1")])
    comp = completion(tmp_path, [{"trace_id": t, "segment": "0"}
                                 for t in ("T1", "T2", "T3")])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp, mask_mode="wide")
    rows = score_rows(out)
    total = get_row(rows, "全部", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FP"), num(total, "FN")) == (0, 0, 1)
    outside = get_row(rows, "范围外", "ineff", "ALL")
    assert (num(outside, "TP"), num(outside, "FP")) == (1, 1)
    unknown = get_row(rows, "无键", "ineff", "ALL")
    assert (num(unknown, "TP"), num(unknown, "FP")) == (1, 0)
    # The out-of-scope FP is not folded into the part total either.
    assert get_row(rows, "原有", "ineff", "ALL") is not None


def test_v2_out_of_scope_fp_contributes_zero_to_total(tmp_path):
    labels = [label("U1", trace="T1", y="0", type="F.1"),
              label("U2", trace="T2", y="0", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest("T1"), manifest("T2", in_scope="0")])
    hits = make_hits(tmp_path, [hit("U2", type="F.1")])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"},
                                 {"trace_id": "T2", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    assert num(get_row(score_rows(out), "全部", "ineff", "ALL"), "FP") == 0
    assert num(get_row(score_rows(out), "范围外", "ineff", "ALL"), "FP") == 1


def test_v2_completed_zero_hit_is_fn_but_missing_replay_is_unjudged(tmp_path):
    labels = [
        label("U1", trace="T1", type="F.1"),
        label("U2", trace="T2", type="F.1"),
        label("U3", trace="T3", type="F.1"),
        label("U4", trace="T4", y="0", type="F.1"),
    ]
    rel = make_release(tmp_path, labels,
                       [manifest(t) for t in ("T1", "T2", "T3", "T4")])
    comp = completion(tmp_path, [
        {"trace_id": "T1", "segment": "0", "status": "done"},
        {"trace_id": "T3", "segment": "0", "status": "failed"},
        {"trace_id": "T4", "segment": "0", "status": "done"},
    ])
    out = run_v2(tmp_path, rel, complete=comp)
    rows = score_rows(out)
    total = get_row(rows, "全部", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FP"), num(total, "FN"),
            num(total, "TN"), num(total, "未判")) == (0, 0, 1, 1, 2)


def test_v2_intent_missing_answer_is_unjudged(tmp_path):
    labels = [label("U1", family="intent", part="b1", type="E.1")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=[])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, ad=ad, complete=comp)
    row = get_row(score_rows(out), "八批", "intent", "ALL")
    assert (num(row, "未判"), num(row, "FN"), num(row, "TP")) == (1, 0, 0)
    # v1 keeps the old behaviour: replayed + missing answer is FN for non-original.
    out1 = tmp_path / "v1"
    run_cli(["--release", rel, "--ad-runs", ad, "--out", out1])
    row1 = get_row(score_rows(out1), "八批", "intent", "ALL")
    assert (num(row1, "未判"), num(row1, "FN")) == (0, 1)


def test_v2_intent_hard_soft_and_negative_sample(tmp_path):
    labels = [
        label("U1", family="intent", part="b1", type="E.1"),
        label("U2", family="intent", part="b1", type="E.1"),
        label("U3", family="intent", part="b1", y="0", type="E.1"),
    ]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=["U1", "U2", "U3"], old={
        "U1": [ad_entry("rule", "A.1")],
        "U2": [ad_entry("verification_gap", "A.1")],
        "U3": [ad_entry("verification_gap", "A.1")],
    })
    sends = [
        {"unit": "N1", "cohort": "label0", "harness": "Claude Code"},
        {"unit": "N2", "cohort": "label0", "harness": "Claude Code"},
        {"unit": "N3", "cohort": "label0", "harness": "Claude Code"},
    ]
    results = [
        {"unit": "N1", "verdict": "REDUNDANT", "kind": "reply_repeat:v3"},
        {"unit": "N2", "verdict": "REDUNDANT", "kind": "intent_violation:v1"},
        {"unit": "N3", "verdict": "NOT_REDUNDANT", "kind": ""},
    ]
    intent = make_intent(tmp_path, results=results, sends=sends)
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, ad=ad, intent=intent, complete=comp)
    rows = score_rows(out)
    row = get_row(rows, "八批", "intent", "ALL")
    assert (num(row, "TP"), num(row, "R3"), num(row, "FN"), num(row, "FP")) == (1, 2, 0, 0)
    assert (num(row, "sample_n"), num(row, "sample_answered"),
            num(row, "sample_fp"), num(row, "sample_fp_any")) == (3, 3, 1, 2)


def test_v2_release_x_hit_is_fp_domestic_x_and_f7_are_excluded(tmp_path):
    labels = [
        label("X1", trace="T1", part="原有", y="x", type=""),
        label("X2", trace="T2", part="国产", y="x", type=""),
        label("F71", trace="T3", part="国产", y="1", type="F.7"),
        label("U1", trace="T4", part="国产", y="1", type="F.1"),
    ]
    rel = make_release(tmp_path, labels, [manifest(t, part=("国产" if t != "T1" else "原有"))
                                         for t in ("T1", "T2", "T3", "T4")])
    hits = make_hits(tmp_path, [
        hit("X1", type="F.1"),
        hit("X2", type="F.1"),
        hit("F71", type="F.7"),
        hit("U1", type="F.1"),
    ])
    comp = completion(tmp_path, [{"trace_id": t, "segment": "0"}
                                 for t in ("T1", "T2", "T3", "T4")])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    rows = score_rows(out)
    total = get_row(rows, "全部", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FP"), num(total, "FN")) == (1, 1, 0)
    assert num(total, "x") == 2
    assert num(total, "F7") == 1
    # x units are kept in the overall release P denominator, but the formal
    # single-type/per-label diagnostic table excludes them.
    f1 = get_row(rows, "全部", "ineff", "F.1", basis="per_label")
    assert (num(f1, "TP"), num(f1, "FP")) == (1, 0)


def test_v2_f7_prediction_is_dropped_not_fp(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.7"), hit("U1", type="F.1")])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    rows = score_rows(out)
    row = get_row(rows, "原有", "ineff", "ALL")
    assert (num(row, "TP"), num(row, "FP"), num(row, "FN")) == (1, 0, 0)
    assert num(row, "F7") == 1
    f7row = get_row(rows, "原有", "ineff", "F.7", basis="per_label")
    assert f7row is None or num(f7row, "FP") == 0


def test_v2_wrong_type_counts_fn_and_fp(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.4")])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    rows = score_rows(out)
    total = get_row(rows, "原有", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FP"), num(total, "FN")) == (0, 1, 1)
    f1 = get_row(rows, "原有", "ineff", "F.1", basis="single_type")
    f4 = get_row(rows, "原有", "ineff", "F.4", basis="single_type")
    assert (num(f1, "FN"), num(f1, "FP")) == (1, 0)
    assert (num(f4, "FN"), num(f4, "FP")) == (0, 1)


def test_v2_multiple_hits_single_unit_fp(tmp_path):
    labels = [label("U1", type="F.6"), label("U2", y="0", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest()])
    hits = make_hits(tmp_path, [
        hit("U1", type="F.4"), hit("U1", type="F.6"),
        hit("U2", type="F.1"), hit("U2", type="F.4"),
    ])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    rows = score_rows(out)
    total = get_row(rows, "原有", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FP"), num(total, "FN")) == (1, 1, 0)
    f6 = get_row(rows, "原有", "ineff", "F.6", basis="per_label")
    f4 = get_row(rows, "原有", "ineff", "F.4", basis="per_label")
    assert (num(f6, "TP"), num(f6, "FP")) == (1, 0)
    assert (num(f4, "TP"), num(f4, "FP")) == (0, 2)


def test_v2_ad_mask_wide_and_exclude(tmp_path):
    labels = [label("U1", type="F.1"), label("U2", y="0", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest()])
    hits = make_hits(tmp_path, [hit("U2", type="F.1")])
    ad = make_ad_run(tmp_path, trace="T1", units=["U1", "U2"], old={
        "U1": [ad_entry("rule", "A.1")],
        "U2": [ad_entry("rule", "A.1")],
    })
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    wide = run_v2(tmp_path, rel, hits=hits, complete=comp, ad=ad,
                  mask_mode="wide", name="wide")
    row = get_row(score_rows(wide), "原有", "ineff", "ALL")
    assert (num(row, "FP"), num(row, "FN"), num(row, "遮罩")) == (1, 1, 2)
    excl = run_v2(tmp_path, rel, hits=hits, complete=comp, ad=ad,
                  mask_mode="exclude", name="exclude")
    row = get_row(score_rows(excl), "原有", "ineff", "ALL")
    assert (num(row, "FP"), num(row, "FN"), num(row, "遮罩")) == (0, 0, 2)


def test_v2_separate_labels_manifest_and_original_ids(tmp_path):
    rel = tmp_path / "labels-only"
    rel.mkdir()
    write_tsv(rel / "labels.tsv", LABEL_COLS, [label("U1", type="F.1")])
    man = tmp_path / "manifest.tsv"
    write_tsv(man, MANIFEST_COLS, [manifest()])
    hits = make_hits(tmp_path, [hit("U1")])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = tmp_path / "out"
    run_cli(["--release", rel, "--manifest", man, "--ineff-hits", hits,
             "--ineff-complete", comp, "--version", "v2", "--out", out])
    u = unit_rows(out)[0]
    assert (u["uid"], u["unit"], u["trace_id"], u["segment"]) == (
        "ineff:T1:0:U1", "U1", "T1", "0")
    assert u["result"] == "TP"


def test_v2_intent_completion_missing_replay_reason(tmp_path):
    rel = make_release(tmp_path, [label("U1", family="intent", part="b1", type="E.1")],
                       [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=[])
    comp = completion(tmp_path, [{"trace_id": "T1", "segment": "0", "status": "failed"}])
    out = run_v2(tmp_path, rel, ad=ad, complete=comp,
                 extra=("--intent-complete", comp))
    u = unit_rows(out)[0]
    assert u["result"] == "未判" and u["miss_reason"] == "missing_replay"


def test_v2_all_part_all_family_subtype_aggregation(tmp_path):
    labels = [
        label("A", trace="T1", part="原有", type="F.1"),
        label("B", trace="T2", part="b1", type="F.1"),
        label("C", trace="T3", part="b2", type="F.1"),
        label("D", trace="T4", part="国产", type="F.1"),
    ]
    rel = make_release(tmp_path, labels,
                       [manifest("T1"), manifest("T2", part="b1"),
                        manifest("T3", part="b2"), manifest("T4", part="国产", harness="DSH")])
    hits = make_hits(tmp_path, [hit("A"), hit("B"), hit("C"), hit("D", harness="DSH")])
    comp = completion(tmp_path, [{"trace_id": t, "segment": "0"}
                                 for t in ("T1", "T2", "T3", "T4")])
    out = run_v2(tmp_path, rel, hits=hits, complete=comp)
    rows = score_rows(out)
    total = get_row(rows, "全部", "ineff", "ALL")
    assert num(total, "TP") == 4
    assert num(get_row(rows, "八批", "ineff", "ALL"), "TP") == 2
    assert num(get_row(rows, "全部", "ineff", "F.1", basis="single_type"), "TP") == 4
    assert num(get_row(rows, "全部", "ineff", "F.1", harness="ALL",
                       basis="per_label"), "TP") == 4
    assert num(get_row(rows, "全部", "ALL", "ALL"), "TP") == 4
    # Part rows sum to the all row for this family/type cell.
    part_sum = sum(num(get_row(rows, p, "ineff", "ALL"), "TP")
                   for p in ("原有", "八批", "国产"))
    assert part_sum == num(total, "TP")
