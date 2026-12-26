"""AD completion: a done trace must cover the label unit.

`load_ad_runs` records trace-level done plus a unit list.  A label unit that is
absent from that trace's units/old has no replay evidence and must stay 未判
with an explicit reason instead of becoming FN/TN.  Covered no-hit units stay
scoreable, real hits stay confirmed, and failed/parse/empty runs never count as
done.  These tests are synthetic except for the frozen domestic probe in the
job directory; no trace body is used.
"""
from __future__ import annotations

import csv
import json

from conftest import (ad_entry, get_row, label, make_release, manifest, num,
                      read_tsv, run_cli, score_rows, unit_rows)


def run_v2(tmp_path, release, ad, *, name="out", extra=()):
    out = tmp_path / name
    argv = ["--release", release, "--out", out, "--version", "v2"]
    if isinstance(ad, (list, tuple)):
        argv += ["--ad-runs", *map(str, ad)]
    else:
        argv += ["--ad-runs", str(ad)]
    argv += list(extra)
    run_cli(argv)
    return out


def write_run(tmp_path, payload, *, name, text=None, dirname="ad-runs"):
    d = tmp_path / dirname
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(text if text is not None
                 else json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def meta(out):
    return json.loads((out / "score-meta.json").read_text(encoding="utf-8"))


def by_unit(out):
    return {u["unit"]: u for u in unit_rows(out)}


def total(rows, part="全部"):
    return get_row(rows, part, "redundancy", "ALL", basis="unit")


def test_ad_missing_unit_positive_and_negative_are_unjudged(tmp_path):
    labels = [label("P", family="redundancy", type="A.1", y="1"),
              label("N", family="redundancy", type="A.1", y="0")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["OTHER"], "old": {}},
                   name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert units["P"]["result"] == "未判"
    assert units["N"]["result"] == "未判"
    assert units["P"]["miss_reason"] == "ad_unit_missing"
    assert units["N"]["miss_reason"] == "ad_unit_missing"
    assert units["P"]["ad_run_state"] == "unit_missing"
    assert units["N"]["ad_run_state"] == "unit_missing"
    row = total(score_rows(out))
    assert (num(row, "TP"), num(row, "FP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (0, 0, 0, 0, 2)
    cov = meta(out)["ad_unit_coverage"]
    assert cov["labels"] == 2
    assert cov["missing_unit"] == 2
    assert cov["covered_no_hit"] == 0


def test_ad_covered_no_hit_and_hit_are_scored(tmp_path):
    labels = [label("PNO", family="redundancy", type="A.1", y="1"),
              label("NNO", family="redundancy", type="A.1", y="0"),
              label("HIT", family="redundancy", type="A.1", y="1")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["PNO", "NNO", "HIT"],
                              "old": {"HIT": [ad_entry("rule", "A.1")]}},
                   name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert units["PNO"]["result"] == "FN"
    assert units["NNO"]["result"] == "TN"
    assert units["HIT"]["result"] == "TP"
    assert units["PNO"]["ad_run_state"] == "done_no_hit"
    assert units["NNO"]["ad_run_state"] == "done_no_hit"
    assert units["HIT"]["ad_run_state"] == "done_hit"
    row = total(score_rows(out))
    assert (num(row, "TP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (1, 1, 1, 0)
    cov = meta(out)["ad_unit_coverage"]
    assert (cov["covered_no_hit"], cov["covered_hit"], cov["missing_unit"]) == (
        2, 1, 0)


def test_ad_empty_run_is_not_done(tmp_path):
    labels = [label("P", family="redundancy", type="A.1", y="1"),
              label("N", family="redundancy", type="A.1", y="0")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1", "units": [], "old": {}}, name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert {units[u]["result"] for u in ("P", "N")} == {"未判"}
    assert {units[u]["miss_reason"] for u in ("P", "N")} == {"ad_run_empty"}
    row = total(score_rows(out))
    assert (num(row, "FN"), num(row, "TN"), num(row, "未判")) == (0, 0, 2)
    assert meta(out)["ad_run_stats"]["empty_runs"] == 1


def test_ad_explicit_failed_and_parse_failure_not_done(tmp_path):
    labels = [label("F", family="redundancy", type="A.1", trace="TF", y="1"),
              label("S", family="redundancy", type="A.1", trace="TS", y="0"),
              label("P", family="redundancy", type="A.1", trace="TP", y="1")]
    rel = make_release(tmp_path, labels,
                       [manifest("TF"), manifest("TS"), manifest("TP")])
    d = tmp_path / "ad-runs"
    d.mkdir()
    (d / "TF.json").write_text(json.dumps({
        "trace": "TF", "units": ["F"], "old": {},
        "verification": {"cli_completion": False, "part": "norm"}},
        ensure_ascii=False), encoding="utf-8")
    (d / "TS.json").write_text(json.dumps({
        "trace": "TS", "units": ["S"], "old": {}, "status": "failed"}),
        encoding="utf-8")
    (d / "TP.json").write_text("{not json", encoding="utf-8")
    out = run_v2(tmp_path, rel, d)
    units = by_unit(out)
    assert units["F"]["result"] == "未判"
    assert units["F"]["miss_reason"] == "ad_run_failed"
    assert units["S"]["result"] == "未判"
    assert units["S"]["miss_reason"] == "ad_run_failed"
    assert units["P"]["result"] == "未判"
    assert units["P"]["miss_reason"] == "ad_run_parse_failed"
    row = total(score_rows(out))
    assert (num(row, "FN"), num(row, "TN"), num(row, "未判")) == (0, 0, 3)
    stats = meta(out)["ad_run_stats"]
    assert stats["failed_runs"] == 2
    assert stats["parse_failed_files"] == 1


def test_ad_old_format_run_without_verification_is_done(tmp_path):
    labels = [label("P", family="redundancy", type="A.1", y="1"),
              label("N", family="redundancy", type="A.1", y="0")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["P", "N"], "old": {}},
                   name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert units["P"]["result"] == "FN"
    assert units["N"]["result"] == "TN"
    assert units["P"]["ad_run_state"] == "done_no_hit"
    assert meta(out)["ad_run_stats"]["legacy_runs"] == 1


def test_ad_legacy_old_only_hit_and_missing_neighbour(tmp_path):
    labels = [label("HIT", family="redundancy", type="A.1", y="1"),
              label("MISS", family="redundancy", type="A.1", y="1")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1",
                              "old": {"HIT": [ad_entry("rule", "A.1")]}},
                   name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert units["HIT"]["result"] == "TP"
    assert units["MISS"]["result"] == "未判"
    assert units["MISS"]["miss_reason"] == "ad_unit_missing"
    assert units["MISS"]["ad_run_state"] == "unit_missing"


def test_ad_same_trace_multi_segment_is_unit_localized(tmp_path):
    labels = [label("U0", family="redundancy", type="A.1", trace="T1",
                    segment="0", y="1"),
              label("U1", family="redundancy", type="A.1", trace="T1",
                    segment="1", y="1")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1", segment="0"), manifest("T1", segment="1")])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["U0"], "old": {}},
                   name="T1")
    out = run_v2(tmp_path, rel, ad)
    units = by_unit(out)
    assert units["U0"]["result"] == "FN"
    assert units["U1"]["result"] == "未判"
    assert units["U1"]["miss_reason"] == "ad_unit_missing"
    # The same trace-level run covering both units scores both.
    out2 = run_v2(tmp_path, rel, write_run(
        tmp_path, {"trace": "T1", "units": ["U0", "U1"], "old": {}},
        name="T1", dirname="ad-runs-both"), name="both")
    assert {u["result"] for u in unit_rows(out2)} == {"FN"}


def test_ad_duplicate_run_dirs_do_not_double_count(tmp_path):
    labels = [label("U1", family="redundancy", type="A.1", y="1"),
              label("U2", family="redundancy", type="A.1", y="0")]
    rel = make_release(tmp_path, labels, [manifest()])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["U1"], "old": {}},
                   name="T1")
    out = run_v2(tmp_path, rel, [str(ad), str(ad)], extra=())
    cov = meta(out)["ad_unit_coverage"]
    assert (cov["labels"], cov["covered_no_hit"], cov["missing_unit"]) == (
        2, 1, 1)
    assert (cov["covered_no_hit"] + cov["covered_hit"]
            + cov["missing_unit"] + cov["not_done"]) == cov["labels"]
    assert meta(out)["ad_run_stats"]["traces"] == 1
    assert meta(out)["ad_run_stats"]["done_traces"] == 1


def test_ad_hit_in_failed_run_confirms_only_that_unit(tmp_path):
    labels = [label("HIT", family="redundancy", type="A.1", y="1"),
              label("MISS", family="redundancy", type="A.1", y="1")]
    rel = make_release(tmp_path, labels, [manifest()])
    d = tmp_path / "ad-runs"
    d.mkdir()
    (d / "T1.json").write_text(json.dumps({
        "trace": "T1", "units": ["HIT", "MISS"],
        "old": {"HIT": [ad_entry("rule", "A.1")]},
        "verification": {"cli_completion": False, "part": "norm"}},
        ensure_ascii=False), encoding="utf-8")
    out = run_v2(tmp_path, rel, d)
    units = by_unit(out)
    assert units["HIT"]["result"] == "TP"
    assert units["HIT"]["ad_run_state"] == "hit_only"
    assert units["MISS"]["result"] == "未判"
    assert units["MISS"]["miss_reason"] == "ad_run_failed"
    assert units["MISS"]["ad_run_state"] == "failed"


def test_ad_missing_unit_does_not_block_ineff_or_intent(tmp_path):
    labels = [label("R", family="redundancy", type="A.1", y="1"),
              label("I", family="ineff", type="F.1", trace="T1", y="1"),
              label("E", family="intent", type="E.1", trace="T1", y="1")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1", part="原有")])
    ad = write_run(tmp_path, {"trace": "T1", "units": ["SOMETHING_ELSE"],
                              "old": {}}, name="T1")
    comp_cols = ["trace_id", "segment", "unit", "uid", "status", "completed",
                 "stage", "source", "reason", "outcome"]
    comp = tmp_path / "ineff-complete.tsv"
    with open(comp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, comp_cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow({"trace_id": "T1", "segment": "0", "status": "done",
                    "unit": "", "uid": "", "completed": "", "stage": "",
                    "source": "", "reason": "", "outcome": ""})
    icomp = tmp_path / "intent-complete.tsv"
    with open(icomp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, comp_cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow({"trace_id": "T1", "segment": "0", "status": "no_case",
                    "unit": "E", "uid": "", "completed": "", "stage": "",
                    "source": "", "reason": "normal:no_case",
                    "outcome": "no_case"})
    out = run_v2(tmp_path, rel, ad,
                 extra=("--ineff-complete", str(comp),
                        "--intent-complete", str(icomp)))
    units = by_unit(out)
    assert units["R"]["result"] == "未判"
    assert units["R"]["miss_reason"] == "ad_unit_missing"
    assert units["I"]["result"] == "FN"
    assert units["E"]["result"] == "FN"
    assert units["I"]["ad_run_state"] == ""
    assert units["E"]["ad_run_state"] == ""
