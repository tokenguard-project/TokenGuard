"""Appendix-D display numbering: source types stay intact, display numbers are
derived only from the current appendix, and untyped rows stay untyped."""
from __future__ import annotations

import csv
from pathlib import Path

from conftest import (ad_entry, get_row, hit, label, make_ad_run, make_complete,
                      make_hits, make_release, manifest, num, read_tsv, run_cli,
                      score_rows, unit_rows)


def run_v2(tmp_path, release, *, hits=None, complete=None, ad=None,
           name="out", extra=()):
    out = tmp_path / name
    argv = ["--release", release, "--out", out, "--version", "v2"]
    if hits:
        argv += ["--ineff-hits", hits]
    if complete:
        argv += ["--ineff-complete", complete]
    if ad:
        argv += ["--ad-runs", ad]
    argv += list(extra)
    run_cli(argv)
    return out


def completion(tmp_path, traces=("T1",)):
    return make_complete(tmp_path, [{"trace_id": t, "segment": "0",
                                     "status": "done"} for t in traces])


def test_display_columns_and_basic_mapping(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1", type_old="")],
                       [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="D.2")])
    out = run_v2(tmp_path, rel, hits=hits, complete=completion(tmp_path))
    u = unit_rows(out)[0]
    assert u["label_source_types"] == "F.1"
    assert u["label_display_types"] == "D.2"
    assert u["label_display_note"] == ""
    assert u["pred_source_types"] == "F.1"
    assert u["pred_display_types"] == "D.2"
    assert u["type"] == "F.1"
    assert u["type_old"] == ""
    row = get_row(score_rows(out), "原有", "ineff", "F.1", basis="single_type")
    assert (row["source_type"], row["display_type"], row["display_note"]) == (
        "F.1", "D.2", "")


def test_display_dual_label_preserves_source_and_display(tmp_path):
    rel = make_release(tmp_path, [
        label("U1", type="F.1,F.4", type_old=""),
    ], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.4")])
    out = run_v2(tmp_path, rel, hits=hits, complete=completion(tmp_path))
    u = unit_rows(out)[0]
    assert u["label_source_types"] == "F.1,F.4"
    assert u["label_display_types"] == "D.2,E.5"
    assert u["pred_source_types"] == "F.4"
    assert u["pred_display_types"] == "E.5"
    rows = score_rows(out)
    f1 = get_row(rows, "原有", "ineff", "F.1", basis="per_label")
    f4 = get_row(rows, "原有", "ineff", "F.4", basis="per_label")
    assert (f1["source_type"], f1["display_type"]) == ("F.1", "D.2")
    assert (f4["source_type"], f4["display_type"]) == ("F.4", "E.5")
    assert get_row(rows, "原有", "ineff", "F.1", basis="single_type") is None


def test_display_type_old_wrong_number_not_used(tmp_path):
    rel = make_release(tmp_path, [
        label("U1", type="F.2", type_old="E.5"),
        label("U2", type="A.2,F.2", type_old="A.2"),
    ], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.2"),
                                hit("U2", type="F.2")])
    out = run_v2(tmp_path, rel, hits=hits, complete=completion(tmp_path))
    units = {u["unit"]: u for u in unit_rows(out)}
    assert units["U1"]["label_display_types"] == "B.2"
    assert units["U1"]["type_old"] == "E.5"
    assert units["U2"]["label_display_types"] == "A.2,B.2"
    assert units["U2"]["type_old"] == "A.2"


def test_display_wrong_type_prediction_reads_display(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.4")])
    out = run_v2(tmp_path, rel, hits=hits, complete=completion(tmp_path))
    u = unit_rows(out)[0]
    assert u["label_display_types"] == "D.2"
    assert u["pred_display_types"] == "E.5"
    rows = score_rows(out)
    assert (num(get_row(rows, "原有", "ineff", "ALL"), "FP"),
            num(get_row(rows, "原有", "ineff", "ALL"), "FN")) == (1, 1)
    f1 = get_row(rows, "原有", "ineff", "F.1", basis="single_type")
    f4 = get_row(rows, "原有", "ineff", "F.4", basis="single_type")
    assert (f1["display_type"], f1["FN"], f1["FP"]) == ("D.2", "1", "0")
    assert (f4["display_type"], f4["FN"], f4["FP"]) == ("E.5", "0", "1")


def test_display_historical_redundancy_a2_and_low_eff_a2(tmp_path):
    rel = make_release(tmp_path, [
        label("R1", family="redundancy", type="A.2", type_old="A.2"),
        label("I1", family="ineff", type="A.2", type_old="A.2"),
    ], [manifest()])
    out = run_v2(tmp_path, rel)
    units = {u["unit"]: u for u in unit_rows(out)}
    assert units["R1"]["family"] == "redundancy"
    assert units["R1"]["label_source_types"] == "A.2"
    assert units["R1"]["label_display_types"] == "A.1"
    assert "historical" in units["R1"]["label_display_note"]
    assert units["I1"]["family"] == "ineff"
    assert units["I1"]["label_display_types"] == "A.2"
    rows = score_rows(out)
    red = get_row(rows, "原有", "redundancy", "A.2")
    low = get_row(rows, "原有", "ineff", "A.2", basis="single_type")
    assert (red["display_type"], low["display_type"]) == ("A.1", "A.2")
    assert "historical" in red["display_note"]


def test_display_untyped_not_fabricated(tmp_path):
    rel = make_release(tmp_path, [
        label("R0", family="redundancy", type="", y="0"),
        label("R1", family="redundancy", type="未注明", y="1"),
        label("R2", family="redundancy", type="?(no hit)", y="0"),
        label("R3", family="redundancy", type="-", y="0"),
        label("I0", family="ineff", type="", type_old="E.5", y="0"),
        label("I7", family="ineff", type="F.7", y="0"),
    ], [manifest()])
    out = run_v2(tmp_path, rel)
    units = {u["unit"]: u for u in unit_rows(out)}
    for unit in ("R0", "R1", "R2", "R3", "I0", "I7"):
        assert units[unit]["label_display_types"] == "", unit
        assert units[unit]["label_display_note"] != "", unit
    assert units["R0"]["label_display_note"] == "untyped"
    assert units["R1"]["label_display_note"] == "unannotated"
    assert units["R2"]["label_display_note"] == "unannotated"
    assert units["R3"]["label_display_note"] == "unannotated"
    assert units["I0"]["label_display_note"] == "untyped"
    assert units["I7"]["label_display_note"] == "withdrawn_F7"
    # No fabricated appendix-D type rows for untyped rows.
    for row in score_rows(out):
        if row["type"] in ("", "未注明", "?(no hit)", "-", "F.7", "<blank>"):
            assert row["display_type"] == ""
        if row["type"] == "ALL":
            assert row["display_type"] == "ALL"


def test_display_score_coverage_by_part_family_and_harness(tmp_path):
    labels = [
        label("U1", trace="T1", part="原有", harness="Claude Code", type="F.1"),
        label("U2", trace="T2", part="b1", harness="Codex", type="F.1", y="0"),
        label("U3", trace="T3", part="国产", harness="DSH", type="F.4"),
        label("U4", trace="T4", part="原有", harness="Cursor IDE", type="F.5"),
        label("U5", trace="T5", part="b2", harness="GitHub Copilot", type="F.6"),
    ]
    mans = [manifest("T1"), manifest("T2", part="b1", harness="Codex"),
            manifest("T3", part="国产", harness="DSH"),
            manifest("T4", harness="Cursor IDE"),
            manifest("T5", part="b2", harness="GitHub Copilot")]
    rel = make_release(tmp_path, labels, mans)
    hits = make_hits(tmp_path, [hit("U1"), hit("U2"), hit("U3", type="F.4"),
                                hit("U4", type="F.5"), hit("U5", type="F.6")])
    out = run_v2(tmp_path, rel, hits=hits,
                 complete=completion(tmp_path, ("T1", "T2", "T3", "T4", "T5")))
    rows = score_rows(out)
    checks = [
        ("原有", "ineff", "F.1", "ALL", "single_type", "D.2"),
        ("八批", "ineff", "F.1", "Codex", "single_type", "D.2"),
        ("国产", "ineff", "F.4", "DSH", "single_type", "E.5"),
        ("原有", "ineff", "F.5", "Cursor", "single_type", "A.3"),
        ("八批", "ineff", "F.6", "Copilot", "single_type", "E.6"),
        ("全部", "ineff", "ALL", "ALL", "unit", "ALL"),
    ]
    for part, fam, typ, harness, basis, display in checks:
        row = get_row(rows, part, fam, typ, harness=harness, basis=basis)
        assert row is not None, (part, fam, typ, harness, basis)
        assert row["display_type"] == display
    # Types with no support are not invented as zero rows.
    assert all(r["type"] != "F.3" for r in rows)


def test_display_v1_output_does_not_gain_display_columns(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="D.2")])
    out = tmp_path / "v1"
    run_cli(["--release", rel, "--ineff-hits", hits, "--out", out])
    with open(out / "units.tsv", encoding="utf-8", newline="") as f:
        head = next(csv.reader(f, delimiter="\t"))
    assert "label_display_types" not in head
    assert "pred_display_types" not in head
    assert head == ["uid", "result", "detectors", "family", "type", "type_old",
                    "trace_id", "segment", "unit", "part", "batch", "in_scope",
                    "harness", "y", "how"]
    with open(out / "score.tsv", encoding="utf-8", newline="") as f:
        shead = next(csv.reader(f, delimiter="\t"))
    assert "display_type" not in shead
