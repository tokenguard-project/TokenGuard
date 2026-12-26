"""The default (v1) entrance must stay byte-for-byte compatible with the
imported baseline: old columns, old type names, old x/scope/missing-answer
behaviour.  These tests intentionally describe old quirks."""
from __future__ import annotations

import pytest

from conftest import (get_row, hit, label, make_ad_run, make_hits, make_release,
                      manifest, num, read_tsv, run_cli, score_rows, unit_rows)

OLD_SCORE_COLS = ["part", "family", "type", "harness", "TP", "FP", "FN", "TN",
                  "R3", "未判", "P", "R", "sample_n", "sample_answered",
                  "sample_fp", "sample_fp_rate"]
OLD_UNIT_COLS = ["uid", "result", "detectors", "family", "type", "type_old",
                 "trace_id", "segment", "unit", "part", "batch", "in_scope",
                 "harness", "y", "how"]


def run_v1(tmp_path, release, **kw):
    out = tmp_path / kw.pop("name", "out")
    argv = ["--release", release, "--out", out]
    if kw.get("hits"):
        argv += ["--ineff-hits", kw["hits"]]
    if kw.get("ad"):
        argv += ["--ad-runs", kw["ad"]]
    if kw.get("intent"):
        argv += ["--intent", kw["intent"]]
    if kw.get("version"):
        argv += ["--version", kw["version"]]
    run_cli(argv)
    return out


def test_v1_default_schema_and_type_mapping(tmp_path):
    labels = [
        label("U1", type="D.2"),          # v1 name; F.1 hit maps to D.2 -> TP
        label("U2", type="F.1"),          # v2 name; F.1 hit maps to D.2 -> FN
    ]
    rel = make_release(tmp_path, labels, [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.1"), hit("U2", type="F.1")])
    out = run_v1(tmp_path, rel, hits=hits)
    rows = score_rows(out)
    assert list(rows[0].keys()) == OLD_SCORE_COLS
    assert list(unit_rows(out)[0].keys()) == OLD_UNIT_COLS
    total = get_row(rows, "全部", "ineff", "ALL")
    assert (num(total, "TP"), num(total, "FN")) == (1, 1)
    # No --version means v1, and an explicit --version v1 is identical.
    out2 = run_v1(tmp_path, rel, hits=hits, version="v1", name="explicit")
    assert (out / "score.tsv").read_bytes() == (out2 / "score.tsv").read_bytes()
    assert (out / "units.tsv").read_bytes() == (out2 / "units.tsv").read_bytes()


def test_v1_x_row_but_hit_still_enters_fp(tmp_path):
    """v1 writes result=x for the unit but the separate type loop still adds FP."""
    rel = make_release(tmp_path, [label("U1", y="x", type="")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1", type="F.1")])
    out = run_v1(tmp_path, rel, hits=hits)
    assert unit_rows(out)[0]["result"] == "x"
    total = get_row(score_rows(out), "全部", "ineff", "ALL")
    assert (num(total, "FP"), num(total, "TP"), num(total, "FN")) == (1, 0, 0)


def test_v1_out_of_scope_fp_leaks_into_part_total(tmp_path):
    """Known baseline bug, preserved on purpose in v1."""
    labels = [label("U1", trace="T1", y="0", type="F.1"),
              label("U2", trace="T2", y="0", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest("T1"), manifest("T2", in_scope="0")])
    hits = make_hits(tmp_path, [hit("U2", type="F.1")])
    out = run_v1(tmp_path, rel, hits=hits)
    total = get_row(score_rows(out), "全部", "ineff", "ALL")
    assert num(total, "FP") == 1
    assert num(get_row(score_rows(out), "范围外", "ineff", "ALL"), "FP") == 0


def test_v1_missing_intent_answer_on_replayed_batch_is_fn(tmp_path):
    rel = make_release(tmp_path, [label("U1", family="intent", part="b1", type="E.1")],
                       [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=[])
    out = run_v1(tmp_path, rel, ad=ad)
    row = get_row(score_rows(out), "八批", "intent", "ALL")
    assert (num(row, "未判"), num(row, "FN")) == (0, 1)


def test_module_level_score_alias_is_v1():
    import score_all
    assert score_all.score is score_all.score_v1


def test_v1_does_not_require_a_completion_list(tmp_path):
    rel = make_release(tmp_path, [label("U1", type="F.1")], [manifest()])
    out = run_v1(tmp_path, rel)  # no completion list at all
    assert num(get_row(score_rows(out), "全部", "ineff", "ALL"), "FN") == 1
