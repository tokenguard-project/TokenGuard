"""Shared fixtures for the RQ1 unified scorer tests.

The tests build tiny release directories in ``tmp_path``.  No private trace
content is used: a "unit" is only an id plus a label/prediction type.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent
sys.path.insert(0, str(TOOL))

import score_all  # noqa: E402

LABEL_COLS = ["uid", "family", "trace_id", "segment", "unit", "calls", "part", "batch",
              "harness", "y", "how", "type", "type_old", "source", "version"]
MANIFEST_COLS = ["trace_id", "segment", "part", "harness", "in_ppt_1089", "in_scope",
                 "index_file", "index_key"]
HIT_COLS = ["unit", "trace", "harness", "type", "detector"]


def write_tsv(path: Path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_tsv(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def label(unit, family="ineff", trace="T1", segment="0", part="原有", harness="Claude Code",
          y="1", type="F.1", type_old="", uid=None, **kw):
    row = {
        "uid": uid or f"{family}:{trace}:{segment}:{unit}",
        "family": family, "trace_id": trace, "segment": str(segment), "unit": unit,
        "calls": unit, "part": part, "batch": "", "harness": harness, "y": y,
        "how": "", "type": type, "type_old": type_old, "source": "test", "version": "v2",
    }
    row.update(kw)
    return row


def manifest(trace="T1", segment="0", part="原有", harness="Claude Code", in_scope="1"):
    return {"trace_id": trace, "segment": str(segment), "part": part, "harness": harness,
            "in_ppt_1089": "1", "in_scope": in_scope, "index_file": "indexes/ppt.json",
            "index_key": trace}


def make_release(tmp_path, labels, manifests, name="release"):
    d = tmp_path / name
    write_tsv(d / "labels.tsv", LABEL_COLS, labels)
    write_tsv(d / "manifest.tsv", MANIFEST_COLS, manifests)
    return d


def make_hits(tmp_path, rows, name="hits.tsv"):
    p = tmp_path / name
    write_tsv(p, HIT_COLS, rows)
    return p


def hit(unit, type="F.1", detector="d1", trace="T1", harness="Claude Code"):
    return {"unit": unit, "trace": trace, "harness": harness, "type": type, "detector": detector}


def ad_entry(kind="rule", category="A.1", extra=""):
    return [kind, "detector", "source", category, extra]


def make_ad_run(tmp_path, trace="T1", units=(), old=None, name=None):
    d = tmp_path / "ad-runs"
    d.mkdir(parents=True, exist_ok=True)
    payload = {"trace": trace, "units": list(units), "old": old or {}}
    p = d / f"{name or trace}.json"
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def make_intent(tmp_path, results=(), sends=(), name="intent"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "results.jsonl", results)
    write_jsonl(d / "send-list.jsonl", sends)
    (d / "sample-stats.json").write_text("{}", encoding="utf-8")
    return d


def make_complete(tmp_path, rows, name="complete.tsv"):
    p = tmp_path / name
    write_tsv(p, ["trace_id", "segment", "status", "reason"], rows)
    return p


def run_cli(argv):
    old = sys.argv
    sys.argv = ["score_all.py"] + [str(a) for a in argv]
    try:
        score_all.main()
    finally:
        sys.argv = old


def score_rows(out):
    return read_tsv(Path(out) / "score.tsv")


def unit_rows(out):
    return read_tsv(Path(out) / "units.tsv")


def get_row(rows, part, family, type_, harness="ALL", basis="unit"):
    for r in rows:
        if (r.get("part") == part and r.get("family") == family and r.get("type") == type_
                and r.get("harness") == harness and r.get("basis", basis) == basis):
            return r
    return None


def num(row, col):
    return int(row[col]) if row and row.get(col) not in (None, "") else 0


@pytest.fixture
def basic_v2(tmp_path):
    """One traced in-scope low-efficiency positive with a completed replay."""
    rel = make_release(tmp_path, [label("U1")], [manifest()])
    hits = make_hits(tmp_path, [hit("U1")])
    comp = make_complete(tmp_path, [{"trace_id": "T1", "segment": "0", "status": "done",
                                     "reason": ""}])
    return rel, hits, comp
