import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fullrun
from fullrun_core import index_entry_digest, runner_digest, sha256_file, source_digest

DETECTORS = [f"d{index}" for index in range(30)]


def write_index(path):
    entries = {}
    for key in ("K-done", "K-corrupt", "K-tmp", "K-plain", "K-missing", "K-stale",
                "K-stale-index", "K-stale-runner", "K-out"):
        entries[key] = {"events": [[0, 1, 1]], "call_map": [], "metadata": [0, 1, 1],
                        "raw_sha256": "a" * 64, "segments": 1, "harness": "H",
                        "part": "国产", "status": "complete"}
    path.write_text(json.dumps({"index": entries}), encoding="utf-8")
    return entries


def make_source(root):
    src = root / "source"
    (src / "src").mkdir(parents=True)
    (src / "src" / "x.py").write_text("x = 1\n", encoding="utf-8")
    return src


def projection(key, entries, index_sha, source_sha, runner_sha, *, ok=True, hit_unit="", node_units=None):
    counts = {"units": 2, "node_units": len(node_units or [f"{key}-e1", f"{key}-m1c0"]),
              "ineff_hits": 1 if hit_unit else 0, "events": 3, "nodes": 4, "edges": 3,
              "facts": 1, "ad_units": 0, "ad_rows": 0}
    return {
        "schema_version": "fullrun-worker/v2", "trace": key, "index_key": key,
        "ok": ok, "status": "done" if ok else "failed", "units": [f"{key}-u"],
        "node_units": node_units or [f"{key}-e1", f"{key}-m1c0"], "old": {},
        "ineff_hits": ([{"unit": hit_unit, "type": "F.4", "detector": "detour",
                         "trace": key, "harness": "H"}] if hit_unit else []),
        "nodes": 4, "edges": 3, "events": 3, "facts": 1, "detectors": DETECTORS,
        "segments": ["0"], "counts": counts, "fast_memo": False,
        "contract": {"input_index_sha256": index_sha,
                     "index_entry_sha256": index_entry_digest(entries[key]),
                     "source_code_sha256": source_sha, "runner_sha256": runner_sha},
        "verification": {"cli_completion": True, "graph_once": True, "skip_facts": False,
                         "detector_count": 30, "node_coverage": True, "complete": True},
    }


def dump_gzip(path, payload):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream)


def run_merge(tmp_path, keys):
    traces = tmp_path / "traces.txt"
    traces.write_text("\n".join(keys) + "\n", encoding="utf-8")
    argv = ["merge-graph", "--shards", str(tmp_path / "shards"), "--out", str(tmp_path / "out"),
            "--traces", str(traces), "--index", str(tmp_path / "index.json"),
            "--source", str(tmp_path / "source"), "--allow-failures"]
    assert fullrun.main(argv) == 0
    with (tmp_path / "out" / "graph-complete.tsv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {row["trace_id"]: row for row in rows}


def test_merge_marks_every_non_done_input_and_never_zero_hit(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    entries = write_index(tmp_path / "index.json")
    source = make_source(tmp_path)
    index_sha = sha256_file(tmp_path / "index.json")
    source_sha = source_digest(source)
    runner_sha = runner_digest(Path(fullrun.__file__).with_name("fullrun_worker.py"), Path(fullrun.__file__))

    dump_gzip(shards / "K-done.json.gz", projection("K-done", entries, index_sha, source_sha, runner_sha, hit_unit="U1"))
    (shards / "K-corrupt.json.gz").write_bytes(b"not a gzip")
    (shards / "K-tmp.json.gz.tmp").write_text("{}", encoding="utf-8")
    (shards / "K-plain.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    dump_gzip(shards / "K-stale.json.gz", projection("K-stale", entries, index_sha, "0" * 64, runner_sha))
    dump_gzip(shards / "K-stale-index.json.gz", projection("K-stale-index", entries, "0" * 64, source_sha, runner_sha))
    dump_gzip(shards / "K-stale-runner.json.gz", projection("K-stale-runner", entries, index_sha, source_sha, "0" * 64))
    out = projection("K-out", entries, index_sha, source_sha, runner_sha, hit_unit="OUT")
    dump_gzip(shards / "K-out.json.gz", out)

    rows = run_merge(tmp_path, ["K-done", "K-corrupt", "K-tmp", "K-plain", "K-missing", "K-stale",
                                "K-stale-index", "K-stale-runner"])
    assert rows["K-done"]["status"] == "done"
    assert rows["K-done"]["nodes"] == "4" and rows["K-done"]["node_units"] == "2"
    assert rows["K-corrupt"]["status"] == "corrupt_gzip"
    assert rows["K-tmp"]["status"] == "interrupted_write"
    assert rows["K-plain"]["status"] == "plain_only"
    assert rows["K-missing"]["status"] == "not_run"
    assert rows["K-stale"]["status"] == "stale_source"
    assert rows["K-stale-index"]["status"] == "stale_index"
    assert rows["K-stale-runner"]["status"] == "stale_runner"
    summary = json.loads((tmp_path / "out" / "graph-summary.json").read_text(encoding="utf-8"))
    assert summary["status_counts"]["done"] == 1
    units = (tmp_path / "out" / "graph-complete-units.tsv").read_text(encoding="utf-8")
    assert "K-done\t\tK-done-e1\tdone\t0" in units
    scoring = (tmp_path / "out" / "graph-complete-scoring.tsv").read_text(encoding="utf-8")
    assert "K-done\t\t\t" not in scoring  # a done trace is covered by unit rows, not a trace-wide zero hit
    assert "K-corrupt\t\t\tcorrupt_gzip" in scoring
    hits = (tmp_path / "out" / "ineff_hits.tsv").read_text(encoding="utf-8")
    assert "OUT" not in hits


def test_duplicate_unit_across_traces_is_reported(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    entries = write_index(tmp_path / "index.json")
    source = make_source(tmp_path)
    index_sha = sha256_file(tmp_path / "index.json")
    source_sha = source_digest(source)
    runner_sha = runner_digest(Path(fullrun.__file__).with_name("fullrun_worker.py"), Path(fullrun.__file__))
    for key in ("K-done", "K-stale"):
        payload = projection(key, entries, index_sha, source_sha, runner_sha,
                             hit_unit="SHARED", node_units=["SHARED", f"{key}-m1c0"])
        dump_gzip(shards / f"{key}.json.gz", payload)
    run_merge(tmp_path, ["K-done", "K-stale"])
    rows = (tmp_path / "out" / "unit-trace-duplicates.tsv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    assert "SHARED" in rows[1] and "K-done" in rows[1] and "K-stale" in rows[1]
