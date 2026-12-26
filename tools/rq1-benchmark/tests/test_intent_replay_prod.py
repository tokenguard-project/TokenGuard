import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import intent_replay as core
import intent_replay_prod as prod


def test_cache_key_is_stable_and_message_sensitive():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "{\"checks\":[\"ASK\"]}"},
    ]
    a = prod.cache_key("deepseek-flash", "enabled", 18400, messages)
    b = prod.cache_key("deepseek-flash", "enabled", 18400, messages)
    c = prod.cache_key("deepseek-flash", "disabled", 18400, messages)
    assert a == b
    assert a != c


def test_compare_marks_prompt_change_and_no_case_reason():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        old = root / "old.jsonl"
        new = root / "new.tsv"
        old.write_text(json.dumps({
            "unit": "u1", "trace": "t", "request_sha256": "r1",
            "messages_sha256": "m1", "system_sha256": "s1",
            "user_sha256": "u1h", "config_sha256": "c1",
            "parser_sha256": "p1", "prompt_version": "v3",
            "cache_status": "hit", "max_tokens": 18400, "thinking": "enabled",
        }) + "\n", encoding="utf-8")
        with new.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["unit", "trace", "request_sha256", "messages_sha256",
                                   "system_sha256", "user_sha256", "config_sha256",
                                   "parser_sha256", "prompt_version", "cache_status",
                                   "max_tokens", "thinking"], delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            w.writerow({"unit": "u1", "trace": "t", "request_sha256": "r2",
                        "messages_sha256": "m2", "system_sha256": "s2",
                        "user_sha256": "u2h", "config_sha256": "c1",
                        "parser_sha256": "p2", "prompt_version": "v2",
                        "cache_status": "miss", "max_tokens": 18400,
                        "thinking": "enabled"})
        stats = prod.compare(old, new, root / "out")
        assert stats["status_counts"]["rejudge_prompt"] == 1
        assert stats["old_cache_hits"] == 1
        assert stats["new_cache_hits"] == 0

        new.write_text("", encoding="utf-8")
        (root / "ledger").mkdir()
        (root / "ledger" / "t.unit-ledger.tsv").write_text(
            "unit\tnode_id\tstatus\treason\nu1\tn\tno_case\trecords_failed\n",
            encoding="utf-8")
        stats = prod.compare(old, new, root / "out2", root / "ledger")
        assert stats["status_counts"]["no_case"] == 1


def test_compile_send_list_draws_label0_from_other_families_and_seed_is_fixed():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        labels = root / "labels.tsv"
        fields = ["uid", "family", "trace_id", "segment", "unit", "part",
                  "batch", "harness", "y", "type"]
        rows = [
            {"uid": "1", "family": "intent", "trace_id": "t", "segment": "0",
             "unit": "e1", "part": "国产", "batch": "x", "harness": "H",
             "y": "1", "type": "E.1"},
        ]
        for i in range(40):
            rows.append({"uid": f"n{i}", "family": "redundancy", "trace_id": "t",
                         "segment": "0", "unit": f"n{i}", "part": "国产",
                         "batch": "x", "harness": "H", "y": "0", "type": ""})
        with labels.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        requests = root / "requests"
        requests.mkdir()
        with (requests / "requests.jsonl").open("w", encoding="utf-8") as f:
            for i in range(40):
                f.write(json.dumps({"unit": f"n{i}", "family": "ASK",
                                    "checks": ["ASK"], "request": {}}) + "\n")
            f.write(json.dumps({"unit": "e1", "family": "ASK", "checks": ["ASK"],
                                "request": {}}) + "\n")
        out = root / "out"
        core.compile_send_list(labels, [requests], out)
        send = [json.loads(x) for x in (out / "send-list.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()]
        cohorts = {r["unit"]: r["cohort"] for r in send}
        assert cohorts["e1"] == "epos"
        assert sum(1 for c in cohorts.values() if c == "label0") == 40
        stats = json.loads((out / "sample-stats.json").read_text(encoding="utf-8"))
        assert stats["sample_seed"] == 1114
        assert stats["sample_cap"] == 400
        assert stats["label0_frame"] == 40


def test_cache_miss_result_is_missing_answer_not_cannot_decide():
    assert core.classify_answer({"verdict": "CANNOT_DECIDE",
                                 "error": "cache_miss"}) == "missing_answer"
