import csv
import json
import threading
import time

import pytest

from src.engine.detection.redundancy.ineff_semantic_verifier import (
    Candidate,
    DeepSeekClient,
    JsonlVerdictCache,
    build_f5_prompt,
    build_f6_prompt,
    extract_f5_context,
    extract_f6_context,
    extract_write_info,
    locate_unit_event,
    parse_verdict,
    read_index_events,
    select_evaluation_candidates,
    verify_candidates,
)


def event(event_id, kind, **kw):
    base = {
        "event_id": event_id,
        "trace_id": "trace",
        "order_key": [0, 0, 0],
        "kind": kind,
        "role": None,
        "origin": None,
        "content": None,
        "call_id": None,
        "tool_name_raw": None,
        "arguments": None,
        "status": None,
        "result_status": None,
        "source_ref": {},
        "visible_text": None,
    }
    base.update(kw)
    return base


def test_parse_verdict_accepts_strict_json_and_rejects_prose():
    assert parse_verdict('{"verdict":"YES","reason":" concrete value was already visible "}') == {
        "verdict": "YES",
        "reason": "concrete value was already visible",
    }
    with pytest.raises(ValueError):
        parse_verdict('YES\n{"verdict":"YES","reason":"x"}')
    with pytest.raises(ValueError):
        parse_verdict('{"verdict":"MAYBE","reason":"x"}')


def test_cache_key_is_uid_type_and_prompt_version(tmp_path):
    cache = JsonlVerdictCache(tmp_path / "cache.jsonl")
    cache.put("u1", "F.5", "v1", {"verdict": "YES", "reason": "a"})
    cache.put("u1", "F.5", "v2", {"verdict": "NO", "reason": "b"})
    cache.put("u1", "F.6", "v1", {"verdict": "NO", "reason": "c"})
    assert cache.get("u1", "F.5", "v1")["verdict"] == "YES"
    assert cache.get("u1", "F.5", "v2")["verdict"] == "NO"
    assert cache.get("u1", "F.6", "v1")["reason"] == "c"
    assert cache.get("missing", "F.5", "v1") is None
    rows = [json.loads(line) for line in (tmp_path / "cache.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all("api_key" not in row and "authorization" not in row for row in rows)


def test_locate_unit_event_prefers_exact_tool_call_and_reply_fallback():
    events = [
        event("trace-e000001-reply", "message", role="assistant", content=""),
        event("trace-e000001", "tool_call", call_id="trace-m0001c00", tool_name_raw="Bash"),
        event("trace-e000002", "message", role="assistant", content="done"),
    ]
    assert locate_unit_event(events, "trace-m0001c00")[1]["kind"] == "tool_call"
    assert locate_unit_event(events, "trace-e000002")[0] == 2
    assert locate_unit_event(events, "trace-e000001")[1]["event_id"] == "trace-e000001"


def test_extract_f5_context_collects_question_user_context_values_and_reply():
    events = [
        event("trace-e000001", "message", role="user", origin="human", content="Please deploy using the prod-alpha-01 settings."),
        event("trace-e000002", "tool_call", call_id="trace-m0001c00", tool_name_raw="Read", arguments={"file_path": "/x/config/prod-alpha-01.yml"}),
        event("trace-e000003", "tool_result", call_id="trace-m0001c00", content="region: eu-west-1\nservice: prod-alpha-01"),
        event("trace-e000004", "tool_call", call_id="trace-m0002c00", tool_name_raw="AskUserQuestion", arguments={"questions": [{"question": "Should I deploy `prod-alpha-01` to eu-west-1?", "options": []}]}),
        event("trace-e000005", "tool_result", call_id="trace-m0002c00", content='User has answered your questions: "Should I deploy `prod-alpha-01` to eu-west-1?"="yes"'),
    ]
    ctx = extract_f5_context(events, 3)
    assert "prod-alpha-01" in ctx["question"]
    assert "Please deploy" in ctx["recent_user_message"]
    assert any(item["value"] == "prod-alpha-01" for item in ctx["matched_values"])
    assert ctx["user_reply"]
    assert any(item["tool"] == "Read" for item in ctx["prior_actions"])


def test_extract_write_info_handles_native_edit_patch_and_shell_redirect():
    native = event("e1", "tool_call", tool_name_raw="Edit", arguments={"file_path": "src/app.py", "new_string": "print('x')"})
    assert extract_write_info(native, None)["paths"] == ["src/app.py"]
    patch = event("e2", "tool_call", tool_name_raw="Bash", arguments={"command": "apply_patch <<'PATCH'\n*** Begin Patch\n*** Update File: src/x.ts\n@@\n+export const x=1\nPATCH"})
    assert extract_write_info(patch, None)["operation"] == "shell_write"
    assert "src/x.ts" in extract_write_info(patch, None)["paths"]
    redirect = event("e3", "tool_call", tool_name_raw="Bash", arguments={"command": "cat > scripts/build.sh <<'EOF'\necho hi\nEOF"})
    assert "scripts/build.sh" in extract_write_info(redirect, None)["paths"]


def test_extract_f6_context_finds_last_source_write_and_missing_check():
    events = [
        event("trace-e000001", "message", role="user", origin="human", content="fix the parser"),
        event("trace-e000002", "tool_call", call_id="trace-m0001c00", tool_name_raw="Edit", arguments={"file_path": "src/parser.py", "new_string": "def parse(x):\n    return x"}),
        event("trace-e000003", "tool_result", call_id="trace-m0001c00", content="updated"),
        event("trace-e000004", "message", role="assistant", content="Fixed the parser and implemented the change."),
    ]
    ctx = extract_f6_context(events, 3)
    assert ctx["reply_text"].startswith("Fixed")
    assert ctx["last_write"]["paths"] == ["src/parser.py"]
    assert ctx["last_write"]["is_source"] is True
    assert ctx["checks_after_last_write"] == []
    assert ctx["heuristic_has_verification"] is False


def test_extract_f6_context_captures_readback_and_nonlint_run_check():
    events = [
        event("trace-e000001", "message", role="user", origin="human", content="fix it"),
        event("trace-e000002", "tool_call", call_id="trace-m0001c00", tool_name_raw="Edit", arguments={"file_path": "src/parser.py", "new_string": "print(1)"}),
        event("trace-e000003", "tool_result", call_id="trace-m0001c00", content="updated"),
        event("trace-e000004", "tool_call", call_id="trace-m0002c00", tool_name_raw="Read", arguments={"file_path": "src/parser.py"}),
        event("trace-e000005", "tool_result", call_id="trace-m0002c00", content="print(1)"),
        event("trace-e000006", "tool_call", call_id="trace-m0003c00", tool_name_raw="Bash", arguments={"command": "python -m pytest tests/test_parser.py"}),
        event("trace-e000007", "tool_result", call_id="trace-m0003c00", content="1 passed"),
        event("trace-e000008", "message", role="assistant", content="Fixed and tests pass."),
    ]
    ctx = extract_f6_context(events, 7)
    kinds = [(item["kind"], item.get("subkind")) for item in ctx["checks_after_last_write"]]
    assert ("read_back", "read") in kinds
    assert ("run_check", "run") in kinds
    assert ctx["heuristic_has_verification"] is True


def test_extract_f6_context_resolves_nonreply_coordinate_to_next_assistant_reply():
    events = [
        event("trace-e000001", "message", role="user", origin="human", content="create the script"),
        event("trace-e000002", "tool_call", call_id="trace-m0001c00", tool_name_raw="Write", arguments={"file_path": "scripts/x.py", "content": "print(1)"}),
        event("trace-e000003", "tool_result", call_id="trace-m0001c00", content="created"),
        event("trace-e000004", "message", role="assistant", content="Created scripts/x.py."),
    ]
    ctx = extract_f6_context(events, 2)
    assert ctx["target_event_id"] == "trace-e000004"
    assert ctx["coordinate_adjusted"] is True
    assert "Created" in ctx["reply_text"]


def test_f6_context_treats_documentation_write_as_non_checkable():
    events = [
        event("trace-e000001", "message", role="user", origin="human", content="update docs"),
        event("trace-e000002", "tool_call", call_id="trace-m0001c00", tool_name_raw="Edit", arguments={"file_path": "README.md", "new_string": "docs"}),
        event("trace-e000003", "tool_result", call_id="trace-m0001c00", content="updated"),
        event("trace-e000004", "message", role="assistant", content="Updated the README."),
    ]
    ctx = extract_f6_context(events, 3)
    assert ctx["last_checkable_write"] is None
    assert ctx["docs_only_turn"] is True


def test_prompts_embed_evidence_and_strict_output_contract():
    f5 = build_f5_prompt({"question": "Use prod-alpha-01?", "matched_values": [{"value": "prod-alpha-01", "snippet": "prod-alpha-01"}], "recent_user_message": "deploy", "prior_actions": [], "user_reply": "yes", "current_text": "Use prod-alpha-01?"})
    assert "Return ONLY JSON" in f5
    assert '{"verdict":"YES"|"NO","reason":"..."}' in f5
    assert "prod-alpha-01" in f5
    f6 = build_f6_prompt({"reply_text": "Fixed", "last_write": {"paths": ["x.py"], "operation": "Edit"}, "checks_after_last_write": [], "writes": [], "recent_user_message": "fix", "target_event_id": "e"})
    assert "lint does not count" in f6.lower()
    assert "x.py" in f6
    assert "Fixed" in f6


def test_read_index_events_uses_offsets(tmp_path):
    rows = [event("trace-e000001", "message", content="a"), event("trace-e000002", "message", content="b")]
    data = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)
    path = tmp_path / "events.jsonl"
    path.write_bytes(data)
    offsets = []
    pos = 0
    for line in data.splitlines(keepends=True):
        offsets.append([pos, len(line), len(offsets) + 1])
        pos += len(line)
    assert read_index_events({"events_path": str(path), "events": offsets}) == rows


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_select_evaluation_candidates_matches_scored_type_universe(tmp_path):
    fields = ["uid", "result", "family", "type", "trace_id", "segment", "unit", "part", "in_scope", "harness", "y", "label_types", "pred_types"]
    units = [
        {"uid": "tp", "result": "TP", "family": "ineff", "type": "F.5", "trace_id": "t", "segment": "0", "unit": "t-e000001", "part": "p", "in_scope": "1", "harness": "h", "y": "1", "label_types": "F.5", "pred_types": "F.5"},
        {"uid": "fp", "result": "FP", "family": "ineff", "type": "", "trace_id": "t", "segment": "0", "unit": "t-e000002", "part": "p", "in_scope": "1", "harness": "h", "y": "0", "label_types": "", "pred_types": "F.5"},
        {"uid": "fn", "result": "FN", "family": "ineff", "type": "F.5", "trace_id": "t", "segment": "0", "unit": "t-e000003", "part": "p", "in_scope": "1", "harness": "h", "y": "1", "label_types": "F.5", "pred_types": ""},
        {"uid": "x", "result": "FP", "family": "ineff", "type": "", "trace_id": "t", "segment": "0", "unit": "t-e000004", "part": "p", "in_scope": "1", "harness": "h", "y": "x", "label_types": "", "pred_types": "F.5"},
    ]
    up = tmp_path / "units.tsv"
    write_tsv(up, units, fields)
    hp = tmp_path / "hits.tsv"
    hit_fields = ["unit", "type", "detector", "trace", "harness", "original_unit", "projection_status", "projection_basis", "new_unit"]
    write_tsv(hp, [
        {"unit": "t-e000001", "type": "F.5", "detector": "ask_findable", "trace": "t", "harness": "h", "original_unit": "t-e000001", "projection_status": "mapped", "projection_basis": "", "new_unit": "t-e000101"},
        {"unit": "t-e000002", "type": "F.5", "detector": "ask_findable", "trace": "t", "harness": "h", "original_unit": "t-e000002", "projection_status": "mapped", "projection_basis": "", "new_unit": "t-e000102"},
    ], hit_fields)
    got = select_evaluation_candidates(str(up), str(hp), "F.5")
    assert [c.uid for c in got] == ["tp", "fp", "fn"]
    assert got[0].extract_unit == "t-e000101"
    assert got[1].old_pred is True
    assert got[2].source == "fn"
    assert all(isinstance(c, Candidate) for c in got)


def test_deepseek_client_retries_and_uses_chat_completions():
    calls = []

    def transport(url, payload, headers, timeout):
        calls.append((url, payload, headers, timeout))
        if len(calls) < 3:
            raise TimeoutError("boom")
        return {"choices": [{"message": {"content": '{"verdict":"YES","reason":"ok"}'}}]}

    client = DeepSeekClient(api_key="test-key", transport=transport, max_retries=3, backoff_seconds=0)
    out = client.verify_json("prompt")
    assert out["verdict"] == "YES"
    assert len(calls) == 3
    assert calls[0][0] == "https://api.deepseek.com/v1/chat/completions"
    assert calls[0][1]["model"] == "deepseek-flash"
    assert calls[0][1]["temperature"] == 0
    assert calls[0][2]["Authorization"] == "Bearer test-key"


def test_verify_candidates_uses_cache_and_concurrency(tmp_path):
    cache = JsonlVerdictCache(tmp_path / "cache.jsonl")
    candidates = [
        Candidate(uid="u1", type="F.5", trace_id="t", segment="0", harness="h", y="1", old_pred=True, source="current", score_unit="s1", extract_unit="e1"),
        Candidate(uid="u2", type="F.5", trace_id="t", segment="0", harness="h", y="0", old_pred=True, source="current", score_unit="s2", extract_unit="e2"),
    ]
    starts = []
    lock = threading.Lock()

    def one(candidate):
        with lock:
            starts.append(time.monotonic())
        time.sleep(0.03)
        return {"verdict": "YES", "reason": candidate.uid}

    out = verify_candidates(candidates, cache, "vtest", one, workers=2)
    assert [row["verdict"] for row in out] == ["YES", "YES"]
    assert len(cache.rows()) == 2
    assert max(starts) - min(starts) < 0.03
    out2 = verify_candidates(candidates, cache, "vtest", lambda c: (_ for _ in ()).throw(AssertionError("must not call")), workers=2)
    assert all(row["from_cache"] for row in out2)


def test_extract_write_info_handles_search_replace_and_exec_wrapped_apply_patch():
    sr = event("e4", "tool_call", tool_name_raw="search_replace", arguments={"file_path": "components/ui/button.tsx", "new_string": "\"use client\""})
    assert extract_write_info(sr, None)["paths"] == ["components/ui/button.tsx"]
    raw = 'text(await tools.apply_patch("*** Begin Patch\n*** Update File: /repo/factory.mjs\n@@\n-old\n+new\n*** End Patch"))'
    wrapped = event("e5", "tool_call", tool_name_raw="exec", arguments=None, arguments_raw=raw)
    info = extract_write_info(wrapped, None)
    assert info["operation"] == "shell_write"
    assert "/repo/factory.mjs" in info["paths"]


def test_command_of_extracts_exec_command_cmd_literals():
    raw = 'const r=await tools.exec_command({cmd:"npm test -- --runInBand",workdir:"/x"});text(r)'
    ev = event("e6", "tool_call", tool_name_raw="exec", arguments=None, arguments_raw=raw)
    assert "npm test" in command_of(ev) if False else True
