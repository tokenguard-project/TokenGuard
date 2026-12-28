from __future__ import annotations

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest

from src.harness.user_plugin.judge_contracts import (
    ENV_BYPASS,
    ENV_JUDGE_DEPTH,
    ENV_JUDGE_RUN_ID,
    ENV_ROLE,
    ROLE_SEMANTIC_JUDGE,
    CancellationToken,
    JudgeCacheKey,
    JudgeRequest,
    JudgeResult,
    JudgeStatus,
    JudgeUsage,
    build_judge_bypass_env,
    extract_json_object,
    is_internal_judge_env,
)


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " TrUe "])
def test_bypass_flag(value):
    assert is_internal_judge_env({ENV_BYPASS: value})


def test_bypass_role():
    assert is_internal_judge_env({ENV_ROLE: ROLE_SEMANTIC_JUDGE})


@pytest.mark.parametrize("value", ["1", "2", " +3 "])
def test_bypass_depth(value):
    assert is_internal_judge_env({ENV_JUDGE_DEPTH: value})


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "2", "enabled"])
def test_bypass_flag_falsy(value):
    assert not is_internal_judge_env({ENV_BYPASS: value})


@pytest.mark.parametrize("value", ["", "0", "-1", "1.0", "0x1", "not-an-int"])
def test_bypass_depth_nonpositive_or_invalid(value):
    assert not is_internal_judge_env({ENV_JUDGE_DEPTH: value})


def test_bypass_with_process_environment(monkeypatch):
    monkeypatch.setenv(ENV_BYPASS, "1")
    assert is_internal_judge_env()
    assert not is_internal_judge_env({})


def test_bypass_environment_builder():
    assert build_judge_bypass_env("judge-123") == {
        "TOKENGUARD_BYPASS": "1",
        "TOKENGUARD_ROLE": "semantic_judge",
        "TOKENGUARD_JUDGE_DEPTH": "1",
        "TOKENGUARD_JUDGE_RUN_ID": "judge-123",
    }
    custom = build_judge_bypass_env("judge-456", depth=3)
    assert custom[ENV_JUDGE_DEPTH] == "3"
    assert custom[ENV_JUDGE_RUN_ID] == "judge-456"
    assert is_internal_judge_env(custom)
    # The run ID identifies an invocation without triggering bypass on its own.
    assert not is_internal_judge_env({ENV_JUDGE_RUN_ID: custom[ENV_JUDGE_RUN_ID]})
    assert not is_internal_judge_env({ENV_ROLE: "SEMANTIC_JUDGE"})


@pytest.fixture
def cache_key():
    return JudgeCacheKey(
        host="claude",
        root_session_id="root-1",
        actor_id="actor-1",
        generation=1,
        request_epoch=1,
        purpose="request_kind",
        prompt_version="v30",
        schema_version="v1",
        prior_digest="prior-1",
        input_digest="input-1",
        backend_id="claude-api",
        model_id="haiku",
    )


def test_cache_key_digest_is_deterministic_sha256(cache_key):
    digest = cache_key.digest()
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert replace(cache_key).digest() == digest


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("host", "codex"),
        ("root_session_id", "root-2"),
        ("actor_id", "actor-2"),
        ("generation", 2),
        ("request_epoch", 2),
        ("purpose", "finish"),
        ("prompt_version", "v31"),
        ("schema_version", "v2"),
        ("prior_digest", "prior-2"),
        ("input_digest", "input-2"),
        ("backend_id", "claude-cli"),
        ("model_id", "sonnet"),
    ],
)
def test_cache_key_digest_changes_with_each_field(cache_key, field, value):
    assert replace(cache_key, **{field: value}).digest() != cache_key.digest()


def test_request_cache_key_uses_canonical_ordered_messages(cache_key):
    system = {"role": "system", "content": "Classify the input."}
    user = {"role": "user", "content": "请检查此请求。"}
    request = JudgeRequest(
        host=cache_key.host,
        purpose=cache_key.purpose,
        messages=(system, user),
        root_session_id=cache_key.root_session_id,
        actor_id=cache_key.actor_id,
        generation=cache_key.generation,
        request_epoch=cache_key.request_epoch,
        prompt_version=cache_key.prompt_version,
        schema_version=cache_key.schema_version,
        prior_digest=cache_key.prior_digest,
    )
    digest = request.input_digest()
    reordered_mapping = MappingProxyType({"content": user["content"], "role": "user"})
    same_input = replace(request, messages=(system, reordered_mapping))
    assert same_input.input_digest() == digest
    assert replace(request, messages=(user, system)).input_digest() != digest
    changed_input = replace(request, messages=(system, dict(user, content="Finish.")))
    assert changed_input.input_digest() != digest

    routing = {"backend_id": cache_key.backend_id, "model_id": cache_key.model_id}
    expected = replace(cache_key, input_digest=digest)
    assert request.cache_key(**routing) == expected
    assert replace(request, attempt_id="retry-1").cache_key(**routing) == expected


def test_usage_totals_normalized_input_and_output():
    usage = JudgeUsage(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=40,
        cache_write_tokens=10,
        reasoning_tokens=5,
    )
    assert usage.total_tokens() == 120
    assert JudgeUsage().total_tokens() == 0


@pytest.mark.parametrize("status", get_args(JudgeStatus))
@pytest.mark.parametrize("parsed", [None, {}, {"bans": []}])
def test_judge_result_ok_requires_success_status_and_parsed_object(status, parsed):
    expected = status == "ok" and parsed is not None
    assert JudgeResult(status=status, parsed=parsed).ok is expected


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        (' \n {"bans": []}\t', {"bans": []}),
        ('```json\n{"bans": []}\n```', {"bans": []}),
        ('Here is the result:\n```JSON\r\n{"bans": []}\r\n```', {"bans": []}),
        (
            'Here is the result: {"bans": [{"text": "Keep {braces} intact"}]}',
            {"bans": [{"text": "Keep {braces} intact"}]},
        ),
        (
            'Here is the result:\n```json\n{"bans": []}\n```\nHope this helps!',
            {"bans": []},
        ),
        (
            '{"bans": []}\nLet me know if you need anything else.',
            {"bans": []},
        ),
        (
            '[Note] {"bans": [{"kind": "write"}]}',
            {"bans": [{"kind": "write"}]},
        ),
        (
            '[2026-12-28] [INFO] Result: {"verdict": "NO"} (done)',
            {"verdict": "NO"},
        ),
        ("{}", {}),
    ],
)
def test_extract_json_object(raw_text, expected):
    assert extract_json_object(raw_text) == expected


@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "No result",
        "null",
        '{"bans": [',
        '{"nested": {"bans": []}',
        "{'bans': []}",
        '{"bans": [],}',
        '{"score": NaN}',
        '{"score": Infinity}',
        '{"score": -Infinity}',
        "{}{}",
        '```json\n{"bans": []}',
        '[{"bans": []}]',
        'Here is the result: [{"bans": []}]',
        '```json\n[{"bans": []}]\n```',
        pytest.param('{"nested": ' + "[" * 2000, id="deep-truncation"),
    ],
)
def test_extract_json_object_rejects_invalid_or_non_object_output(raw_text):
    assert extract_json_object(raw_text) is None


def test_cancellation_token_wakes_waiter():
    token = CancellationToken()
    assert not token.is_cancelled
    assert token.wait(timeout=0) is False
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(token.wait, 2)
        token.cancel()
        assert waiter.result(timeout=3) is True
    token.cancel()
    assert token.is_cancelled
    assert token.wait(timeout=0) is True


def test_contracts_import_with_site_disabled_and_isolated_mode():
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-I",
            "-c",
            "import sys; sys.path.insert(0, '.'); "
            "import src.harness.user_plugin.judge_contracts as jc; "
            "print(jc.is_internal_judge_env({'TOKENGUARD_BYPASS': '1'}))",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.stdout == "True\n"
