"""Contract tests for WS4-C1: pinned_env_audit and opensource_host_probe (M-18, P-6, P-9)."""

from __future__ import annotations

import hashlib
import json
import socket
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE_DIR = REPO_ROOT / "tools" / "rq4-probe"
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

from src.engine.evaluation.baselines.step_event import BaselineEffectReceipt  # noqa: E402
from src.harness import harness_version_probe  # noqa: E402

import opensource_host_probe  # noqa: E402
import pinned_env_audit  # noqa: E402


def _make_dummy_file(path: Path, content: bytes = b"dummy") -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def test_pinned_audit_rejects_claude_2_1_340_and_2_1_233_and_codex_0_177_3(
    tmp_path: Path,
) -> None:
    claude_340, _ = _make_dummy_file(tmp_path / "claude_340.exe", b"claude-2.1.340")
    claude_233, _ = _make_dummy_file(tmp_path / "claude_233.exe", b"claude-2.1.233")
    codex_177, _ = _make_dummy_file(tmp_path / "codex_177.exe", b"codex-0.177.3")

    for bad_claude, ver_out in (
        (claude_340, "2.1.340 (Claude Code)\n"),
        (claude_233, "2.1.233 (Claude Code)\n"),
    ):
        with patch(
            "pinned_env_audit.probe_harness_version",
            side_effect=harness_version_probe.HarnessVersionProbeError("unsupported_version", "wrong"),
        ):
            recs = pinned_env_audit.audit_local_harnesses({"claude": bad_claude})
        assert len(recs) == 1
        assert recs[0].status in {"HASH_MISMATCH", "PROBE_MISMATCH"}

    with patch(
        "pinned_env_audit.probe_harness_version",
        side_effect=harness_version_probe.HarnessVersionProbeError("unsupported_version", "0.177.3"),
    ):
        recs = pinned_env_audit.audit_local_harnesses({"codex": codex_177})
    assert recs[0].status in {"HASH_MISMATCH", "PROBE_MISMATCH"}


def test_pinned_audit_opencode_shared_probe_and_dsh_not_ready(tmp_path: Path) -> None:
    oc_exe, oc_sha = _make_dummy_file(tmp_path / "opencode.exe", b"oc-v2.1.2")

    # 1. Correct output + matching SHA passes when shared probe accepts opencode v2.1.2.
    manifest_ok = {
        **pinned_env_audit.PINNED_MANIFEST,
        "opencode": {**pinned_env_audit.PINNED_MANIFEST["opencode"], "sha256": oc_sha, "size": 9},
    }
    with patch(
        "pinned_env_audit.probe_harness_version",
        return_value=harness_version_probe.HarnessVersionEvidence(
            host="opencode", version="2.1.2", executable=str(oc_exe)
        ),
    ):
        recs = pinned_env_audit.audit_local_harnesses(
            {"opencode": oc_exe},
            pinned_manifest=manifest_ok,
        )
    assert recs[0].status == "OK"
    assert recs[0].observed_version == "2.1.2"

    # 2. Version correct according to probe, but binary SHA-256 mismatch -> rejected!
    with patch(
        "pinned_env_audit.probe_harness_version",
        return_value=harness_version_probe.HarnessVersionEvidence(
            host="opencode", version="2.1.2", executable=str(oc_exe)
        ),
    ):
        recs_bad_sha = pinned_env_audit.audit_local_harnesses({"opencode": oc_exe})
    assert recs_bad_sha[0].status == "HASH_MISMATCH"

    # 3. Wrong prefix / version from shared probe -> rejected!
    with patch(
        "pinned_env_audit.probe_harness_version",
        side_effect=harness_version_probe.HarnessVersionProbeError("unparsable_output", "bad"),
    ):
        recs_bad_ver = pinned_env_audit.audit_local_harnesses(
            {"opencode": oc_exe},
            pinned_manifest=manifest_ok,
        )
    assert recs_bad_ver[0].status == "PROBE_MISMATCH"

    # 4. Missing DSH returns explicit NOT_READY (not mocked pass).
    missing_dsh = tmp_path / "missing_dsh" / "lib" / "bin.js"
    dsh_recs = pinned_env_audit.audit_local_harnesses({"dsh": missing_dsh})
    assert dsh_recs[0].status == "NOT_READY"


def test_pinned_audit_blocks_sensitive_paths(tmp_path: Path) -> None:
    for name in ("config.py", "auth.json", "opencode.db", "secret_key.txt", ".env"):
        bad = tmp_path / name
        bad.write_text("x", encoding="utf-8")
        with pytest.raises(pinned_env_audit.SensitivePathAccessError):
            pinned_env_audit.audit_local_harnesses({"claude": bad})


def test_probe_rejects_baseline_receipt_claiming_applied_without_next_request_diff() -> None:
    before_req = {"messages": [{"role": "user", "content": "LONG_SENTINEL_OUTPUT"}]}
    after_unchanged = {"messages": [{"role": "user", "content": "LONG_SENTINEL_OUTPUT"}]}
    receipt = BaselineEffectReceipt(
        baseline_name="coact",
        action="compress",
        applied_to_next_request=True,
        note="d1",
    )
    ver = opensource_host_probe.verify_baseline_effect(
        action="compress",
        before_request=before_req,
        next_request=after_unchanged,
        execution_evidence={"old_sentinel": "LONG_SENTINEL_OUTPUT", "expected_text": "SHORT_SUMMARY"},
        transport_evidence={"delivered": True},
        receipt=receipt,
    )
    assert ver.effect_verified is False
    assert ver.applied_to_next_request is False


def test_probe_verifies_hard_stop_with_zero_subsequent_requests() -> None:
    receipt = BaselineEffectReceipt(
        baseline_name="more_with_less",
        action="hard_stop",
        applied_to_next_request=False,
        note="mwl-stop-1",
    )
    ver = opensource_host_probe.verify_baseline_effect(
        action="hard_stop",
        before_request={"messages": [{"role": "user", "content": "step 12"}]},
        next_request=None,
        execution_evidence={
            "termination_reason": "budget_hard_stop",
            "retry_chain_closed": True,
            "subsequent_physical_requests": 0,
        },
        transport_evidence={"delivered": True},
        receipt=receipt,
    )
    assert ver.effect_verified is True
    assert ver.applied_to_next_request is False


def test_probe_marks_host_fail_when_usage_missing_or_zero_filled_on_sent_request() -> None:
    sent = [{"request_id": "req-1"}, {"request_id": "req-2"}]
    bad_usage = [
        {"request_id": "req-1", "present": True, "input_tokens": 100, "output_tokens": 20},
        {"request_id": "req-2", "present": False, "input_tokens": 0, "output_tokens": 0},
    ]
    report = opensource_host_probe.verify_host_usage_completeness(sent, bad_usage)
    assert report.passed is False
    assert report.zero_filled_unknowns == 1


def test_probe_scorecard_includes_full_arm_and_forbids_ours_savings_data() -> None:
    assert "FULL" in opensource_host_probe.PROBE_ARM_MATRIX
    assert "V0" in opensource_host_probe.PROBE_ARM_MATRIX

    with pytest.raises(ValueError):
        opensource_host_probe.build_selection_scorecard(
            opencode_scores={"d1": 30, "d2": 25, "d3": 18, "d4": 14},
            dsh_scores={"d1": 32, "d2": 27, "d3": 19, "d4": 13},
            ours_savings={"net_token_savings": 12345},
        )


def test_offline_contract_mode_makes_zero_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network call attempted during offline-contract mode")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    report = opensource_host_probe.run_offline_contract_probe(
        repo_root=REPO_ROOT,
        out_dir=tmp_path / "probe_out",
    )
    assert report["mode"] == "offline-contract"
    assert set(report["arms"]) >= {"V0", "V", "FULL", "Prompt", "CoACT", "Graphectory", "MwL", "Supervisor"}
    assert "ours_savings" not in json.dumps(report)
    assert (tmp_path / "probe_out" / "stage0_static_gap_matrix.json").is_file()


def test_pinned_audit_verifies_dsh_node_sha256_and_matches_experiment_lock(
    tmp_path: Path,
) -> None:
    """HF-04B: audit_local_harnesses checks DSH node.exe sha256 and matches SSOT."""

    from src.engine.agent_adapters.harness_identity import (
        EXPERIMENT_LOCKED_BINARY_SHA256,
    )

    for host, sha in EXPERIMENT_LOCKED_BINARY_SHA256.items():
        assert pinned_env_audit.PINNED_MANIFEST[host]["sha256"] == sha

    dsh_root = tmp_path / "dsh-0.2.3-alpha.3"
    bin_js, bin_sha = _make_dummy_file(
        dsh_root / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js",
        b"console.log('0.2.3-alpha.3');\n",
    )
    _, lock_sha = _make_dummy_file(
        dsh_root / "package-lock.json",
        b'{"lockfileVersion":3}\n',
    )
    node_exe, good_node_sha = _make_dummy_file(
        tmp_path / "good_node.exe", b"good-node-binary"
    )
    bad_node_exe, _ = _make_dummy_file(
        tmp_path / "bad_node.exe", b"tampered-node-binary"
    )
    manifest = {
        **pinned_env_audit.PINNED_MANIFEST,
        "dsh": {
            **pinned_env_audit.PINNED_MANIFEST["dsh"],
            "sha256": bin_sha,
            "lockfile_sha256": lock_sha,
            "node_sha256": good_node_sha,
        },
    }

    bad_recs = pinned_env_audit.audit_local_harnesses(
        {"dsh": bin_js},
        pinned_manifest=manifest,
        node_path=bad_node_exe,
    )
    assert len(bad_recs) == 1
    assert bad_recs[0].status == "HASH_MISMATCH"
    assert "node" in bad_recs[0].detail.lower()

    with patch(
        "pinned_env_audit.harness_version_probe.probe_dsh_node_version",
        return_value=harness_version_probe.HarnessVersionEvidence(
            host="dsh", version="0.2.3-alpha.3", executable=str(bin_js)
        ),
    ):
        ok_recs = pinned_env_audit.audit_local_harnesses(
            {"dsh": bin_js},
            pinned_manifest=manifest,
            node_path=node_exe,
        )
    assert len(ok_recs) == 1
    assert ok_recs[0].status == "OK"
