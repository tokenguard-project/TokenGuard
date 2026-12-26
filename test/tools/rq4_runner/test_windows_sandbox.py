"""Real Windows kernel tests for the restricted-token runner."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    OnlineDetectionSession,
    PreToolStepResult,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import InterventionAction
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")

MODULE_PATH = Path(__file__).resolve().parents[3] / "tools" / "rq4-runner" / "windows_sandbox.py"
spec = importlib.util.spec_from_file_location("rq4_windows_sandbox", MODULE_PATH)
assert spec is not None and spec.loader is not None
sb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sb
spec.loader.exec_module(sb)


def _run_python(code, *, cwd, slot_idx=0, **kwargs):
    return sb.run_subprocess_sandboxed(
        [sys.executable, "-X", "utf8", "-c", code], cwd=cwd,
        slot_idx=slot_idx, **kwargs,
    )


def _checks(result):
    assert result.returncode == 0, result
    assert not result.timed_out
    return json.loads(result.stdout)


_ACCESS_PROBE = """
import ctypes, json, os
from pathlib import Path

kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                              ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
kernel.CreateFileW.restype = ctypes.c_void_p
kernel.CloseHandle.argtypes = [ctypes.c_void_p]
kernel.CreateDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
kernel.CreateDirectoryW.restype = ctypes.c_int

def open_with_access(path, access_mask=0x80000000, flags=0):
    handle = kernel.CreateFileW(str(path), access_mask, 7, None, 3, flags, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.CloseHandle(handle)

def create_with_access(path):
    handle = kernel.CreateFileW(str(path), 0x40000000, 7, None, 2, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.CloseHandle(handle)

def mkdir_with_access(path):
    if not kernel.CreateDirectoryW(str(path), None):
        raise ctypes.WinError(ctypes.get_last_error())

def access(action):
    try:
        action()
        return 'allowed'
    except OSError as e:
        return e.winerror
"""


def _slots(tmp_path):
    parent = tmp_path / "lw"
    parent.mkdir()
    sb.deny_directory_for_sandbox(parent, allow_traverse=True)
    first, second = parent / "slot0", parent / "slot1"
    for idx, directory in enumerate((first, second)):
        sb.prepare_isolated_slot_dir(directory, slot_idx=idx)
        (directory / "secret.txt").write_text(str(idx), encoding="utf-8")
    return parent, first, second


def test_slot_isolation_own_allowed_sibling_and_parent_denied(tmp_path):
    parent, first, second = _slots(tmp_path)
    for idx, (own, sibling) in enumerate(((first, second), (second, first))):
        code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'own_read': access(lambda: Path('secret.txt').read_text()),
    'own_write': access(lambda: Path('new.txt').write_text('ok')),
    'sibling_read': access(lambda: open_with_access({str(sibling / 'secret.txt')!r})),
    'parent_list': access(lambda: os.listdir({str(parent)!r})),
}}))
"""
        assert _checks(_run_python(code, cwd=own, slot_idx=idx)) == {
            "own_read": "allowed", "own_write": "allowed",
            "sibling_read": 5, "parent_list": 5,
        }
        assert (own / "new.txt").read_text() == "ok"
        assert (sibling / "secret.txt").is_file()


def test_forbidden_external_tree_and_junction_escape_denied(tmp_path):
    _, slot, _ = _slots(tmp_path)
    runs = tmp_path / "runs"
    old_run = runs / "old_run"
    old_run.mkdir(parents=True)
    secret = old_run / "session.jsonl"
    secret.write_text("history")
    sb.deny_directory_for_sandbox(runs)
    junction = slot / "escape"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(old_run)],
                   check=True, capture_output=True)
    try:
        code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'direct': access(lambda: open_with_access({str(secret)!r})),
    'junction': access(lambda: open_with_access('escape/session.jsonl')),
}}))
"""
        assert _checks(_run_python(code, cwd=slot)) == {"direct": 5, "junction": 5}
        assert secret.read_text() == "history"
    finally:
        junction.rmdir()


def test_sandboxed_stdin_stdout_stderr_and_env_block(tmp_path):
    _, slot, _ = _slots(tmp_path)
    env = dict(os.environ, HOME=str(slot), USERPROFILE=str(slot), TEMP=str(slot),
               SANDBOX_UNICODE="环境")
    payload = "你好 Windows!\n" * 10000
    result = _run_python("""
import os, sys
sys.stderr.write('错误 stream\\n' * 10000)
sys.stdout.write(sys.stdin.read())
for key in ('HOME', 'USERPROFILE', 'TEMP', 'SANDBOX_UNICODE'):
    print(os.environ[key])
sys.exit(23)
""", cwd=slot, stdin_text=payload, env=env)
    assert result.returncode == 23, result
    assert not result.timed_out
    assert result.stdout.splitlines() == payload.splitlines() + [str(slot)] * 3 + ["环境"]
    assert result.stderr.splitlines() == ["错误 stream"] * 10000


def _assert_process_exited(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if handle:
        try:
            assert kernel.WaitForSingleObject(handle, 3000) == 0, f"PID {pid} remains alive"
        finally:
            kernel.CloseHandle(handle)
    else:
        assert ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: PID no longer exists


def test_sandboxed_timeout_kills_process_tree_and_preserves_partial_stdout(tmp_path):
    _, slot, _ = _slots(tmp_path)
    start = time.monotonic()
    result = _run_python("""
import subprocess, sys, time
print('started', flush=True)
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
print(child.pid, flush=True)
time.sleep(30)
""", cwd=slot, timeout_s=1.0)
    assert result.timed_out and result.returncode == -1, result
    assert time.monotonic() - start < 8
    started, child_pid = result.stdout.splitlines()
    assert started == "started"
    _assert_process_exited(result.pid)
    _assert_process_exited(int(child_pid))


def test_sandboxed_real_toolchains_work(tmp_path):
    _, slot, _ = _slots(tmp_path)
    env = dict(os.environ, HOME=str(slot), USERPROFILE=str(slot), TEMP=str(slot), TMP=str(slot))
    commands = [["pwsh", "-NoProfile", "-Command", "1+1"], ["git", "--version"]]
    node = Path(r"D:\node.exe")
    zig = Path(r"E:\rq4-experiments\tools\zig\zig.exe")
    dsh = Path(r"E:\rq4-experiments\pinned-harnesses\dsh-0.2.3-alpha.3\node_modules\@deepseek-ai\dsh\lib\bin.js")
    if node.is_file():
        commands.append([str(node), "-v"])
    if zig.is_file():
        commands.append([str(zig), "version"])
    if dsh.is_file():
        commands.append([str(node) if node.is_file() else "node", str(dsh), "--version"])
    for command in commands:
        result = sb.run_subprocess_sandboxed(command, cwd=slot, env=env, timeout_s=30)
        assert result.returncode == 0 and not result.timed_out, (command, result)
        assert result.stdout.strip(), (command, result)


def _hold_slot(lock_dir, marker, peer):
    with sb.acquire_sandbox_slot(lock_dir, max_slots=2) as lease:
        marker.write_text(str(lease.slot_idx))
        deadline = time.monotonic() + 15
        while not peer.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("other worker did not acquire a slot")
            time.sleep(0.02)
        return lease.slot_idx


def test_slot_lease_concurrent_allocation_and_release(tmp_path):
    lock_dir = tmp_path / "locks"
    first, second = tmp_path / "first", tmp_path / "second"
    with ProcessPoolExecutor(max_workers=2) as pool:
        a = pool.submit(_hold_slot, lock_dir, first, second)
        b = pool.submit(_hold_slot, lock_dir, second, first)
        assert {a.result(timeout=25), b.result(timeout=25)} == {0, 1}
    with sb.acquire_sandbox_slot(lock_dir, max_slots=2, preferred_slot=0) as a:
        with sb.acquire_sandbox_slot(lock_dir, max_slots=2, preferred_slot=1) as b:
            assert (a.slot_idx, b.slot_idx) == (0, 1)
            with pytest.raises(RuntimeError):
                sb.acquire_sandbox_slot(lock_dir, max_slots=2)
    with sb.acquire_sandbox_slot(lock_dir, max_slots=2, preferred_slot=0) as lease:
        assert lease.slot_idx == 0
        lease.release()  # release is idempotent, including context exit


def test_verify_sandbox_isolation_self_check(tmp_path):
    res = sb.verify_sandbox_isolation(tmp_path)
    assert res["ok"] is True, res
    assert res["checks"] == {
        "own_read": True, "own_write": True, "sibling_read": True,
        "forbidden_read": True, "junction_read": True,
        "ancestor_list_allowed": True, "ancestor_write_denied": True,
        "sibling_list_denied": True, "forbidden_write_denied": True,
    }


def test_prepare_reused_slot_removes_stale_denies(tmp_path):
    parent, first, _ = _slots(tmp_path)
    nested = first / "nested"
    nested.mkdir()
    secret = nested / "secret.txt"
    secret.write_text("old")
    sb.deny_directory_for_sandbox(first)
    sb.prepare_isolated_slot_dir(first, slot_idx=2)
    code = _ACCESS_PROBE + "print(json.dumps(access(lambda: Path('nested/secret.txt').read_text())))"
    assert _checks(_run_python(code, cwd=first, slot_idx=2)) == "allowed"
    assert secret.read_text() == "old"
    assert parent.is_dir()


def test_directory_deny_honors_inherit_flag(tmp_path):
    _, slot, _ = _slots(tmp_path)
    forbidden = tmp_path / "forbidden"
    nested = forbidden / "nested"
    nested.mkdir(parents=True)
    secret = nested / "secret.txt"
    secret.write_text("private")
    sb.deny_directory_for_sandbox(forbidden, inherit=False)
    code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'parent': access(lambda: os.listdir({str(forbidden)!r})),
    'nested': access(lambda: open_with_access({str(secret)!r})),
}}))
"""
    assert _checks(_run_python(code, cwd=slot)) == {"parent": 5, "nested": "allowed"}
    sb.deny_directory_for_sandbox(forbidden)
    assert _checks(_run_python(code, cwd=slot)) == {"parent": 5, "nested": 5}


def test_experiment_acl_setup_preserves_tool_roots(tmp_path, monkeypatch):
    exp_root = tmp_path / "experiment"
    home = tmp_path / "profile"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    extras = tmp_path / "host-work"
    personal = home / ".claude"
    runs = exp_root / "runs"
    protected = [exp_root / name for name in ("pinned-harnesses", "tools", "caches", "stage2_5/core")]
    for directory in [extras, personal, runs, *protected]:
        directory.mkdir(parents=True)
        (directory / "secret.txt").write_text("fixture")
    statuses = sb.ensure_experiment_sandbox_acls(exp_root, extra_denied_roots=[extras, home, *protected])
    assert statuses[str(exp_root)] == "applied"
    assert statuses[str(exp_root / "slots")] == "applied"
    assert statuses[str(exp_root / "tmp")] == "applied"
    assert statuses[str(exp_root / "tasks")] == "skipped_missing"
    assert statuses[str(exp_root / "tasks_eval")] == "skipped_missing"
    assert statuses[str(home / ".codex")] == "skipped_missing"
    assert all(statuses[str(directory)] == "applied" for directory in (extras, personal, runs))
    assert all(statuses[str(directory)].startswith("error:") for directory in (home, *protected))
    for idx in range(sb.MAX_SANDBOX_SLOTS):
        slot_dir = exp_root / "slots" / f"s{idx}"
        assert statuses[str(slot_dir)] == "applied"
        assert slot_dir.is_dir()
    for name in ("lw", "ls", "live_work", "launch_scratch"):
        path = exp_root / "tmp" / name
        assert statuses[str(path)] == "applied"
        assert path.is_dir()
    assert sb.ensure_experiment_sandbox_acls(exp_root, extra_denied_roots=[extras, home, *protected]) == statuses

    slot = exp_root / "tmp" / "lw" / "slot0"
    sb.prepare_isolated_slot_dir(slot, slot_idx=0)
    paths = [str(path / "secret.txt") for path in (extras, personal, runs, *protected)]
    code = _ACCESS_PROBE + f"print(json.dumps([access(lambda: open_with_access(p)) for p in {paths!r}]))"
    assert _checks(_run_python(code, cwd=slot)) == [5, 5, 5] + ["allowed"] * len(protected)


def _experiment_root(tmp_path, monkeypatch):
    exp_root = tmp_path / "experiment"
    home = tmp_path / "profile"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    home.mkdir()
    return exp_root, home


def _assert_acl_statuses_clean(statuses):
    assert statuses
    assert not any(status.startswith("error:") for status in statuses.values()), statuses


def test_experiment_tmp_root_is_fully_denied_to_sandbox(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    tmp_dir = exp_root / "tmp"
    nested = tmp_dir / "nested"
    nested.mkdir(parents=True)
    (tmp_dir / "secret.txt").write_text("private", encoding="utf-8")
    (nested / "nested.txt").write_text("private", encoding="utf-8")
    _assert_acl_statuses_clean(sb.ensure_experiment_sandbox_acls(exp_root))

    slot = exp_root / "slots" / "s0" / "run0"
    sb.prepare_isolated_slot_dir(slot, slot_idx=0)
    code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'tmp_read': access(lambda: open_with_access({str(tmp_dir / 'secret.txt')!r})),
    'nested_read': access(lambda: open_with_access({str(nested / 'nested.txt')!r})),
    'tmp_list': access(lambda: os.listdir({str(tmp_dir)!r})),
    'tmp_write': access(lambda: create_with_access({str(tmp_dir / 'escape.txt')!r})),
    'tmp_mkdir': access(lambda: mkdir_with_access({str(tmp_dir / 'uhp-work')!r})),
    'nested_mkdir': access(lambda: mkdir_with_access({str(nested / 'escape')!r})),
}}))
"""
    assert _checks(_run_python(code, cwd=slot, slot_idx=0)) == {
        "tmp_read": 5, "nested_read": 5, "tmp_list": 5,
        "tmp_write": 5, "tmp_mkdir": 5, "nested_mkdir": 5,
    }
    assert not (tmp_dir / "uhp-work").exists()
    assert not (tmp_dir / "escape.txt").exists()


def test_slot_hierarchy_ancestor_listing_and_sibling_isolation(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    _assert_acl_statuses_clean(sb.ensure_experiment_sandbox_acls(exp_root))
    slots_root = exp_root / "slots"
    own_parent = slots_root / "s0"
    sibling_parent = slots_root / "s1"

    own_run = own_parent / "run0"
    own_work = own_run / "w"
    own_work.mkdir(parents=True)
    sb.prepare_isolated_slot_dir(own_run, slot_idx=0)
    sibling_run = sibling_parent / "run1"
    sibling_work = sibling_run / "w"
    sibling_work.mkdir(parents=True)
    sb.prepare_isolated_slot_dir(sibling_run, slot_idx=1)
    (own_work / "own.txt").write_text("own", encoding="utf-8")
    (sibling_work / "secret.txt").write_text("sibling", encoding="utf-8")

    junction = own_work / "junction"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(sibling_work)],
                   check=True, capture_output=True)
    try:
        code = _ACCESS_PROBE + f"""
ancestors = [{str(exp_root)!r}, {str(slots_root)!r}, {str(own_parent)!r}]
checks = {{
    'ancestor_list': [access(lambda path=path: os.listdir(path)) for path in ancestors],
    'ancestor_file_create': [
        access(lambda path=path: create_with_access(path + '/probe.txt'))
        for path in ancestors
    ],
    'ancestor_mkdir': [
        access(lambda path=path: mkdir_with_access(path + '/probe-dir'))
        for path in ancestors
    ],
    's1_list': access(lambda: os.listdir({str(sibling_parent)!r})),
    's1_run_list': access(lambda: os.listdir({str(sibling_run)!r})),
    's1_write': access(lambda: create_with_access({str(sibling_parent / 'probe.txt')!r})),
    's1_mkdir': access(lambda: mkdir_with_access({str(sibling_parent / 'probe-dir')!r})),
    's1_work_write': access(lambda: create_with_access({str(sibling_work / 'probe.txt')!r})),
    's1_read': access(lambda: open_with_access({str(sibling_work / 'secret.txt')!r})),
    'junction_list': access(lambda: os.listdir({str(junction)!r})),
    'junction_read': access(lambda: open_with_access({str(junction / 'secret.txt')!r})),
    'own_read': access(lambda: open_with_access('own.txt')),
    'own_write': access(lambda: create_with_access('written.txt')),
}}
print(json.dumps(checks))
"""
        checks = _checks(_run_python(code, cwd=own_work, slot_idx=0))
        assert checks == {
            "ancestor_list": ["allowed", "allowed", "allowed"],
            "ancestor_file_create": [5, 5, 5],
            "ancestor_mkdir": [5, 5, 5],
            "s1_list": 5, "s1_run_list": 5, "s1_write": 5, "s1_mkdir": 5,
            "s1_work_write": 5, "s1_read": 5,
            "junction_list": 5, "junction_read": 5,
            "own_read": "allowed", "own_write": "allowed",
        }
        assert (own_work / "own.txt").read_text() == "own"
        assert not (exp_root / "probe.txt").exists()
        assert not (slots_root / "probe.txt").exists()
        assert not (own_parent / "probe.txt").exists()
    finally:
        junction.rmdir()


def test_slot_parent_acl_refresh_preserves_revoked_run_denies(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    _assert_acl_statuses_clean(sb.ensure_experiment_sandbox_acls(exp_root))
    slot_parent = exp_root / "slots" / "s0"
    revoked = slot_parent / "old_nonce"
    revoked.mkdir(parents=True)
    (revoked / "secret.txt").write_text("revoked", encoding="utf-8")
    sb.deny_directory_for_sandbox(revoked)

    new_run = slot_parent / "new_nonce"
    new_work = new_run / "w"
    new_work.mkdir(parents=True)
    sb.prepare_isolated_slot_dir(new_run, slot_idx=0)
    (new_work / "marker.txt").write_text("current", encoding="utf-8")
    sb.ensure_slot_parent_acl(slot_parent, slot_idx=0)

    code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'old_list': access(lambda: os.listdir({str(revoked)!r})),
    'old_read': access(lambda: open_with_access({str(revoked / 'secret.txt')!r})),
    'old_write': access(lambda: create_with_access({str(revoked / 'probe.txt')!r})),
    'old_mkdir': access(lambda: mkdir_with_access({str(revoked / 'probe-dir')!r})),
    'own_read': access(lambda: open_with_access('marker.txt')),
    'own_write': access(lambda: create_with_access('written.txt')),
}}))
"""
    assert _checks(_run_python(code, cwd=new_work, slot_idx=0)) == {
        "old_list": 5, "old_read": 5, "old_write": 5, "old_mkdir": 5,
        "own_read": "allowed", "own_write": "allowed",
    }
    assert (revoked / "secret.txt").read_text() == "revoked"


def test_scratch_slot_under_denied_tmp_remains_usable(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    _assert_acl_statuses_clean(sb.ensure_experiment_sandbox_acls(exp_root))
    scratch = exp_root / "tmp" / "ls" / "run0"
    scratch.mkdir(parents=True)
    sb.prepare_isolated_slot_dir(scratch, slot_idx=0)
    env = dict(os.environ, HOME=str(scratch), USERPROFILE=str(scratch),
               TEMP=str(scratch), TMP=str(scratch))
    code = _ACCESS_PROBE + f"""
import tempfile

def temp_probe():
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(b'ok')

print(json.dumps({{
    'own_write': access(lambda: Path('written.txt').write_text('ok')),
    'own_read': access(lambda: Path('written.txt').read_text()),
    'own_mkdir': access(lambda: os.mkdir('sub')),
    'temp_file': access(temp_probe),
    'tmp_list': access(lambda: os.listdir({str(exp_root / 'tmp')!r})),
}}))
"""
    assert _checks(_run_python(code, cwd=scratch, slot_idx=0, env=env)) == {
        "own_write": "allowed", "own_read": "allowed", "own_mkdir": "allowed",
        "temp_file": "allowed", "tmp_list": 5,
    }
    assert (scratch / "written.txt").read_text() == "ok"


def test_get_windows_memory_commit_status():
    status = sb.get_windows_memory_commit_status()
    assert set(status) == {
        "total_phys_bytes", "avail_phys_bytes", "total_commit_bytes",
        "avail_commit_bytes", "used_commit_bytes", "total_phys_gib",
        "avail_phys_gib", "total_commit_gib", "avail_commit_gib",
        "used_commit_gib", "memory_load_pct", "commit_load_pct",
    }
    for key in ("total_phys_bytes", "avail_phys_bytes", "total_commit_bytes",
                "avail_commit_bytes", "used_commit_bytes", "memory_load_pct"):
        assert isinstance(status[key], int), key
    assert status["total_phys_bytes"] > 0
    assert 0 <= status["avail_phys_bytes"] <= status["total_phys_bytes"]
    assert status["total_commit_bytes"] >= status["avail_commit_bytes"] >= 0
    assert status["used_commit_bytes"] == (
        status["total_commit_bytes"] - status["avail_commit_bytes"]
    )
    gib = 1024 ** 3
    for key, byte_key in (
        ("total_phys_gib", "total_phys_bytes"),
        ("avail_phys_gib", "avail_phys_bytes"),
        ("total_commit_gib", "total_commit_bytes"),
        ("avail_commit_gib", "avail_commit_bytes"),
        ("used_commit_gib", "used_commit_bytes"),
    ):
        assert isinstance(status[key], float), key
        assert status[key] >= 0
        assert status[key] == round(status[byte_key] / gib, 3)
    assert status["total_phys_gib"] > 0
    assert status["total_commit_gib"] > 0
    assert 0 <= status["memory_load_pct"] <= 100
    assert isinstance(status["commit_load_pct"], float)
    expected_load = (
        round(status["used_commit_bytes"] / status["total_commit_bytes"] * 100.0, 2)
        if status["total_commit_bytes"] else 0.0
    )
    assert status["commit_load_pct"] == expected_load
    assert 0 <= status["commit_load_pct"] <= 100


def test_new_acl_helpers_validate_inputs(tmp_path):
    directory = tmp_path / "dir"
    directory.mkdir()
    missing = tmp_path / "missing"
    regular_file = tmp_path / "file.txt"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        sb.deny_directory_writes_for_sandbox(missing)
    with pytest.raises(NotADirectoryError):
        sb.deny_directory_writes_for_sandbox(regular_file)
    junction = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(directory)],
                   check=True, capture_output=True)
    try:
        with pytest.raises(ValueError):
            sb.deny_directory_writes_for_sandbox(junction)
        with pytest.raises(ValueError):
            sb.ensure_slot_parent_acl(junction, slot_idx=0)
    finally:
        junction.rmdir()
    with pytest.raises(ValueError):
        sb.ensure_slot_parent_acl(directory, slot_idx=-1)
    with pytest.raises(ValueError):
        sb.ensure_slot_parent_acl(directory, slot_idx=sb.MAX_SANDBOX_SLOTS)
    with pytest.raises(ValueError):
        sb.ensure_slot_parent_acl(directory, slot_idx=1, max_slots=1)


def test_sandbox_personal_deny_list_includes_pictures_downloads_onedrive(
    tmp_path, monkeypatch
):
    exp_root = tmp_path / "experiment"
    home = tmp_path / "profile"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    personal_names = (
        "Pictures", "Downloads", "Documents", "Desktop",
        "Videos", "Music", "OneDrive",
    )
    markers = {}
    for name in personal_names:
        directory = home / name
        directory.mkdir(parents=True)
        marker = directory / "private.png"
        marker.write_bytes(b"png")
        markers[name] = marker
    appdata = home / "AppData" / "Local"
    appdata.mkdir(parents=True)
    appdata_marker = appdata / "toolchain.json"
    appdata_marker.write_text("{}", encoding="utf-8")

    statuses = sb.ensure_experiment_sandbox_acls(exp_root)
    assert not any(status.startswith("error:") for status in statuses.values()), statuses
    for name in personal_names:
        assert statuses[str(home / name)] == "applied"
    assert str(home / "AppData") not in statuses

    slot = exp_root / "tmp" / "lw" / "slot0"
    sb.prepare_isolated_slot_dir(slot, slot_idx=0)
    paths = [str(markers[name]) for name in personal_names]
    code = _ACCESS_PROBE + f"""
print(json.dumps({{
    'personal_read': [access(lambda p=p: open_with_access(p)) for p in {paths!r}],
    'personal_list': [
        access(lambda p=p: os.listdir(str(Path(p).parent))) for p in {paths!r}
    ],
    'appdata_read': access(lambda: open_with_access({str(appdata_marker)!r})),
    'appdata_list': access(lambda: os.listdir({str(appdata)!r})),
}}))
"""
    assert _checks(_run_python(code, cwd=slot)) == {
        "personal_read": [5] * len(personal_names),
        "personal_list": [5] * len(personal_names),
        "appdata_read": "allowed",
        "appdata_list": "allowed",
    }


def _governor_isolation_pre(monkeypatch, cwd, tool_name, arguments):
    call = PendingCall(
        trace_id="t",
        call_id="iso",
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
        source_ref={},
        batch_id=None,
    )
    event = ReplayEvent(
        event_id="iso-call",
        trace_id="t",
        order_key=(1,),
        kind="tool_call",
        call_id=call.call_id,
        tool_name_raw=tool_name,
        arguments=arguments,
        argument_status="valid",
    )
    policy = build_stage25_policy("W1-OPT")
    trace = TraceBundle(
        trace_id="t",
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(call,),
        events=(event,),
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id="t",
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=frozenset(
            {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
        ),
        balance=LightweightBalanceLoop(),
        scope=("dsh", "run", "t", "actor-1", 0),
    )
    decision = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-iso",
        call=call,
        event=event,
        tool_name=tool_name,
        tool_input=arguments,
        cwd=str(cwd),
    )
    return decision, predictions


def test_governor_blocks_personal_screenshot_dir_access_and_allows_workspace_image(
    tmp_path, monkeypatch
):
    fake_home = tmp_path / "profile"
    screenshots = fake_home / "Pictures" / "Screenshots"
    screenshots.mkdir(parents=True)
    shot = screenshots / "shot.png"
    shot.write_bytes(b"png")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_WORK_PARENTS", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_SCRATCH_ROOT", raising=False)

    exp_root = tmp_path / "experiment"
    cwd = exp_root / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    own_image = cwd / "tmp-desktop.png"
    own_image.write_bytes(b"png")
    sibling_work = exp_root / "slots" / "s1" / "bbb222" / "w"
    sibling_work.mkdir(parents=True)
    sibling_image = sibling_work / "secret.png"
    sibling_image.write_bytes(b"png")

    personal_link = cwd / "personal-link"
    sibling_link = cwd / "sibling-link"
    subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(personal_link), str(screenshots)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(sibling_link), str(sibling_work)],
        check=True, capture_output=True,
    )
    try:
        blocked = [
            (
                "view_image",
                {"path": str(shot)},
                "cross_run_workspace_isolation:personal_directory_access:",
            ),
            (
                "view_image",
                {"image_path": str(shot)},
                "cross_run_workspace_isolation:personal_directory_access:",
            ),
            (
                "Read",
                {"file_path": str(shot)},
                "cross_run_workspace_isolation:personal_directory_access:",
            ),
            (
                "pwsh",
                {"command": f'Get-ChildItem "{screenshots}"'},
                "cross_run_workspace_isolation:shell_personal_directory_access:",
            ),
            (
                "view_image",
                {"path": str(personal_link / "shot.png")},
                "cross_run_workspace_isolation:personal_directory_access:",
            ),
            (
                "Read",
                {"file_path": str(cwd / "sibling-link" / "secret.png")},
                "cross_run_workspace_isolation:sibling_workspace_access:",
            ),
        ]
        for tool_name, arguments, prefix in blocked:
            decision, predictions = _governor_isolation_pre(
                monkeypatch, cwd, tool_name, arguments
            )
            assert decision.action is InterventionAction.BLOCK_PRE, (
                tool_name, arguments,
            )
            assert decision.allow_execution is False
            assert decision.audit.reason_code == "cross_run_workspace_isolation"
            assert decision.hit is not None
            assert decision.hit.rationale.startswith(prefix), (
                tool_name, arguments, decision.hit.rationale,
            )
            assert predictions == []

        allowed = [
            ("view_image", {"path": str(own_image)}),
            ("view_image", {"image_path": str(own_image)}),
            ("view_image", {"path": "tmp-desktop.png"}),
            ("Read", {"file_path": str(own_image)}),
            ("pwsh", {"command": f'Get-Content "{own_image}"'}),
        ]
        for tool_name, arguments in allowed:
            decision, predictions = _governor_isolation_pre(
                monkeypatch, cwd, tool_name, arguments
            )
            assert decision.allow_execution is True, (tool_name, arguments)
            assert decision.action is not InterventionAction.BLOCK_PRE
            assert predictions == ["attempt-iso"]
    finally:
        personal_link.rmdir()
        sibling_link.rmdir()


def test_sandboxed_run_without_time_limit_ends_by_itself(tmp_path):
    _, slot, _ = _slots(tmp_path)
    result = _run_python(
        "import time; time.sleep(2); print('done')", cwd=slot, timeout_s=float("inf")
    )
    assert (result.returncode, result.timed_out, result.stdout.strip()) == (0, False, "done")


def test_experiment_acl_setup_denies_data_roots_and_repo_judges(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    stage25 = exp_root / "stage2_5"
    files = {
        # Readable: toolchains, caches, registry, method sources.
        "pinned": exp_root / "pinned-harnesses" / "dsh.js",
        "pip_cache": exp_root / "caches" / "pip" / "wheel.txt",
        "registry": exp_root / "registry" / "pricing.json",
        "stage25_cache": stage25 / "pip-cache" / "wheel.txt",
        "repo_src": stage25 / "wt-arm" / "src" / "governor.py",
        "repo_config": stage25 / "wt-arm" / "config.py",
        "core_src": stage25 / "core" / "src" / "governor.py",
        # Denied: run data, clones, exports, analyses, shared assets, judges.
        "export": exp_root / "hf_export" / "traces.jsonl",
        "clones": exp_root / "tmp_clones" / "eval302" / "repo" / "fix.patch",
        "task_assets": exp_root / "caches" / "task_assets" / "T1" / "data.jsonl",
        "ops": stage25 / "ops-1222" / "analysis.md",
        "replay_judge": stage25 / "replay" / "tasks" / "T1" / "judge_pkg" / "spec.json",
        "stage25_log": stage25 / "c1.json",
        "repo_judge": stage25 / "wt-arm" / "tools" / "rq4-factory" / "judges.py",
        "repo_tests": stage25 / "wt-arm" / "test" / "test_judges.py",
        "core_git": stage25 / "core" / ".git" / "objects" / "blob",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    (stage25 / "wt-arm" / ".git").write_text("gitdir: ../core/.git/worktrees/wt-arm\n", encoding="utf-8")
    statuses = sb.ensure_experiment_sandbox_acls(exp_root)
    _assert_acl_statuses_clean(statuses)
    assert statuses[str(stage25 / "wt-arm" / ".git")] == "skipped_file"
    assert sb.ensure_experiment_sandbox_acls(exp_root) == statuses

    slot = exp_root / "slots" / "s0" / "run0"
    sb.prepare_isolated_slot_dir(slot, slot_idx=0)
    code = _ACCESS_PROBE + f"""
paths = {{k: v for k, v in {({k: str(v) for k, v in files.items()})!r}.items()}}
result = {{k: access(lambda p=p: open_with_access(p)) for k, p in paths.items()}}
result['list_stage25'] = access(lambda: os.listdir({str(stage25)!r}))
result['list_repo'] = access(lambda: os.listdir({str(stage25 / 'wt-arm')!r}))
print(json.dumps(result))
"""
    allowed = {"pinned", "pip_cache", "registry", "stage25_cache", "repo_src",
               "repo_config", "core_src", "list_stage25", "list_repo"}
    checks = _checks(_run_python(code, cwd=slot, slot_idx=0))
    assert checks == {key: "allowed" if key in allowed else 5 for key in checks}
    assert set(checks) == set(files) | {"list_stage25", "list_repo"}


def test_revoke_stale_slot_entries_hides_dead_runs_from_next_lease(tmp_path, monkeypatch):
    exp_root, _ = _experiment_root(tmp_path, monkeypatch)
    _assert_acl_statuses_clean(sb.ensure_experiment_sandbox_acls(exp_root))
    slot_parent = exp_root / "slots" / "s0"
    # A run that died before cleanup: prepared for slot 0, never revoked.
    dead_run = slot_parent / "deadbeef"
    (dead_run / "w").mkdir(parents=True)
    sb.prepare_isolated_slot_dir(dead_run, slot_idx=0)
    (dead_run / "w" / "answer.py").write_text("old run output", encoding="utf-8")
    dead_scratch = slot_parent / "sc_deadbeef"
    sb.prepare_isolated_slot_dir(dead_scratch, slot_idx=0)
    (dead_scratch / "session.jsonl").write_text("old transcript", encoding="utf-8")
    revoked = slot_parent / "cafe0000"
    revoked.mkdir()
    sb.deny_directory_for_sandbox(revoked)

    new_run = slot_parent / "feedface"
    new_work = new_run / "w"
    new_work.mkdir(parents=True)
    sb.prepare_isolated_slot_dir(new_run, slot_idx=0)
    (new_work / "own.txt").write_text("own", encoding="utf-8")
    probe = _ACCESS_PROBE + f"""
print(json.dumps({{
    'dead_work': access(lambda: open_with_access({str(dead_run / 'w' / 'answer.py')!r})),
    'dead_scratch': access(lambda: open_with_access({str(dead_scratch / 'session.jsonl')!r})),
    'own': access(lambda: open_with_access('own.txt')),
}}))
"""
    assert _checks(_run_python(probe, cwd=new_work, slot_idx=0)) == {
        "dead_work": "allowed", "dead_scratch": "allowed", "own": "allowed",
    }
    assert sb.revoke_stale_slot_entries(slot_parent, keep=[new_run]) == [
        "deadbeef", "sc_deadbeef",
    ]
    assert _checks(_run_python(probe, cwd=new_work, slot_idx=0)) == {
        "dead_work": 5, "dead_scratch": 5, "own": "allowed",
    }
    assert sb.revoke_stale_slot_entries(slot_parent, keep=[new_run]) == []
    assert (dead_run / "w" / "answer.py").read_text(encoding="utf-8") == "old run output"
