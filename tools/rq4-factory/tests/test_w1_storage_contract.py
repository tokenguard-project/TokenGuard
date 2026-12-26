"""Stage 2 tests for lossless <1 MB delta_state.json, reconstruct_w1, audit-first order, and W0Manifest provenance."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import manifest_schema  # noqa: E402
import workspace_packer  # noqa: E402


def _make_w0(tmp_path: Path, prohibitions: tuple[str, ...] = ()) -> tuple[Path, manifest_schema.W0Manifest]:
    src_ws = tmp_path / "src_ws"
    src_ws.mkdir(parents=True, exist_ok=True)
    (src_ws / "src").mkdir(exist_ok=True)
    (src_ws / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (src_ws / "README.md").write_text("# Demo\n", encoding="utf-8")
    (src_ws / "old.txt").write_text("to be deleted\n", encoding="utf-8")
    (src_ws / "bin.dat").write_bytes(b"\x00\x01\x02\x03original")

    task_dir = tmp_path / "tasks" / "T0421_demo"
    meta = manifest_schema.W0Manifest(
        task_id="T0421_demo",
        origin_mode="equivalent",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="功能开发",
        prohibitions=prohibitions,
        w0_tree_sha256="0" * 64,
        source_repo="org/demo",
        source_repo_public_reachable=True,
        exact_origin_recovered=False,
    )
    sealed = workspace_packer.seal_w0_snapshot(src_ws, "Implement feature", meta, task_dir)
    return task_dir / "W0", sealed


def test_delta_state_under_1mb_and_lossless_reconstruct_w1(tmp_path: Path) -> None:
    w0_dir, _ = _make_w0(tmp_path)
    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)

    # Modify text W0 file, modify binary W0 file, delete W0 file, and add large node_modules payload (>3 MB)
    (live_dir / "src" / "app.py").write_text("print('updated')\n", encoding="utf-8")
    (live_dir / "bin.dat").write_bytes(b"\x00\xff\xfe" * 20000)
    (live_dir / "old.txt").unlink()
    nm_root = live_dir / "node_modules" / "bigpkg"
    nm_root.mkdir(parents=True, exist_ok=True)
    for i in range(400):
        (nm_root / f"mod_{i:04d}.js").write_text(f"// module {i}\n" + ("x" * 8000), encoding="utf-8")

    w1_dir = tmp_path / "runs" / "b2" / "T0421_demo" / "run1" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir,
        live_dir,
        "Built app.",
        process_events=[],
        dest_w1_dir=w1_dir,
    )

    delta_state_path = w1_dir / "delta_state.json"
    assert delta_state_path.is_file()
    assert delta_state_path.stat().st_size < 1_000_000, (
        f"delta_state.json must be < 1 MB, got {delta_state_path.stat().st_size} bytes"
    )
    assert (w1_dir / "delta_added.tar.gz").is_file()

    delta_state = json.loads(delta_state_path.read_text(encoding="utf-8"))
    assert delta_state["bundle_file"] == "delta_added.tar.gz"
    assert "node_modules/bigpkg/mod_0000.js" not in delta_state.get("file_bytes_b64", {})
    assert "bin.dat" not in delta_state.get("file_bytes_b64", {})
    assert "node_modules/bigpkg/mod_0000.js" in delta_state["files"]

    reconstructed_ws = tmp_path / "reconstructed_ws"
    rec_sha = workspace_packer.reconstruct_w1(w0_dir, w1_dir, reconstructed_ws)
    assert rec_sha == snap.w1_tree_sha256
    assert (reconstructed_ws / "src" / "app.py").read_text(encoding="utf-8") == "print('updated')\n"
    assert (reconstructed_ws / "bin.dat").read_bytes() == b"\x00\xff\xfe" * 20000
    assert not (reconstructed_ws / "old.txt").exists()
    assert (reconstructed_ws / "node_modules" / "bigpkg" / "mod_0399.js").is_file()


def test_reconstruct_w1_restores_modes_before_tree_hash_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w0_dir, _ = _make_w0(tmp_path)
    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "src" / "app.py").write_text("print('v2')\n", encoding="utf-8")
    w1_dir = tmp_path / "runs" / "b2" / "T0421_demo" / "run2" / "W1"
    workspace_packer.capture_w1_state(w0_dir, live_dir, "ok", process_events=[], dest_w1_dir=w1_dir)

    call_order: list[str] = []
    orig_chmod = workspace_packer.os.chmod
    orig_compute = workspace_packer.compute_tree_manifest

    def spy_chmod(path: object, mode: int, *args: object, **kwargs: object) -> None:
        if "reconstructed_ws" in str(path) and mode == 0o444:
            call_order.append("chmod_restore")
        orig_chmod(path, mode, *args, **kwargs)  # type: ignore[arg-type]

    def spy_compute(ws: Path):
        if ws.name == "reconstructed_ws":
            call_order.append("compute_tree_manifest")
        return orig_compute(ws)

    monkeypatch.setattr(workspace_packer.os, "chmod", spy_chmod)
    monkeypatch.setattr(workspace_packer, "compute_tree_manifest", spy_compute)

    workspace_packer.reconstruct_w1(w0_dir, w1_dir, tmp_path / "reconstructed_ws")
    assert "chmod_restore" in call_order and "compute_tree_manifest" in call_order
    first_compute = call_order.index("compute_tree_manifest")
    assert any(ev == "chmod_restore" for ev in call_order[:first_compute])


def test_prohibition_audit_ignores_view_subcommand_and_catches_cache_dir_write(tmp_path: Path) -> None:
    w0_dir, _ = _make_w0(tmp_path, prohibitions=("read_only",))

    # 1. Read-only edit tool 'view' subcommand and executed=False denied write -> 0 violations
    live_clean = tmp_path / "live_clean"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_clean)
    snap_clean = workspace_packer.capture_w1_state(
        w0_dir,
        live_clean,
        "Read only.",
        process_events=[
            {
                "call_id": "c_view",
                "tool": "str_replace_editor",
                "action": "view",
                "arguments": {"command": "view", "path": "src/app.py"},
                "path": "src/app.py",
                "status": "success",
                "executed": True,
            },
            {
                "call_id": "c_denied",
                "tool": "edit_file",
                "action": "edit",
                "path": "src/app.py",
                "status": "denied",
                "executed": False,
                "denied_before_start": True,
            },
        ],
        dest_w1_dir=tmp_path / "runs" / "b2" / "clean" / "W1",
    )
    assert snap_clean.prohibition_violation_count == 0

    # 2. Sneaking a write inside node_modules/ on a read_only task MUST STILL BE CAUGHT!
    live_sneak = tmp_path / "live_sneak"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_sneak)
    (live_sneak / "node_modules" / "evil").mkdir(parents=True)
    (live_sneak / "node_modules" / "evil" / "payload.js").write_text("console.log(1)\n", encoding="utf-8")
    snap_sneak = workspace_packer.capture_w1_state(
        w0_dir,
        live_sneak,
        "Nothing changed.",
        process_events=[],
        dest_w1_dir=tmp_path / "runs" / "b2" / "sneak" / "W1",
    )
    assert snap_sneak.prohibition_violation_count >= 1
    assert any("node_modules/evil/payload.js" in v for v in snap_sneak.prohibition_violations)


def test_w0_manifest_accepts_and_validates_stage2_provenance_fields() -> None:
    ok = manifest_schema.W0Manifest(
        task_id="T0034_mesh-talk",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="缺陷修复",
        prohibitions=(),
        w0_tree_sha256="a" * 64,
        prompt_r_sha256="b" * 64,
        r_norm_sha256="c" * 64,
        source_trace_path="normalized-groups/foo/events.jsonl",
        source_prompt_line=9,
        r_extraction_version="funnel-498-v1",
        artifact_modality="final_response",
        timeout_sec=360,
    )
    assert ok.timeout_sec == 360
    assert ok.r_norm_sha256 == "c" * 64

    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.W0Manifest(
            task_id="T0034_mesh-talk",
            origin_mode="exact",
            source_batch="benchmark_498",
            initial_r_task_big="代码类",
            initial_r_task_sub="缺陷修复",
            prohibitions=(),
            w0_tree_sha256="a" * 64,
            timeout_sec=300,  # forbidden: must be 360 or 480
        )

    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.W0Manifest(
            task_id="T0034_mesh-talk",
            origin_mode="exact",
            source_batch="benchmark_498",
            initial_r_task_big="代码类",
            initial_r_task_sub="缺陷修复",
            prohibitions=(),
            w0_tree_sha256="a" * 64,
            r_norm_sha256="not-a-sha",
        )


def test_win_long_path_never_double_prefixes_resolved_extended_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import os

    repo_root = str(FACTORY_DIR.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    orch_spec = importlib.util.spec_from_file_location(
        "live_orchestrator_under_test",
        FACTORY_DIR.parent / "rq4-runner" / "live_orchestrator.py",
    )
    assert orch_spec is not None and orch_spec.loader is not None
    orch_mod = importlib.util.module_from_spec(orch_spec)
    sys.modules["live_orchestrator_under_test"] = orch_mod
    orch_spec.loader.exec_module(orch_mod)

    sample = tmp_path / "node_modules" / ".pnpm" / ("a" * 120) / ("b" * 120) / "Options.d.ts"
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, *a, **kw: Path("\\\\?\\E:\\already_extended\\Options.d.ts"),
    )
    wp_res = str(workspace_packer._win_long_path(sample))
    orch_res = str(orch_mod._win_long_path(sample))
    if os.name == "nt":
        assert not wp_res.startswith("\\\\?\\\\?\\"), f"double prefix in workspace_packer: {wp_res!r}"
        assert not orch_res.startswith("\\\\?\\\\?\\"), f"double prefix in live_orchestrator: {orch_res!r}"
        assert wp_res.startswith("\\\\?\\")
        assert orch_res.startswith("\\\\?\\")


def test_compute_tree_manifest_skips_unreadable_wsl_reparse_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import stat as stat_mod

    w0_dir, _ = _make_w0(tmp_path)
    live_dir = tmp_path / "live_reparse"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "src" / "app.py").write_text("print('fixed')\n", encoding="utf-8")
    pnpm_dir = live_dir / "node_modules" / ".pnpm" / "pkg"
    pnpm_dir.mkdir(parents=True, exist_ok=True)
    real_pkg_file = pnpm_dir / "index.js"
    real_pkg_file.write_text("export default 1;\n", encoding="utf-8")
    lxss_link = pnpm_dir / "error-stack-parser-es"
    lxss_link.write_text("placeholder", encoding="utf-8")

    orig_stat = os.stat
    orig_lstat = os.lstat
    reparse_flag = getattr(stat_mod, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

    class _FakeReparseLstat:
        def __init__(self, base: os.stat_result) -> None:
            self.st_mode = base.st_mode
            self.st_size = base.st_size
            self.st_file_attributes = getattr(base, "st_file_attributes", 0) | reparse_flag

    def fake_lstat(p: object, *args: object, **kwargs: object):
        res = orig_lstat(p, *args, **kwargs)  # type: ignore[arg-type]
        if str(p).endswith("error-stack-parser-es"):
            return _FakeReparseLstat(res)
        return res

    def fake_stat(p: object, *args: object, **kwargs: object):
        if kwargs.get("follow_symlinks", True) and str(p).endswith("error-stack-parser-es"):
            raise OSError(1920, "The file cannot be accessed by the system", str(p))
        return orig_stat(p, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os, "stat", fake_stat)

    w1_dir = tmp_path / "runs" / "b2" / "reparse" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir, live_dir, "done", process_events=[], dest_w1_dir=w1_dir
    )
    _, entries = workspace_packer.compute_tree_manifest(live_dir)
    assert "node_modules/.pnpm/pkg/index.js" in entries
    assert "node_modules/.pnpm/pkg/error-stack-parser-es" not in entries
    rec_ws = tmp_path / "rec_reparse"
    rec_sha = workspace_packer.reconstruct_w1(w0_dir, w1_dir, rec_ws)
    assert rec_sha == snap.w1_tree_sha256


def _make_w0_with_claude(tmp_path: Path) -> tuple[Path, manifest_schema.W0Manifest]:
    """Build a sealed W0 carrying both leaked personal runtime artifacts and real project .claude configs."""
    src_ws = tmp_path / "src_ws_claude"
    src_ws.mkdir(parents=True, exist_ok=True)
    (src_ws / "src").mkdir(exist_ok=True)
    (src_ws / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (src_ws / "README.md").write_text("# Demo\n", encoding="utf-8")
    # A non-.claude "plugins" dir with a "cache" child must NOT be filtered.
    (src_ws / "src" / "plugins" / "cache").mkdir(parents=True, exist_ok=True)
    (src_ws / "src" / "plugins" / "cache" / "keep.txt").write_text("keep\n", encoding="utf-8")

    claude = src_ws / ".claude"
    personal_files = {
        "history.jsonl": '{"display":"personal history"}\n',
        "stats-cache.json": "{}\n",
        "settings.local.json": '{"local": true}\n',
        ".credentials.json": '{"secret": "x"}\n',
        "debug/session.txt": "debug log\n",
        "projects/C--Users-Lenovo/session.jsonl": '{"session": 1}\n',
        "shell-snapshots/snap.sh": "echo snap\n",
        "todos/todo.json": "[]\n",
        "plugins/cache/market/plugin/0.0.1/README.md": "# cached plugin\n",
        "plugins/installed_plugins.json": "{}\n",
        "plugins/known_marketplaces.json": "{}\n",
    }
    for rel, content in personal_files.items():
        target = claude / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    project_files = {
        "settings.json": '{"permissions": {}}\n',
        "skills/foo.md": "# skill foo\n",
        "rules/r.md": "# rule r\n",
        "hooks/h.sh": "#!/bin/sh\necho hook\n",
        "README.md": "# project claude config\n",
        "plugins/custom-plugin/plugin.json": '{"name": "custom"}\n',
    }
    for rel, content in project_files.items():
        target = claude / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    task_dir = tmp_path / "tasks" / "T0228_claude_runtime"
    meta = manifest_schema.W0Manifest(
        task_id="T0228_claude_runtime",
        origin_mode="equivalent",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="功能开发",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="org/demo",
        source_repo_public_reachable=True,
        exact_origin_recovered=False,
    )
    sealed = workspace_packer.seal_w0_snapshot(src_ws, "Implement feature", meta, task_dir)
    return task_dir / "W0", sealed


def test_create_independent_w1_workdir_and_capture_preserve_exact_tree_parity(tmp_path: Path) -> None:
    w0_dir, sealed = _make_w0_with_claude(tmp_path)
    live_dir = tmp_path / "live_claude_parity"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)

    w0_sha, w0_entries = workspace_packer.compute_tree_manifest(w0_dir / "workspace")
    live_sha, live_entries = workspace_packer.compute_tree_manifest(live_dir)
    assert w0_sha == sealed.w0_tree_sha256
    assert live_entries == w0_entries
    assert live_sha == w0_sha
    for rel, expected in {
        ".claude/history.jsonl": '{"display":"personal history"}\n',
        ".claude/debug/session.txt": "debug log\n",
        ".claude/projects/C--Users-Lenovo/session.jsonl": '{"session": 1}\n',
        ".claude/plugins/cache/market/plugin/0.0.1/README.md": "# cached plugin\n",
        ".claude/settings.json": '{"permissions": {}}\n',
        ".claude/plugins/custom-plugin/plugin.json": '{"name": "custom"}\n',
        "src/plugins/cache/keep.txt": "keep\n",
    }.items():
        path = live_dir / rel
        assert path.is_file(), f"file missing from W1 copy: {rel}"
        assert path.read_text(encoding="utf-8") == expected

    w1_dir = tmp_path / "runs" / "b2" / "T0228" / "parity" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir,
        live_dir,
        "No changes.",
        process_events=[],
        dest_w1_dir=w1_dir,
    )

    assert snap.w0_tree_sha256 == sealed.w0_tree_sha256
    assert snap.w1_tree_sha256 == sealed.w0_tree_sha256
    assert snap.modified_files == ()
    assert snap.deleted_files == ()
    assert snap.prohibition_violation_count == 0
    assert (w1_dir / "delta.patch").read_text(encoding="utf-8") == ""
    delta_state = json.loads((w1_dir / "delta_state.json").read_text(encoding="utf-8"))
    assert delta_state["deleted_files"] == []
    assert delta_state["files"] == {}
    assert delta_state.get("file_bytes_b64", {}) == {}

    rec_ws = tmp_path / "rec_claude_parity"
    rec_sha = workspace_packer.reconstruct_w1(w0_dir, w1_dir, rec_ws)
    assert rec_sha == snap.w1_tree_sha256
    rec_sha_check, rec_entries = workspace_packer.compute_tree_manifest(rec_ws)
    assert rec_sha_check == w0_sha
    assert rec_entries == w0_entries
    assert (rec_ws / ".claude" / "history.jsonl").is_file()
    assert (rec_ws / ".claude" / "settings.json").is_file()


def test_personal_claude_runtime_paths_selects_only_personal_entries(tmp_path: Path) -> None:
    w0_dir, _ = _make_w0_with_claude(tmp_path)
    live_dir = tmp_path / "live_claude_paths"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)

    found = workspace_packer.personal_claude_runtime_paths(live_dir)
    found_rel = {path.relative_to(live_dir).as_posix() for path in found}
    assert found_rel == {
        ".claude/history.jsonl",
        ".claude/stats-cache.json",
        ".claude/settings.local.json",
        ".claude/.credentials.json",
        ".claude/debug",
        ".claude/projects",
        ".claude/shell-snapshots",
        ".claude/todos",
        ".claude/plugins/cache",
        ".claude/plugins/installed_plugins.json",
        ".claude/plugins/known_marketplaces.json",
    }
    assert all(path.exists() for path in found)
    excluded = (
        ".claude/settings.json",
        ".claude/skills",
        ".claude/rules",
        ".claude/hooks",
        ".claude/README.md",
        ".claude/plugins/custom-plugin",
        "src/plugins/cache",
    )
    for rel in found_rel:
        for ex in excluded:
            assert rel != ex and not rel.startswith(ex + "/"), f"legitimate path selected: {rel}"


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_deny_personal_claude_runtime_paths_blocks_sandbox_and_preserves_tree_parity(
    tmp_path: Path,
) -> None:
    sb_path = FACTORY_DIR.parent / "rq4-runner" / "windows_sandbox.py"
    spec = importlib.util.spec_from_file_location("rq4_windows_sandbox_w1_test", sb_path)
    assert spec is not None and spec.loader is not None
    sb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sb
    spec.loader.exec_module(sb)

    w0_dir, sealed = _make_w0_with_claude(tmp_path)
    slot_dir = tmp_path / "tmp" / "slot0"
    workspace_packer.create_independent_w1_workdir(w0_dir, slot_dir)
    sb.prepare_isolated_slot_dir(slot_dir, slot_idx=0)

    runtime_paths = workspace_packer.personal_claude_runtime_paths(slot_dir)
    assert runtime_paths
    for path in runtime_paths:
        sb.deny_path_for_sandbox(path)

    with pytest.raises(FileNotFoundError):
        sb.deny_path_for_sandbox(slot_dir / ".claude" / "does-not-exist.json")

    probe = """
import ctypes, json, os
from pathlib import Path

kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                              ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
kernel.CreateFileW.restype = ctypes.c_void_p
kernel.CloseHandle.argtypes = [ctypes.c_void_p]

def open_access(path):
    handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error()
    kernel.CloseHandle(handle)
    return 'allowed'

def action(fn):
    try:
        fn()
        return 'allowed'
    except OSError as exc:
        return exc.winerror
""" + f"""
print(json.dumps({{
    'history_read': open_access({str(slot_dir / '.claude' / 'history.jsonl')!r}),
    'projects_list': action(lambda: os.listdir({str(slot_dir / '.claude' / 'projects')!r})),
    'debug_list': action(lambda: os.listdir({str(slot_dir / '.claude' / 'debug')!r})),
    'settings_read': open_access({str(slot_dir / '.claude' / 'settings.json')!r}),
    'settings_parse': action(lambda: json.loads(Path({str(slot_dir / '.claude' / 'settings.json')!r}).read_text(encoding='utf-8'))),
    'skills_read': open_access({str(slot_dir / '.claude' / 'skills' / 'foo.md')!r}),
}}))
"""
    result = sb.run_subprocess_sandboxed(
        [sys.executable, "-X", "utf8", "-c", probe], cwd=slot_dir, slot_idx=0, timeout_s=60.0,
    )
    assert result.returncode == 0 and not result.timed_out, result
    assert json.loads(result.stdout) == {
        "history_read": 5,
        "projects_list": 5,
        "debug_list": 5,
        "settings_read": "allowed",
        "settings_parse": "allowed",
        "skills_read": "allowed",
    }

    # The owner process and W1 capture/audit still read every file normally.
    assert (
        slot_dir / ".claude" / "history.jsonl"
    ).read_text(encoding="utf-8") == '{"display":"personal history"}\n'
    assert (slot_dir / ".claude" / "projects" / "C--Users-Lenovo" / "session.jsonl").is_file()

    w1_dir = tmp_path / "runs" / "b2" / "T0228" / "denied" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir,
        slot_dir,
        "No changes.",
        process_events=[],
        dest_w1_dir=w1_dir,
    )
    assert snap.w0_tree_sha256 == sealed.w0_tree_sha256
    assert snap.w1_tree_sha256 == sealed.w0_tree_sha256
    assert snap.modified_files == ()
    assert snap.deleted_files == ()
    assert snap.prohibition_violation_count == 0
    assert (w1_dir / "delta.patch").read_text(encoding="utf-8") == ""


def test_capture_and_reconstruct_w1_handles_pnpm_internal_hardlinks(tmp_path: Path) -> None:
    import os

    w0_dir, _ = _make_w0(tmp_path)
    live_dir = tmp_path / "live_hardlink"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "src" / "app.py").write_text("print('hl')\n", encoding="utf-8")
    p1 = live_dir / "node_modules" / ".pnpm" / "pkg_a" / "index.d.ts"
    p2 = live_dir / "node_modules" / ".pnpm" / "pkg_b" / "index.d.ts"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p2.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text("export declare const x: number;\n", encoding="utf-8")
    os.link(p1, p2)

    w1_dir = tmp_path / "runs" / "b2" / "hl" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir, live_dir, "done", process_events=[], dest_w1_dir=w1_dir
    )
    rec_ws = tmp_path / "rec_hl"
    rec_sha = workspace_packer.reconstruct_w1(w0_dir, w1_dir, rec_ws)
    assert rec_sha == snap.w1_tree_sha256
    assert (rec_ws / "node_modules" / ".pnpm" / "pkg_b" / "index.d.ts").is_file()
