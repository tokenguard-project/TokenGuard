"""Round-four runner prep: two task roots, run-private task assets, no-judge tasks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "tools" / "rq4-runner"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


orch = _load("rq4_live_orchestrator", RUNNER / "live_orchestrator.py")
dsh = _load("stage25_dev_dsh", RUNNER / "stage25_dev_dsh.py")


def _task(root: Path, task_id: str) -> Path:
    w0 = root / task_id / "W0"
    (w0 / "workspace").mkdir(parents=True)
    (w0 / "w0_manifest.json").write_text(json.dumps({"task_id": task_id}), encoding="utf-8")
    return w0


# -- task roots ---------------------------------------------------------------


def test_resolve_task_across_dev_and_formal_roots(tmp_path: Path) -> None:
    dev = _task(tmp_path / "tasks", "T0001_alpha")
    formal = _task(tmp_path / "tasks_eval", "T0006_wave")
    assert dsh.task_w0_dir(tmp_path, "T0001_alpha") == dev
    assert dsh.task_w0_dir(tmp_path, "T0006_wave") == formal
    for token in ("1", "T0001", "t1", "T0001_alpha"):
        assert dsh.resolve_task_id(tmp_path, token) == "T0001_alpha"
    assert dsh.resolve_task_id(tmp_path, "6") == "T0006_wave"
    for bad in ("7", "T0007_nope", "x1", ""):
        with pytest.raises(ValueError):
            dsh.resolve_task_id(tmp_path, bad)


def test_resolve_task_refuses_ambiguous_and_skips_packages_without_w0(tmp_path: Path) -> None:
    _task(tmp_path / "tasks", "T0002_a")
    _task(tmp_path / "tasks_eval", "T0002_a")
    with pytest.raises(ValueError, match="ambiguous"):
        dsh.task_w0_dir(tmp_path, "T0002_a")
    _task(tmp_path / "tasks_eval", "T0003_b")
    _task(tmp_path / "tasks_eval", "T0003_c")
    with pytest.raises(ValueError, match="ambiguous"):
        dsh.resolve_task_id(tmp_path, "3")
    (tmp_path / "tasks_eval" / "T0004_nopkg").mkdir()
    with pytest.raises(ValueError, match="missing"):
        dsh.resolve_task_id(tmp_path, "4")


def test_plan_executor_reads_w0_from_formal_root(tmp_path: Path) -> None:
    entry = dsh.plan_v3_dsh_dev("V0-V3", task="17")[0]
    formal_w0 = _task(tmp_path / "tasks_eval", entry.task_id)
    seen = {}
    dsh.execute_v3_plan(
        entry, exp_root=tmp_path, runner=lambda **kw: seen.update(kw),
        policy_builder=lambda *a, **k: None,
    )
    assert seen["w0_dir"] == formal_w0
    assert seen["timeout_s"] is None


# -- in-run judge only where the dev judge applies ------------------------------


def test_in_run_judge_only_for_dev_content_judge_specs() -> None:
    assert orch._has_in_run_content_judge(
        {"content_judge_entrypoint": "tools/rq4-factory/content_judges.py:evaluate_task_artifact"}
    )
    assert not orch._has_in_run_content_judge(None)
    assert not orch._has_in_run_content_judge({"judge_entry": None, "milestones": []})


# -- run-private task assets ----------------------------------------------------


def _assets(tmp_path: Path) -> tuple[Path, Path, dict[str, bytes]]:
    assets = tmp_path / "caches" / "task_assets"
    files = {"corpus.jsonl": b'{"a": 1}\n', "sub/notes.md": "笔记\n".encode("utf-8")}
    for rel, data in files.items():
        (assets / "T9999" / rel).parent.mkdir(parents=True, exist_ok=True)
        (assets / "T9999" / rel).write_bytes(data)
    (assets / "T9999" / "left_by_old_run.tmp.json").write_text("stale", encoding="utf-8")
    manifest = assets.parent / "task_assets_manifest.json"
    manifest.write_text(json.dumps({"assets": {"T9999": {"files": {
        rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()
    }}}}), encoding="utf-8")
    return assets, manifest, files


def _workspace(tmp_path: Path, assets: Path) -> tuple[Path, dict[str, bytes]]:
    ws = tmp_path / "work"
    (ws / ".git").mkdir(parents=True)
    win = str(assets / "T9999")
    wsl = "/mnt/" + win[0].lower() + win[2:].replace("\\", "/")
    originals = {
        "INDEX.json": json.dumps({"root": win, "file": win + "\\corpus.jsonl", "wsl": wsl}).encode(),
        "MIRROR.txt": f"Windows: {win}\nLinux/WSL: {wsl}/sub\n".encode(),
        "plain.py": b"print('no asset here')\n",
        ".git/config": win.encode(),
    }
    for rel, data in originals.items():
        (ws / rel).write_bytes(data)
    return ws, originals


def test_privatize_copies_only_manifest_files_and_restores_exact_bytes(tmp_path: Path) -> None:
    assets, manifest, files = _assets(tmp_path)
    ws, originals = _workspace(tmp_path, assets)
    shared_before = {p: p.read_bytes() for p in assets.rglob("*") if p.is_file()}
    private = tmp_path / "scratch" / "task_assets"

    rewritten = orch._privatize_task_assets(ws, private, assets_root=assets, manifest_path=manifest)

    assert sorted(p.name for p, _o, _n in rewritten) == ["INDEX.json", "MIRROR.txt"]
    for rel, data in files.items():
        assert (private / "T9999" / rel).read_bytes() == data
    assert not (private / "T9999" / "left_by_old_run.tmp.json").exists()
    index = json.loads((ws / "INDEX.json").read_text(encoding="utf-8"))
    assert Path(index["root"]) == private / "T9999"
    assert Path(index["file"]).read_bytes() == files["corpus.jsonl"]
    assert index["wsl"].endswith("/scratch/task_assets/T9999")
    mirror = (ws / "MIRROR.txt").read_text(encoding="utf-8")
    assert str(assets) not in mirror and str(private / "T9999") in mirror
    assert (ws / "plain.py").read_bytes() == originals["plain.py"]
    assert (ws / ".git" / "config").read_bytes() == originals[".git/config"]
    assert {p: p.read_bytes() for p in assets.rglob("*") if p.is_file()} == shared_before

    # The agent edited MIRROR.txt; INDEX.json is untouched.
    (ws / "MIRROR.txt").write_bytes((mirror + "agent line\n").encode("utf-8"))
    orch._restore_task_asset_refs(rewritten, assets_root=assets, private_root=private)
    assert (ws / "INDEX.json").read_bytes() == originals["INDEX.json"]
    assert (ws / "MIRROR.txt").read_bytes() == originals["MIRROR.txt"] + b"agent line\n"


def test_privatize_is_a_no_op_without_asset_references(tmp_path: Path) -> None:
    ws = tmp_path / "work"
    ws.mkdir()
    (ws / "a.txt").write_text("nothing", encoding="utf-8")
    assert orch._privatize_task_assets(
        ws, tmp_path / "p", assets_root=tmp_path / "caches" / "task_assets",
        manifest_path=tmp_path / "missing.json",
    ) == []
    assert not (tmp_path / "p").exists()


def test_privatize_refuses_changed_or_unlisted_assets(tmp_path: Path) -> None:
    assets, manifest, _files = _assets(tmp_path)
    ws, _ = _workspace(tmp_path, assets)
    (assets / "T9999" / "corpus.jsonl").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed_since_manifest"):
        orch._privatize_task_assets(ws, tmp_path / "p1", assets_root=assets, manifest_path=manifest)
    (ws / "other.txt").write_text(str(assets / "T0000"), encoding="utf-8")
    manifest.write_text(json.dumps({"assets": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not_in_manifest"):
        orch._privatize_task_assets(ws, tmp_path / "p2", assets_root=assets, manifest_path=manifest)


def test_real_task_asset_manifest_covers_every_workspace_reference() -> None:
    exp = Path(r"E:\rq4-experiments")
    manifest = exp / "caches" / "task_assets_manifest.json"
    if not manifest.is_file():
        pytest.skip("experiment tree not present")
    listed = json.loads(manifest.read_text(encoding="utf-8"))["assets"]
    for name, entry in listed.items():
        # Temp files that earlier runs wrote into the shared folder are not originals.
        assert not any(rel.endswith(".tmp.json") for rel in entry["files"]), name
        for rel, digest in entry["files"].items():
            path = exp / "caches" / "task_assets" / name / rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


# -- the ungoverned preset ----------------------------------------------------


def test_v0_v3_has_no_levers_and_only_observes() -> None:
    from src.engine.detection.redundancy.online_runtime import build_stage25_policy

    v0 = build_stage25_policy("V0-V3", enable_f6_online_llm=False)
    assert v0.detect_only is True
    assert v0.staged_levers == ""
    assert not getattr(v0, "staged_v22_mode", False)
    assert v0.max_intent_llm_calls_per_run == 0
    v25 = build_stage25_policy("W1-MATURE-V25", enable_f6_online_llm=False)
    assert v25.detect_only is False and "request_kind" in v25.staged_levers
