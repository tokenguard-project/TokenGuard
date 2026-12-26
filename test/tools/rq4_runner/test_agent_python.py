"""Round four: every run's agent gets its own Python; the bridge keeps its own."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "tools" / "rq4-runner"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, RUNNER / file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


launchers = _load("rq4_harness_launchers", "harness_launchers.py")
agent_python = _load("rq4_agent_python", "agent_python.py")
BASE = agent_python.DEFAULT_AGENT_PYTHON_BASE
needs_base = pytest.mark.skipif(
    os.name != "nt" or not (BASE / "python.exe").is_file(), reason="agent Python base not built"
)


def _key(path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _dsh_spec(tmp_path: Path, **kwargs):
    w1 = tmp_path / "w1"
    w1.mkdir(exist_ok=True)
    js = tmp_path / "bin.js"
    js.write_text("// stub", encoding="utf-8")
    bridge = Path(r"D:\bridge\.venv\Scripts\python.exe")
    env = {"PATH": os.pathsep.join([str(bridge.parent), r"C:\Windows\System32"])}
    spec = launchers.build_launch_spec(
        host="dsh", arm="full", prompt="p", live_w1_dir=w1,
        scratch_dir=tmp_path / "scratch", state_dir=tmp_path / "state", run_id="r",
        repo_root=ROOT, executable_path=tmp_path / "node.exe", dsh_entry_js=js,
        verify_binary=False, python_exe=bridge, base_env=env, **kwargs,
    )
    return spec, bridge


def test_agent_python_replaces_bridge_interpreter_on_path(tmp_path: Path) -> None:
    venv = tmp_path / "scratch" / "python"
    dirs = (venv / "Scripts", Path(r"E:\base\Scripts"))
    spec, bridge = _dsh_spec(tmp_path, agent_python_dirs=dirs, agent_virtual_env=venv)
    parts = [_key(p) for p in spec.env["PATH"].split(os.pathsep)]
    assert _key(dirs[0]) in parts and _key(dirs[1]) in parts
    assert parts.index(_key(dirs[0])) < parts.index(_key(dirs[1]))
    # Nothing before the run's venv that could hold a python.exe or pip.exe.
    assert all("python" not in p and ".venv" not in p for p in parts[: parts.index(_key(dirs[0]))])
    assert _key(bridge.parent) not in parts
    assert _key(launchers._DEFAULT_PYTHON_EXE.parent) not in parts
    assert spec.env["RQ4_PYTHON_BIN"] == str(bridge)  # the bridge is unchanged
    assert spec.env["VIRTUAL_ENV"] == str(venv)


def test_without_agent_python_the_launch_env_is_unchanged(tmp_path: Path) -> None:
    spec, bridge = _dsh_spec(tmp_path)
    parts = [_key(p) for p in spec.env["PATH"].split(os.pathsep)]
    assert _key(bridge.parent) in parts
    assert _key(launchers._DEFAULT_PYTHON_EXE.parent) in parts
    assert "VIRTUAL_ENV" not in spec.env or spec.env["VIRTUAL_ENV"] == os.environ.get("VIRTUAL_ENV")


def test_both_arms_get_the_same_python_env(tmp_path: Path) -> None:
    venv = tmp_path / "scratch" / "python"
    dirs = (venv / "Scripts", BASE / "Scripts")
    envs = []
    for arm in ("vanilla", "full"):
        sub = tmp_path / arm
        sub.mkdir()
        spec, _ = _dsh_spec(sub, agent_python_dirs=dirs, agent_virtual_env=venv)
        envs.append({k: spec.env.get(k) for k in ("PATH", "VIRTUAL_ENV", "RQ4_PYTHON_BIN", "PYTHONHOME")})
    assert envs[0] == envs[1]


def _probe_wheel(directory: Path) -> Path:
    files = {"rq4probe/__init__.py": b"VALUE = 7\n",
             "rq4probe-0.1.dist-info/METADATA": b"Metadata-Version: 2.1\nName: rq4probe\nVersion: 0.1\n",
             "rq4probe-0.1.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "".join(
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}\n"
        for name, data in files.items()) + "rq4probe-0.1.dist-info/RECORD,,\n"
    path = directory / "rq4probe-0.1-py3-none-any.whl"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        zf.writestr("rq4probe-0.1.dist-info/RECORD", record)
    path.write_bytes(buf.getvalue())
    return path


@needs_base
def test_sandboxed_agent_python_is_per_run_and_base_is_read_only(tmp_path: Path) -> None:
    sb = _load("rq4_windows_sandbox", "windows_sandbox.py")
    slot = tmp_path / "slot"
    sb.prepare_isolated_slot_dir(slot, slot_idx=0)
    sb.deny_tree_writes_for_sandbox(BASE)
    info = agent_python.prepare_run_python(BASE, slot / "python")
    venv = Path(info["venv"])
    wheel = _probe_wheel(slot)
    env = dict(os.environ, PATH=os.pathsep.join([*info["path_dirs"], os.environ.get("PATH", "")]),
               VIRTUAL_ENV=str(venv), TEMP=str(slot), TMP=str(slot), HOME=str(slot),
               USERPROFILE=str(slot), APPDATA=str(slot), LOCALAPPDATA=str(slot),
               PIP_CACHE_DIR=str(slot / "pipcache"), PIP_DISABLE_PIP_VERSION_CHECK="1",
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    code = r"""
import json, sys, pathlib
out = {"exe": sys.executable, "prefix": sys.prefix, "base": sys.base_prefix}
import pytest; out["pytest"] = pytest.__file__
try:
    import numpy; out["numpy"] = numpy.__file__
except ImportError:
    out["numpy"] = None
target = pathlib.Path(sys.base_prefix) / "Lib" / "site-packages" / "rq4_write_probe.txt"
try:
    target.write_text("x"); out["base_write"] = "allowed"; target.unlink()
except OSError as e:
    out["base_write"] = type(e).__name__
print(json.dumps(out))
"""
    res = sb.run_subprocess_sandboxed(["python", "-c", code], cwd=slot, env=env, slot_idx=0, timeout_s=60)
    assert res.returncode == 0, res
    out = json.loads(res.stdout)
    assert _key(out["exe"]) == _key(venv / "Scripts" / "python.exe")
    assert _key(out["prefix"]) == _key(venv) and _key(out["base"]) == _key(BASE)
    assert _key(out["pytest"]).startswith(_key(BASE))
    assert out["numpy"] is None  # what earlier runs installed into the bridge venv is not here
    assert out["base_write"] == "PermissionError"

    res = sb.run_subprocess_sandboxed(["pip", "install", "--no-index", "--no-deps", str(wheel)],
                                      cwd=slot, env=env, slot_idx=0, timeout_s=120)
    assert res.returncode == 0, res
    assert (venv / "Lib" / "site-packages" / "rq4probe" / "__init__.py").is_file()
    assert not (BASE / "Lib" / "site-packages" / "rq4probe").exists()

    # The `pytest` launcher runs the run's venv, so it sees what pip put there.
    res = sb.run_subprocess_sandboxed(
        ["pytest", "--version"], cwd=slot, env=env, slot_idx=0, timeout_s=60)
    assert res.returncode == 0 and "pytest" in (res.stdout + res.stderr), res
    res = sb.run_subprocess_sandboxed(
        ["python", "-c", "import rq4probe, sys; print(rq4probe.VALUE, sys.prefix)"],
        cwd=slot, env=env, slot_idx=0, timeout_s=60)
    assert res.returncode == 0 and res.stdout.split()[0] == "7", res


@needs_base
def test_two_runs_do_not_share_installed_packages(tmp_path: Path) -> None:
    first = agent_python.prepare_run_python(BASE, tmp_path / "a" / "python")
    (Path(first["venv"]) / "Lib" / "site-packages" / "leak_probe.py").write_text("X = 1\n")
    second = agent_python.prepare_run_python(BASE, tmp_path / "b" / "python")
    assert not (Path(second["venv"]) / "Lib" / "site-packages" / "leak_probe.py").exists()
    assert first["launchers"] == second["launchers"] > 0
    with pytest.raises(FileExistsError):
        agent_python.prepare_run_python(BASE, tmp_path / "b" / "python")
