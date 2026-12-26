"""Per-run Python for the agent.

The governance bridge runs from its own interpreter (``RQ4_PYTHON_BIN``). The
agent's ``python``/``pip`` must not be that interpreter: whatever one run
installs into it would be there for every later run. Each run instead gets a
fresh venv under its private scratch, built with ``--system-site-packages`` on
a read-only base interpreter (see ops-1222\\r4\\build_agent_python.py). pip in
that venv installs into the venv only; the venv is deleted after the run.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_AGENT_PYTHON_BASE = Path(r"E:\rq4-experiments\tools\agent-python\base")

# Console-script launchers of the base's packages, re-pointed at the run's
# venv interpreter, so `pytest` after `pip install -r ...` sees both layers.
_LAUNCHERS = r"""
import importlib.metadata as md, sys, sysconfig
from pip._vendor.distlib.scripts import ScriptMaker
scripts = sysconfig.get_path("scripts")
maker = ScriptMaker(None, scripts)
maker.executable = sys.executable
maker.variants = {""}
maker.clobber = False
made = 0
for dist in md.distributions(path=[sys.argv[1]]):
    for ep in dist.entry_points:
        if ep.group in ("console_scripts", "gui_scripts"):
            made += len(maker.make(f"{ep.name} = {ep.value}", {"gui": ep.group == "gui_scripts"}))
print(made)
"""


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_USER", "PIP_TARGET", "PIP_PREFIX"):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def prepare_run_python(base: Path, dest: Path) -> dict[str, object]:
    """Create the run's venv at ``dest`` on ``base``; return what the launcher needs."""
    base, dest = Path(base), Path(dest)
    base_python = base / "python.exe"
    if not base_python.is_file():
        raise FileNotFoundError(f"agent_python_base_missing: {base_python}")
    if dest.exists():
        raise FileExistsError(f"agent_python_dest_exists: {dest}")
    env = _clean_env()
    subprocess.run(
        [str(base_python), "-I", "-m", "venv", "--system-site-packages", "--without-pip", str(dest)],
        check=True, env=env, capture_output=True, text=True,
    )
    scripts = dest / "Scripts"
    venv_python = scripts / "python.exe"
    made = subprocess.run(
        [str(venv_python), "-I", "-c", _LAUNCHERS, str(base / "Lib" / "site-packages")],
        check=True, env=env, capture_output=True, text=True,
    ).stdout.strip()
    if not (scripts / "pip.exe").is_file():
        raise RuntimeError(f"agent_python_pip_launcher_missing: {scripts}")
    return {
        "base": str(base),
        "venv": str(dest),
        "python": str(venv_python),
        # The venv's Scripts first; the base's Scripts after it only for
        # tools shipped as plain executables (ruff.exe) rather than launchers.
        "path_dirs": [str(scripts), str(base / "Scripts")],
        "launchers": int(made or 0),
    }
