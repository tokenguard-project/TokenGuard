# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building backend.exe from run_backend.py."""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

_block_cipher = None

# Root of the backend directory
_basedir = Path(SPECPATH).resolve()

_existing_hiddenimports = [
    # uvicorn workers / loop implementations
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.workers",
    # sqlalchemy dialects
    "sqlalchemy.dialects.sqlite",
    "sqlalchemy.dialects.sqlite.pysqlite",
    # alembic
    "alembic",
    "alembic.config",
    "alembic.runtime.migration",
    "alembic.script",
    "alembic.autogenerate",
    # watchdog
    "watchdog",
    "watchdog.observers",
    "watchdog.observers.polling",
    "watchdog.events",
    # pydantic / pydantic_settings
    "pydantic_settings",
    # fastapi extras
    "fastapi",
    "starlette",
]

_runtime_dlls = []
_conda_dll_dirs = (
    Path(sys.prefix) / "Library" / "bin",
    Path(sys.base_prefix) / "Library" / "bin",
)
for _dll_name in (
    "libexpat.dll",
    "libmpdec-4.dll",
    "liblzma.dll",
    "LIBBZ2.dll",
    "ffi.dll",
    "sqlite3.dll",
    "yaml.dll",
):
    for _conda_dll_dir in _conda_dll_dirs:
        _dll_path = _conda_dll_dir / _dll_name
        if _dll_path.is_file():
            _runtime_dlls.append((str(_dll_path), "."))
            break

_a = Analysis(
    [str(_basedir / "run_backend.py")],
    pathex=[str(_basedir), str(_basedir.parent.parent), str(_basedir.parent.parent.parent)],
    binaries=_runtime_dlls,
    datas=[
        (str(_basedir / "alembic.ini"), "."),
        (str(_basedir / "migrations"), "migrations"),
    ],
    hiddenimports=[
        *_existing_hiddenimports,
        "src.engine.platform.api.redundancy",
        *collect_submodules("src.engine.detection.redundancy"),
        *collect_submodules("src.engine.modeling.graph"),
        *collect_submodules("src.harness.profile"),
        *collect_submodules("src.harness.injection"),
        *collect_submodules("src.harness.hooks"),
        *collect_submodules("src.harness.skills.deploy_l1_l5"),
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "unittest",
        "test",
        "pytest",
        "setuptools",
        "pkg_resources",
        "pip",
        "numpy",
        "matplotlib",
        "scipy",
        "pandas",
        "PIL",
        "cv2",
        "tensorflow",
        "torch",
        "sklearn",
    ],
    noarchive=False,
    optimize=0,
)

_pyz = PYZ(
    _a.pure,
    _a.zipped_data,
    cipher=_block_cipher,
)

_exe = EXE(
    _pyz,
    _a.scripts,
    [],
    exclude_binaries=True,
    name="backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

_coll = COLLECT(
    _exe,
    _a.binaries,
    _a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="backend",
)
