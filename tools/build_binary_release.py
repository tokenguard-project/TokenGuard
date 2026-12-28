#!/usr/bin/env python3
"""Build and verify sourceless standalone binary releases for TokenGuard.

Produces self-contained, source-free ``.tar.gz`` and/or ``.zip`` release
archives under ``dist/`` for Windows, macOS, and Linux:

- ``bin/tokenguard`` (or ``bin/tokenguard.exe``) + ``bin/_internal/`` compiled
  via PyInstaller ``--onedir`` (no Python installation required on target
  machines, no ``.py`` source files shipped).
- ``dsh-plugin/index.mjs`` bundled & minified from ``src/harness/dsh_plugin``
  (no ``.ts`` source files shipped).
- Binary-aware ``install.sh`` and ``install.ps1`` one-command installers.
- Bilingual ``README.md`` and ``README_ZH.md``, ``RELEASE_MANIFEST.json``, and
  ``SHA256SUMS.txt``.
- Built-in ``--verify`` self-check that unpacks into an isolated temp directory
  outside the repo, verifies every SHA-256 digest, audits that zero ``.py`` /
  ``.ts`` / ``src/`` files exist, checks ``dsh-plugin/index.mjs``, and runs an
  end-to-end 3-host (Claude Code + Codex + DSH) daemon & hook test directly
  against the extracted binary with ``PYTHONPATH`` unset.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import inspect
import io
import json
import marshal
import os
import platform as py_platform
import re
import runpy
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import types
import zipfile
from pathlib import Path, PurePath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_default_version() -> str:
    try:
        with (REPO_ROOT / "pyproject.toml").open("rb") as pyproject:
            return tomllib.load(pyproject)["project"]["version"]
    except FileNotFoundError:
        return "0.3.3"


DEFAULT_VERSION = _read_default_version()
SUPPORTED_PLATFORMS: tuple[str, ...] = (
    "windows",
    "macos-arm64",
    "macos-x64",
    "linux",
)
FIXED_MTIME = 1798156800  # 2026-12-25T00:00:00Z
FIXED_ZIP_TIME = (2026, 12, 25, 0, 0, 0)

_REQUIRED_RELEASE_ASSETS: tuple[str, ...] = (
    "README.md",
    "README_ZH.md",
    "assets/wechat-group-qr.jpg",
)
_LEAK_SCAN_TEXT_REL_PATHS: tuple[str, ...] = (
    "README.md",
    "README_ZH.md",
    "RELEASE_MANIFEST.json",
    "install.sh",
    "install.ps1",
    "dsh-plugin/index.mjs",
)
_ALLOWED_PLACEHOLDER_USERS: frozenset[str] = frozenset(
    {"user", "u", "me", "dev", "alice", "bob", "gabe", "runner", "example", "test"}
)
_FORBIDDEN_HANDLE_RE = re.compile(r"(?i)" + "m" + "aoru")
_FORBIDDEN_EXP_ROOT_RE = re.compile(r"(?i)E:[\\/]+rq4-" + "experiments")
_POSIX_USERS_RE = re.compile(r"(?<![A-Za-z0-9_.:-])/Users/([A-Za-z0-9._-]+)")
_POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_.:-])/home/([A-Za-z0-9._-]+)")
_WIN_USERS_RE = re.compile(r"(?i)C:[\\/]+Users[\\/]+([A-Za-z0-9._-]+(?: Test)?)")
_SECRET_RE = re.compile(rb"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}")

FORBIDDEN_SOURCE_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".pyi", ".pyx", ".ts", ".tsx"}
)
FORBIDDEN_TOP_LEVEL_NAMES: frozenset[str] = frozenset(
    {
        "src",
        "test",
        "tests",
        "tools",
        "docs",
        ".git",
        ".github",
        "config.py",
        "pyproject.toml",
        "requirements.txt",
        "mypy.ini",
    }
)

PYINSTALLER_HIDDEN_IMPORTS: tuple[str, ...] = (
    "config",
    "ssl",
    "_ssl",
    "src.common.llm_client",
    "src.engine.agent_adapters.claude_online",
    "src.engine.agent_adapters.codex",
    "src.engine.agent_adapters.dsh",
    "src.engine.agent_adapters.native_session",
    "src.engine.agent_adapters.normalized_bridge",
    "src.engine.agent_adapters.normalized_event",
    "src.engine.balance.lightweight_loop",
    "src.engine.detection.redundancy.ineff_semantic_verifier",
    "src.engine.detection.redundancy.online_governor",
    "src.engine.detection.redundancy.online_policy",
    "src.engine.detection.redundancy.online_runtime",
    "src.engine.detection.redundancy.staged_levers",
    "src.engine.detection.redundancy.user_bans",
    "src.engine.mining.causal.analysis_provider",
    "src.engine.modeling.metrics.rq4_accounting",
    "src.harness.bridge_protocol",
    "src.harness.dsh_bridge",
    "src.harness.native_log_converter",
    "src.harness.native_log_converter_oss",
    "src.harness.native_session",
    "src.harness.receipt_store",
    "src.harness.user_plugin.cli",
    "src.harness.user_plugin.config",
    "src.harness.user_plugin.daemon",
    "src.harness.user_plugin.export",
    "src.harness.user_plugin.facts",
    "src.harness.user_plugin.hook_client",
    "src.harness.user_plugin.hook_protocol",
    "src.harness.user_plugin.host_contracts",
    "src.harness.user_plugin.host_metadata",
    "src.harness.user_plugin.host_registry",
    "src.harness.user_plugin.hosts",
    "src.harness.user_plugin.hosts.antigravity",
    "src.harness.user_plugin.hosts.claude",
    "src.harness.user_plugin.hosts.codex",
    "src.harness.user_plugin.hosts.cursor",
    "src.harness.user_plugin.hosts.dsh",
    "src.harness.user_plugin.installer",
    "src.harness.user_plugin.installer_antigravity",
    "src.harness.user_plugin.installer_cursor",
    "src.harness.user_plugin.judge_api",
    "src.harness.user_plugin.judge_contracts",
    "src.harness.user_plugin.judge_metering",
    "src.harness.user_plugin.judge_native",
    "src.harness.user_plugin.judge_process",
    "src.harness.user_plugin.judge_router",
    "src.harness.user_plugin.judge_runtime",
    "src.harness.user_plugin.judge_scheduler",
    "src.harness.user_plugin.observation",
    "src.harness.user_plugin.policy",
    "src.harness.user_plugin.receipts",
    "src.harness.user_plugin.savings",
    "src.harness.user_plugin.sessions",
    "src.harness.user_plugin.telemetry",
    "src.harness.user_plugin.usage",
    "src.harness.user_plugin.usage_antigravity",
    "src.harness.user_plugin.usage_cursor",
    "src.harness.user_plugin.win_compat",
    "pydantic",
    "pydantic_core",
    "pydantic_settings",
    "httpx",
    "httpcore",
    "anyio",
    "h11",
    "certifi",
    "yaml",
    "zstandard",
    "networkx",
    "sqlalchemy",
    "psutil",
)

PYINSTALLER_EXCLUDES: tuple[str, ...] = (
    "pytest",
    "_pytest",
    "tkinter",
    "matplotlib",
    "scipy",
    "numpy",
    "pandas",
    "PIL",
    "lxml",
    "uvloop",
    "cryptography",
    "torch",
    "sklearn",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "wx",
)


def _detect_host_platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        machine = py_platform.machine().strip().lower()
        if machine in {"arm64", "aarch64"}:
            return "macos-arm64"
        if machine in {"x86_64", "amd64", "x64"}:
            return "macos-x64"
        raise ValueError(f"Unsupported macOS architecture: {machine!r}")
    return "linux"


def _platform_display_label(target_platform: str, *, zh: bool = False) -> str:
    labels_en = {
        "windows": "Windows (x64)",
        "macos-arm64": "macOS (Apple Silicon / arm64)",
        "macos-x64": "macOS (Intel / x86_64)",
        "linux": "Linux (x64)",
    }
    labels_zh = {
        "windows": "Windows (x64)",
        "macos-arm64": "macOS（Apple Silicon / arm64）",
        "macos-x64": "macOS（Intel / x86_64）",
        "linux": "Linux (x64)",
    }
    table = labels_zh if zh else labels_en
    return table.get(target_platform, target_platform)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_GITHUB_REPO_URL = "https://github.com/Smartisa/agent-token-tracker"
_REQUIRED_EN_README_SECTIONS: tuple[str, ...] = (
    "## Why TokenGuard?",
    "## Highlights",
    "## Supported Agents",
    "## Quick Start",
    "## Tracking Savings & Activity Logs",
    "## CLI Commands",
    "## Privacy & Safety",
    "## FAQ",
    "## Community",
    "## Distribution & Support",
)
_REQUIRED_ZH_README_SECTIONS: tuple[str, ...] = (
    "## 为什么需要 TokenGuard？",
    "## 核心亮点",
    "## 支持的 AI 编程工具",
    "## 快速开始",
    "## 节省统计与实时日志",
    "## 常用命令",
    "## 隐私与安全",
    "## 常见问题",
    "## 技术交流群",
    "## 分发与支持",
)


def _render_binary_readme(
    source_text: str,
    *,
    version: str,
    target_platform: str,
    zh: bool,
) -> str:
    """Adapt the canonical repository README for a standalone sourceless archive."""
    plat_label = _platform_display_label(target_platform, zh=zh)
    if zh:
        banner = (
            f"\n> **当前安装包**：TokenGuard `v{version}` — **{plat_label}** 独立无源码二进制发行版"
            "（你已解压当前包，可直接跳至下方 **2. 一键安装并启动**；"
            "如需校验全部文件完整性请查看包内 `SHA256SUMS.txt`）。\n"
        )
    else:
        banner = (
            f"\n> **Current Package**: TokenGuard `v{version}` — **{plat_label}** Standalone Binary Release "
            "(you have already extracted this archive; jump straight to **2. One-Command Install** below, "
            "or verify file integrity against `SHA256SUMS.txt`).\n"
        )

    rendered = source_text.replace("\r\n", "\n")

    # Synchronize version tags/filenames when rendering for PR builds or custom versions.
    rendered = re.sub(
        r"tokenguard-v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9._-]+?)?-(?=(?:windows|macos-arm64|macos-x64|macos|linux)\b)",
        f"tokenguard-v{version}-",
        rendered,
    )
    rendered = re.sub(
        r"`v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9._-]+)?`",
        f"`v{version}`",
        rendered,
    )

    # Rewrite repo-relative links that do not exist inside an unpacked archive.
    rendered = rendered.replace(
        "(../../releases)", f"({_GITHUB_REPO_URL}/releases)"
    )
    rendered = rendered.replace(
        "(./EVALUATION.md)", f"({_GITHUB_REPO_URL}/blob/main/EVALUATION.md)"
    )

    # Keep the source-install instructions usable outside a repository checkout.
    rendered = rendered.replace(
        "pip install -e .", f"pip install git+{_GITHUB_REPO_URL}.git"
    )

    # Inject the package banner cleanly right after the hero </div> block.
    hero_end = rendered.find("</div>")
    if hero_end != -1:
        insert_at = hero_end + len("</div>")
        rendered = rendered[:insert_at] + "\n" + banner + rendered[insert_at:]
    else:
        rendered = banner.lstrip("\n") + "\n" + rendered

    return rendered.rstrip() + "\n"


def _binary_readme_text(
    version: str, target_platform: str, *, repo_root: Path = REPO_ROOT
) -> str:
    src = (repo_root / "README.md").read_text(encoding="utf-8")
    return _render_binary_readme(
        src, version=version, target_platform=target_platform, zh=False
    )


def _binary_readme_zh_text(
    version: str, target_platform: str, *, repo_root: Path = REPO_ROOT
) -> str:
    src = (repo_root / "README_ZH.md").read_text(encoding="utf-8")
    return _render_binary_readme(
        src, version=version, target_platform=target_platform, zh=True
    )


def _scan_path_leaks(bundle_root: Path) -> list[str]:
    """Scan generated/bundled text files for leaked developer machine paths."""
    leaks: list[str] = []
    for rel in _LEAK_SCAN_TEXT_REL_PATHS:
        target = bundle_root / rel
        if not target.is_file() or target.is_symlink():
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if _FORBIDDEN_HANDLE_RE.search(text):
            leaks.append(f"{rel}: forbidden handle")
        if _FORBIDDEN_EXP_ROOT_RE.search(text):
            leaks.append(f"{rel}: forbidden experiment root")
        for match in _POSIX_USERS_RE.finditer(text):
            if match.group(1).lower() not in _ALLOWED_PLACEHOLDER_USERS:
                leaks.append(f"{rel}: leaked /Users/{match.group(1)}")
        for match in _POSIX_HOME_RE.finditer(text):
            if match.group(1).lower() not in _ALLOWED_PLACEHOLDER_USERS:
                leaks.append(f"{rel}: leaked /home/{match.group(1)}")
        for match in _WIN_USERS_RE.finditer(text):
            if match.group(1).lower() not in _ALLOWED_PLACEHOLDER_USERS:
                leaks.append(f"{rel}: leaked C:\\Users\\{match.group(1)}")
    return leaks


def _bundle_dsh_plugin(repo_root: Path, out_file: Path) -> str:
    """Compile and minify ``src/harness/dsh_plugin/index.ts`` into a single ``.mjs``."""
    entry_ts = repo_root / "src" / "harness" / "dsh_plugin" / "index.ts"
    if not entry_ts.is_file():
        raise FileNotFoundError(f"Missing DSH plugin entrypoint: {entry_ts}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    esbuild_bin = shutil.which("esbuild")
    bun_bin = shutil.which("bun")
    npx_bin = shutil.which("npx")

    candidates: list[tuple[str, list[str]]] = []
    if esbuild_bin:
        candidates.append(
            (
                "esbuild",
                [
                    esbuild_bin,
                    str(entry_ts),
                    "--bundle",
                    "--minify",
                    "--format=esm",
                    "--platform=node",
                    "--target=node20",
                    f"--outfile={out_file}",
                ],
            )
        )
    if bun_bin:
        candidates.append(
            (
                "bun",
                [
                    bun_bin,
                    "build",
                    str(entry_ts),
                    "--minify",
                    "--format=esm",
                    "--target=node",
                    "--outfile",
                    str(out_file),
                ],
            )
        )
    if npx_bin:
        candidates.append(
            (
                "npx-esbuild",
                [
                    npx_bin,
                    "--yes",
                    "esbuild",
                    str(entry_ts),
                    "--bundle",
                    "--minify",
                    "--format=esm",
                    "--platform=node",
                    "--target=node20",
                    f"--outfile={out_file}",
                ],
            )
        )

    errors: list[str] = []
    for label, cmd in candidates:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
            return label
        errors.append(
            f"{label} (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    raise RuntimeError(
        "Failed to bundle dsh-plugin/index.mjs. Install esbuild (or bun / npx). "
        f"Attempts: {'; '.join(errors) or 'no bundler found on PATH'}"
    )


def _run_pyinstaller(
    repo_root: Path,
    work_dir: Path,
    *,
    python_exe: str = sys.executable,
) -> Path:
    """Compile ``binary_entry.py`` with PyInstaller ``--onedir`` and return dist dir."""
    entry_script = (
        repo_root / "src" / "harness" / "user_plugin" / "binary_entry.py"
    )
    if not entry_script.is_file():
        raise FileNotFoundError(f"Missing binary entrypoint: {entry_script}")

    dist_dir = work_dir / "pyi_dist"
    build_dir = work_dir / "pyi_build"
    spec_dir = work_dir / "pyi_spec"
    for d in (dist_dir, build_dir, spec_dir):
        d.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        python_exe,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "tokenguard",
        "--paths",
        str(repo_root),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(build_dir),
        "--specpath",
        str(spec_dir),
        "--collect-data",
        "certifi",
    ]
    for mod in PYINSTALLER_HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])
    for mod in PYINSTALLER_EXCLUDES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(entry_script))

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"PyInstaller build failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    out_dir = dist_dir / "tokenguard"
    exe_name = "tokenguard.exe" if os.name == "nt" else "tokenguard"
    if not (out_dir / exe_name).is_file():
        raise FileNotFoundError(
            f"Expected compiled binary at {out_dir / exe_name}"
        )
    if not (out_dir / "_internal").is_dir():
        raise FileNotFoundError(
            f"Expected PyInstaller runtime directory at {out_dir / '_internal'}"
        )
    return out_dir


def _check_secret_bytes(data: bytes, location: str) -> None:
    if _SECRET_RE.search(data):
        raise AssertionError(f"Embedded API key detected in {location}")


def _check_secret_code_consts(obj: Any, location: str) -> None:
    stack: list[Any] = [obj]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            _check_secret_bytes(current.encode("utf-8", errors="ignore"), location)
        elif isinstance(current, (bytes, bytearray)):
            _check_secret_bytes(bytes(current), location)
        elif isinstance(current, types.CodeType):
            stack.extend(current.co_consts)
        elif isinstance(current, (tuple, list, frozenset, set)):
            stack.extend(current)


def _check_secret_pyc(data: bytes, location: str) -> None:
    try:
        code = marshal.loads(data)
    except (ValueError, EOFError, TypeError):
        _check_secret_bytes(data, location)
        return
    if isinstance(code, types.CodeType):
        _check_secret_code_consts(code, location)
    else:
        _check_secret_bytes(data, location)


def _audit_bundle_secrets(bundle_root: Path) -> None:
    """Inspect staged files and compressed bytecode without executing bundle code."""
    for path in bundle_root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(bundle_root).as_posix()
        _check_secret_bytes(path.read_bytes(), rel)
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    _check_secret_bytes(archive.read(member), f"{rel}/{member.filename}")

    # PyInstaller compresses modules individually inside the executable's PYZ.
    from PyInstaller.archive.readers import CArchiveReader

    exe = bundle_root / "bin" / ("tokenguard.exe" if os.name == "nt" else "tokenguard")
    archive = CArchiveReader(str(exe))
    for name, entry in archive.toc.items():
        if entry[-1] == "z":
            pyz = archive.open_embedded_archive(name)
            for module in pyz.toc:
                data = pyz.extract(module, raw=True)
                if data is not None:
                    _check_secret_pyc(data, module)
        else:
            _check_secret_bytes(archive.extract(name), name)


def audit_sourceless_tree(bundle_root: Path) -> dict[str, Any]:
    """Assert *bundle_root* contains zero Python/TypeScript source files."""
    leaked_sources: list[str] = []
    leaked_top_level: list[str] = []
    total_files = 0
    total_symlinks = 0

    for child in sorted(bundle_root.iterdir()):
        if child.name in FORBIDDEN_TOP_LEVEL_NAMES:
            leaked_top_level.append(child.name)

    for root_str, dir_names, file_names in os.walk(bundle_root, followlinks=False):
        root_path = Path(root_str)
        # Check directory symlinks too
        for dname in list(dir_names):
            dp = root_path / dname
            if dp.is_symlink():
                total_symlinks += 1
        for fname in file_names:
            fp = root_path / fname
            rel = fp.relative_to(bundle_root).as_posix()
            if fp.is_symlink():
                total_symlinks += 1
            else:
                total_files += 1
            if fp.suffix.lower() in FORBIDDEN_SOURCE_SUFFIXES:
                leaked_sources.append(rel)

    if leaked_top_level:
        raise AssertionError(
            f"Forbidden source-tree entries found in release bundle: {leaked_top_level}"
        )
    if leaked_sources:
        raise AssertionError(
            f"Source files leaked into sourceless release bundle: {leaked_sources[:20]}"
        )
    return {
        "sourceless_ok": True,
        "regular_files": total_files,
        "symlinks": total_symlinks,
    }


def _collect_staged_entries(
    staging_root: Path,
) -> tuple[list[tuple[str, Path, bool]], list[str]]:
    """Return sorted ``(rel_posix, path, is_symlink)`` entries and SHA-256 lines."""
    entries: list[tuple[str, Path, bool]] = []
    checksum_lines: list[str] = []

    for root_str, dir_names, file_names in os.walk(staging_root, followlinks=False):
        dir_names.sort()
        file_names.sort()
        root_path = Path(root_str)
        for dname in list(dir_names):
            dp = root_path / dname
            if dp.is_symlink():
                rel = dp.relative_to(staging_root).as_posix()
                entries.append((rel, dp, True))
                dir_names.remove(dname)
        for fname in file_names:
            fp = root_path / fname
            rel = fp.relative_to(staging_root).as_posix()
            if fp.is_symlink():
                entries.append((rel, fp, True))
            else:
                entries.append((rel, fp, False))
                checksum_lines.append(f"{_sha256_file(fp)}  {rel}")

    entries.sort(key=lambda item: item[0])
    checksum_lines.sort(key=lambda line: line.split("  ", 1)[1])
    return entries, checksum_lines


def _entry_mode(rel: str, src: Path) -> int:
    if rel == "install.sh" or rel == "bin/tokenguard":
        return 0o755
    if src.suffix.lower() in {".dylib", ".so", ".exe", ".dll", ".pyd"} or ".so." in src.name:
        return 0o755
    if os.name != "nt":
        try:
            st_mode = src.lstat().st_mode
            if st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
                return 0o755
        except OSError:
            pass
    return 0o644


def _write_tar_gz(
    tar_path: Path,
    bundle_name: str,
    entries: list[tuple[str, Path, bool]],
    extra_bytes: list[tuple[str, bytes, int]],
) -> None:
    items: list[tuple[str, str, Any]] = [
        (rel, "fs", (src, is_link)) for rel, src, is_link in entries
    ]
    for rel, data, mode in extra_bytes:
        items.append((rel, "bytes", (data, mode)))
    items.sort(key=lambda item: item[0])

    with tar_path.open("wb") as raw_f:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_f,
            compresslevel=6,
            mtime=FIXED_MTIME,
        ) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for rel, kind, payload in items:
                    info = tarfile.TarInfo(name=f"{bundle_name}/{rel}")
                    info.mtime = FIXED_MTIME
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    if kind == "bytes":
                        data, mode = payload
                        info.size = len(data)
                        info.mode = mode
                        tf.addfile(info, io.BytesIO(data))
                    else:
                        src, is_link = payload
                        if is_link:
                            info.type = tarfile.SYMTYPE
                            info.linkname = os.readlink(src)
                            info.mode = 0o777
                            info.size = 0
                            tf.addfile(info)
                        else:
                            data = src.read_bytes()
                            info.size = len(data)
                            info.mode = _entry_mode(rel, src)
                            tf.addfile(info, io.BytesIO(data))


def _write_zip(
    zip_path: Path,
    bundle_name: str,
    entries: list[tuple[str, Path, bool]],
    extra_bytes: list[tuple[str, bytes, int]],
) -> None:
    """Write deterministic zip archive.

    Symlinks to regular files are materialized as regular files in zip archives
    so Python ``zipfile`` and Windows/macOS extractors unpack working binaries.
    """
    items: list[tuple[str, str, Any]] = [
        (rel, "fs", (src, is_link)) for rel, src, is_link in entries
    ]
    for rel, data, mode in extra_bytes:
        items.append((rel, "bytes", (data, mode)))
    items.sort(key=lambda item: item[0])

    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for rel, kind, payload in items:
            if kind == "bytes":
                data, mode = payload
            else:
                src, is_link = payload
                if is_link:
                    target = src.resolve()
                    if target.is_dir():
                        continue
                    data = target.read_bytes()
                    mode = _entry_mode(rel, target)
                else:
                    data = src.read_bytes()
                    mode = _entry_mode(rel, src)
            zi = zipfile.ZipInfo(
                filename=f"{bundle_name}/{rel}", date_time=FIXED_ZIP_TIME
            )
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, data)


def build_binary_package(
    repo_root: Path,
    out_dir: Path,
    *,
    version: str = DEFAULT_VERSION,
    target_platform: str | None = None,
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    plat = target_platform or _detect_host_platform()
    if plat not in SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {plat!r}; expected one of {SUPPORTED_PLATFORMS}"
        )
    host_plat = _detect_host_platform()
    if plat != host_plat:
        raise ValueError(
            f"Cross-compiling from {host_plat!r} to {plat!r} is not supported; "
            "build natively on the target OS."
        )

    config_path = repo_root / "src" / "harness" / "user_plugin" / "config.py"
    if runpy.run_path(str(config_path))["DEFAULT_BUILTIN_API_KEY"] != "":
        raise AssertionError("DEFAULT_BUILTIN_API_KEY must be empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = f"tokenguard-v{version}-{plat}"
    work_dir = Path(tempfile.mkdtemp(prefix="tg_bin_build_"))
    try:
        # 1. Build standalone PyInstaller --onedir binary.
        pyi_out = _run_pyinstaller(repo_root, work_dir, python_exe=python_exe)

        # 2. Assemble clean sourceless staging directory.
        staging = work_dir / "staging" / bundle_name
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pyi_out, staging / "bin", symlinks=True)

        # Remove any stray .py/.pyi files third-party hooks may have copied as data
        # inside _internal/ (compiled bytecode lives in PYZ / base_library.zip).
        removed_stray_py: list[str] = []
        internal_dir = staging / "bin" / "_internal"
        for stray in sorted(internal_dir.rglob("*")):
            if stray.is_file() and not stray.is_symlink():
                if stray.suffix.lower() in FORBIDDEN_SOURCE_SUFFIXES:
                    removed_stray_py.append(
                        stray.relative_to(staging).as_posix()
                    )
                    stray.unlink()

        # 3. Bundle & minify DSH plugin to single .mjs (zero .ts files).
        dsh_bundler = _bundle_dsh_plugin(
            repo_root, staging / "dsh-plugin" / "index.mjs"
        )

        # 4. Copy installers, community QR asset, and generate bilingual READMEs.
        shutil.copy2(repo_root / "install.sh", staging / "install.sh")
        shutil.copy2(repo_root / "install.ps1", staging / "install.ps1")
        if os.name != "nt":
            os.chmod(staging / "install.sh", 0o755)
            os.chmod(staging / "bin" / "tokenguard", 0o755)
        (staging / "README.md").write_text(
            _binary_readme_text(version, plat, repo_root=repo_root),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "README_ZH.md").write_text(
            _binary_readme_zh_text(version, plat, repo_root=repo_root),
            encoding="utf-8",
            newline="\n",
        )
        qr_src = repo_root / "assets" / "wechat-group-qr.jpg"
        if not qr_src.is_file() or qr_src.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing required release asset: {qr_src}"
            )
        (staging / "assets").mkdir(parents=True, exist_ok=True)
        shutil.copy2(qr_src, staging / "assets" / "wechat-group-qr.jpg")

        # 5. Audit staged tree strictly for zero source files, required assets,
        #    and zero leaked developer paths.
        audit = audit_sourceless_tree(staging)
        _audit_bundle_secrets(staging)
        for req_rel in _REQUIRED_RELEASE_ASSETS:
            req_file = staging / req_rel
            if not req_file.is_file() or req_file.stat().st_size == 0:
                raise AssertionError(
                    f"Missing or empty required release asset: {req_rel}"
                )
        leaks = _scan_path_leaks(staging)
        if leaks:
            raise AssertionError(
                f"Path or handle leaks found in release bundle: {leaks[:20]}"
            )

        # 6. Collect files, compute SHA256SUMS.txt & RELEASE_MANIFEST.json.
        entries, checksum_lines = _collect_staged_entries(staging)
        exe_rel = "bin/tokenguard.exe" if plat == "windows" else "bin/tokenguard"
        manifest_obj = {
            "schema_version": "tokenguard-binary-release-v1",
            "distribution_mode": "binary-sourceless",
            "contains_source_code": False,
            "package_name": "tokenguard",
            "version": version,
            "target_platform": plat,
            "arch": py_platform.machine(),
            "bundle_root": bundle_name,
            "dsh_plugin_bundler": dsh_bundler,
            "regular_file_count": audit["regular_files"] + 2,
            "symlink_count": audit["symlinks"],
            "entry_points": {
                "binary": exe_rel,
                "install_posix": "./install.sh",
                "install_windows": ".\\install.ps1",
                "dsh_plugin": "dsh-plugin/index.mjs",
            },
        }
        manifest_bytes = (
            json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        checksum_lines.append(
            f"{_sha256_bytes(manifest_bytes)}  RELEASE_MANIFEST.json"
        )
        checksum_lines.sort(key=lambda line: line.split("  ", 1)[1])
        sha_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")

        extra_bytes = [
            ("RELEASE_MANIFEST.json", manifest_bytes, 0o644),
            ("SHA256SUMS.txt", sha_bytes, 0o644),
        ]

        emit_tar = plat in {"macos-arm64", "macos-x64", "linux"}
        emit_zip = plat in {"macos-arm64", "macos-x64", "windows"}
        tar_path = out_dir / f"{bundle_name}.tar.gz"
        zip_path = out_dir / f"{bundle_name}.zip"

        result: dict[str, Any] = {
            "ok": True,
            "distribution_mode": "binary-sourceless",
            "bundle_name": bundle_name,
            "version": version,
            "platform": plat,
            "arch": py_platform.machine(),
            "dsh_plugin_bundler": dsh_bundler,
            "removed_stray_internal_sources": removed_stray_py,
            "regular_files": audit["regular_files"] + 2,
            "symlinks": audit["symlinks"],
            "tar_gz": None,
            "tar_gz_bytes": None,
            "tar_gz_sha256": None,
            "zip": None,
            "zip_bytes": None,
            "zip_sha256": None,
        }

        if emit_tar:
            _write_tar_gz(tar_path, bundle_name, entries, extra_bytes)
            result["tar_gz"] = str(tar_path)
            result["tar_gz_bytes"] = tar_path.stat().st_size
            result["tar_gz_sha256"] = _sha256_file(tar_path)

        if emit_zip:
            _write_zip(zip_path, bundle_name, entries, extra_bytes)
            result["zip"] = str(zip_path)
            result["zip_bytes"] = zip_path.stat().st_size
            result["zip_sha256"] = _sha256_file(zip_path)

        return result
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _run_bin(
    binary_exe: Path,
    args: list[str] | str,
    *,
    env: dict[str, str],
    cwd: Path,
    stdin_text: str | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    # CMD parses its /c tail itself, including quotes inside a command group.
    invocation = (
        f"{subprocess.list2cmdline([str(binary_exe)])} {args}"
        if isinstance(args, str)
        else [str(binary_exe), *args]
    )
    return subprocess.run(
        invocation,
        cwd=str(cwd),
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )


def _find_git_bash() -> Path | None:
    """Find Git for Windows without selecting the System32 WSL launcher."""
    configured = os.environ.get("CLAUDE_CODE_GIT_BASH_PATH")
    if configured and Path(configured).is_file():
        return Path(configured)

    roots = []
    git = shutil.which("git.exe")
    if git:
        roots.append(Path(git).parent.parent)
    for key in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        if root := os.environ.get(key):
            roots.append(Path(root) / "Git")
    if local := os.environ.get("LOCALAPPDATA"):
        roots.append(Path(local) / "Programs" / "Git")
    # Portable Git can expose only its shell directory on PATH.
    for entry in os.get_exec_path():
        folder = Path(entry)
        if folder.name.lower() == "bin" and (folder / "bash.exe").is_file():
            root = folder.parent.parent if folder.parent.name.lower() == "usr" else folder.parent
            if (root / "cmd" / "git.exe").is_file():
                roots.append(root)
    for root in roots:
        for subdir in ("bin", "usr/bin"):
            bash = root / subdir / "bash.exe"
            if bash.is_file():
                return bash
    return None


def _matches_windows_hook_command(
    command: str, binary_exe: PurePath, host: str, state_dir: PurePath
) -> bool:
    command = command.strip()
    # Split the launcher on spaces and tabs so line breaks cannot separate tokens.
    tokens = re.split(r"[ \t]+", command)
    powershell_launcher = tokens[0].lower() in {"powershell", "powershell.exe", "pwsh", "pwsh.exe"}
    if powershell_launcher:
        if len(tokens) < 3 or tokens[-2].lower() not in {"-encodedcommand", "-e", "-enc"}:
            return False

        switches = iter(token.lower() for token in tokens[1:-2])
        for switch in switches:
            if switch in {"-noprofile", "-noninteractive", "-nologo"}:
                continue
            if switch == "-executionpolicy" and next(switches, None) == "bypass":
                continue
            return False

        try:
            command = base64.b64decode(tokens[-1], validate=True).decode("utf-16-le").strip()
        except ValueError:
            return False
        command = command.removesuffix("; exit $LASTEXITCODE").rstrip()

    if command.startswith("&"):
        # PowerShell escapes apostrophes and smart single quotes by doubling them.
        def literal(path: PurePath) -> str:
            escaped = re.sub(r"['\u2018\u2019\u201a\u201b]", r"\g<0>\g<0>", path.as_posix())
            return re.escape("'" + escaped + "'")

        host_args = rf"--host\s+{re.escape(host)}"
        state_args = rf"--state-dir\s+{literal(state_dir)}"
        return re.fullmatch(
            rf"&\s+{literal(binary_exe)}\s+_hook\s+(?:{host_args}\s+{state_args}|{state_args}\s+{host_args})",
            command,
        ) is not None
    if powershell_launcher:
        return False

    if command.startswith("(") and command.endswith(")"):
        command = command[1:-1]
    # Tokenize shell punctuation separately so unmatched parentheses or other
    # operators outside the quoted paths cannot pass the argument check.
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.commenters = ""
    lexer.whitespace_split = True
    try:
        args = list(lexer)
    except ValueError:
        return False
    host_args = ["--host", host]
    state_args = ["--state-dir", state_dir.as_posix()]
    return args[:2] == [binary_exe.as_posix(), "_hook"] and args[2:] in (
        host_args + state_args,
        state_args + host_args,
    )


def _installed_hook_command(settings_path: Path, event: str, command: str) -> str:
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    for group in settings["hooks"][event]:
        for hook in group["hooks"]:
            if hook.get("type") == "command" and hook.get("command") == command:
                return hook["command"]
    raise AssertionError(f"TokenGuard {event} command missing from {settings_path}")


def _extract_archive(
    dest: Path, *, tar_path: Path | None, zip_path: Path | None
) -> Path:
    if tar_path is not None and tar_path.is_file():
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe tar member path: {member.name}")
            if "filter" in inspect.signature(tf.extractall).parameters:
                tf.extractall(dest, filter="tar")
            else:
                tf.extractall(dest)
    elif zip_path is not None and zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member_name in zf.namelist():
                if member_name.startswith("/") or ".." in Path(member_name).parts:
                    raise ValueError(f"Unsafe zip member path: {member_name}")
            zf.extractall(dest)
            # Restore POSIX executable bits stored in zip external_attr.
            if os.name != "nt":
                for info in zf.infolist():
                    mode = (info.external_attr >> 16) & 0o777
                    if mode & 0o111:
                        target = dest / info.filename
                        if target.is_file():
                            os.chmod(target, mode)
    else:
        raise FileNotFoundError(
            f"Neither tar_path ({tar_path}) nor zip_path ({zip_path}) exists"
        )

    roots = [p for p in dest.iterdir() if p.is_dir()]
    assert len(roots) == 1, f"Expected single root dir, got {roots}"
    return roots[0]


def verify_binary_package(
    tar_path: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, Any]:
    """Unpack sourceless archive into an isolated dir and run full 3-host E2E."""
    if tar_path is None and zip_path is None:
        raise ValueError("At least one of tar_path or zip_path must be provided")

    base = "/tmp" if os.name != "nt" and Path("/tmp").is_dir() else None
    tmp_dir = Path(tempfile.mkdtemp(prefix="tg_bin_verify_", dir=base)).resolve()
    extract_dir = tmp_dir / "unpacked"
    extract_dir.mkdir(parents=True, exist_ok=True)
    daemon_state_dir: Path | None = None
    binary_exe: Path | None = None
    clean_env: dict[str, str] | None = None
    try:
        bundle_root = _extract_archive(
            extract_dir, tar_path=tar_path, zip_path=zip_path
        )

        # 1. Strict sourceless audit (ZERO .py / .ts / src / tools / test / docs),
        #    required bilingual assets, bundled certifi CA roots, and zero path leaks.
        audit = audit_sourceless_tree(bundle_root)
        _audit_bundle_secrets(bundle_root)
        for req_rel in _REQUIRED_RELEASE_ASSETS:
            req_path = bundle_root / req_rel
            assert req_path.is_file() and req_path.stat().st_size > 0, (
                f"Missing or empty required release asset: {req_rel}"
            )
        ca_candidates = list(
            (bundle_root / "bin" / "_internal").rglob("cacert.pem")
        )
        assert ca_candidates and ca_candidates[0].stat().st_size > 0, (
            "Missing bundled certifi cacert.pem inside bin/_internal/"
        )
        leaks = _scan_path_leaks(bundle_root)
        assert not leaks, f"Leaked paths/handles in unpacked bundle: {leaks}"

        # 1.5 Verify bundled bilingual READMEs retain all 10 canonical sections
        #     and contain no broken repo-relative links or local source installs.
        en_readme = (bundle_root / "README.md").read_text(encoding="utf-8")
        zh_readme = (bundle_root / "README_ZH.md").read_text(encoding="utf-8")
        for heading in _REQUIRED_EN_README_SECTIONS:
            assert heading in en_readme, f"Bundled README.md missing section {heading!r}"
        for heading in _REQUIRED_ZH_README_SECTIONS:
            assert heading in zh_readme, f"Bundled README_ZH.md missing section {heading!r}"
        for label, doc_text in (("README.md", en_readme), ("README_ZH.md", zh_readme)):
            qr_image = r"!\[[^\]]+\]\(\./assets/wechat-group-qr\.jpg\)"
            assert re.search(qr_image, doc_text), f"Bundled {label} missing WeChat QR image"
            assert "(../../releases)" not in doc_text, (
                f"Bundled {label} kept broken relative releases link"
            )
            assert "(./EVALUATION.md)" not in doc_text, (
                f"Bundled {label} kept broken relative EVALUATION.md link"
            )
            assert "pip install -e ." not in doc_text, (
                f"Bundled sourceless {label} should not instruct `pip install -e .`"
            )

        # 1a. Verify RELEASE_MANIFEST.json metadata and macOS binary architecture.
        manifest_path = bundle_root / "RELEASE_MANIFEST.json"
        assert manifest_path.is_file(), "Missing RELEASE_MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_plat = str(manifest.get("target_platform", ""))
        manifest_arch = str(manifest.get("arch", "")).lower()
        assert manifest.get("contains_source_code") is False
        assert manifest_plat in SUPPORTED_PLATFORMS, (
            f"Unexpected target_platform in manifest: {manifest_plat!r}"
        )
        if manifest_plat == "macos-x64":
            assert manifest_arch in {"x86_64", "amd64", "x64"}, (
                f"Expected x86_64 arch for macos-x64, got {manifest_arch!r}"
            )
        elif manifest_plat == "macos-arm64":
            assert manifest_arch in {"arm64", "aarch64"}, (
                f"Expected arm64 arch for macos-arm64, got {manifest_arch!r}"
            )
        if sys.platform == "darwin" and manifest_plat.startswith("macos-"):
            file_bin = shutil.which("file")
            if file_bin:
                file_out = subprocess.run(
                    [file_bin, str(bundle_root / "bin" / "tokenguard")],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                assert file_out.returncode == 0, file_out.stderr
                expected_macho = "x86_64" if manifest_plat == "macos-x64" else "arm64"
                assert expected_macho in file_out.stdout, (
                    f"Mach-O arch mismatch for {manifest_plat}: {file_out.stdout.strip()}"
                )

        # 1b. When both tar.gz and zip are emitted (e.g. macOS), verify zip
        #     independently unpacks with zero source files, valid SHA256SUMS,
        #     and a working binary.
        zip_verified = False
        if (
            tar_path is not None
            and tar_path.is_file()
            and zip_path is not None
            and zip_path.is_file()
        ):
            zip_dir = tmp_dir / "unpacked_zip"
            zip_dir.mkdir(parents=True, exist_ok=True)
            zip_root = _extract_archive(zip_dir, tar_path=None, zip_path=zip_path)
            audit_sourceless_tree(zip_root)
            _audit_bundle_secrets(zip_root)
            zip_sums = zip_root / "SHA256SUMS.txt"
            assert zip_sums.is_file(), "Missing SHA256SUMS.txt in zip archive"
            for zline in zip_sums.read_text(encoding="utf-8").splitlines():
                if not zline.strip():
                    continue
                zdigest, zrel = zline.split("  ", 1)
                ztarget = zip_root / zrel
                assert ztarget.is_file(), f"Missing listed file in zip: {zrel}"
                assert _sha256_file(ztarget) == zdigest, (
                    f"SHA-256 mismatch in zip for {zrel}"
                )
            zip_exe = zip_root / "bin" / (
                "tokenguard.exe" if os.name == "nt" else "tokenguard"
            )
            assert zip_exe.is_file(), f"Missing binary in zip: {zip_exe}"
            zip_help = subprocess.run(
                [str(zip_exe), "--help"],
                cwd=str(zip_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            assert zip_help.returncode == 0, (
                f"Zip binary --help failed: {zip_help.stderr}"
            )
            zip_verified = True

        # 2. Verify SHA256SUMS.txt covers every regular file cleanly.
        sums_file = bundle_root / "SHA256SUMS.txt"
        assert sums_file.is_file(), "Missing SHA256SUMS.txt"
        listed: dict[str, str] = {}
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
            target = bundle_root / rel
            assert target.is_file() and not target.is_symlink(), (
                f"Missing listed regular file: {rel}"
            )
            assert _sha256_file(target) == digest, f"SHA-256 mismatch for {rel}"

        actual_regular_files = {
            p.relative_to(bundle_root).as_posix()
            for p in bundle_root.rglob("*")
            if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS.txt"
        }
        assert actual_regular_files == set(listed), (
            f"Unlisted or missing files: extra={actual_regular_files - set(listed)}, "
            f"missing={set(listed) - actual_regular_files}"
        )

        # 3. Verify bundled DSH plugin JS syntax (if node is available).
        dsh_mjs = bundle_root / "dsh-plugin" / "index.mjs"
        assert dsh_mjs.is_file() and dsh_mjs.stat().st_size > 0
        node_syntax_ok = False
        node_bin = shutil.which("node")
        if node_bin:
            chk = subprocess.run(
                [node_bin, "--check", str(dsh_mjs)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert chk.returncode == 0, (
                f"node --check failed on dsh-plugin/index.mjs: {chk.stderr}"
            )
            node_syntax_ok = True

        # 4. Prepare completely isolated environment (NO PYTHONPATH, isolated HOME).
        exe_name = "tokenguard.exe" if os.name == "nt" else "tokenguard"
        binary_exe = bundle_root / "bin" / exe_name
        assert binary_exe.is_file(), f"Missing binary: {binary_exe}"

        iso_home = tmp_dir / "home"
        state_dir = tmp_dir / "state"
        fresh_state_dir = tmp_dir / "fresh_state"
        claude_dir = iso_home / ".claude"
        codex_dir = iso_home / ".codex"
        dsh_dir = iso_home / ".dsh"
        workspace = tmp_dir / "workspace"
        for d in (
            iso_home,
            state_dir,
            fresh_state_dir,
            claude_dir,
            codex_dir,
            dsh_dir,
            workspace,
        ):
            d.mkdir(parents=True, exist_ok=True)
        clean_env = {
            name: value
            for name, value in os.environ.items()
            if not name.upper().endswith(("_API_KEY", "_API_TOKEN", "_ACCESS_TOKEN"))
        }
        for drop_key in (
            "PYTHONPATH",
            "RQ4_RUN_ID",
            "PYTEST_CURRENT_TEST",
            "TOKENGUARD_DISABLE_BUILTIN_KEY",
            "TOKENGUARD_BYPASS",
            "TOKENGUARD_ROLE",
            "TOKENGUARD_JUDGE_DEPTH",
            "TOKENGUARD_JUDGE_RUN_ID",
            "TOKENGUARD_CONFIG_PATH",
            "TOKENGUARD_STATE_DIR",
            "TOKENGUARD_PIPE_NAME",
        ):
            clean_env.pop(drop_key, None)
        clean_env["HOME"] = str(iso_home)
        clean_env["USERPROFILE"] = str(iso_home)
        clean_env["CODEX_HOME"] = str(codex_dir)
        clean_env["DSH_HOME"] = str(dsh_dir)
        clean_env["PYTHONUTF8"] = "1"
        clean_env["PYTHONIOENCODING"] = "utf-8"

        # 5. Verify installer --dry-run uses bundled binary & skips pip/Python.
        if os.name != "nt":
            dry = subprocess.run(
                [
                    "sh",
                    str(bundle_root / "install.sh"),
                    "--dry-run",
                    "--state-dir",
                    str(tmp_dir / "dry_state"),
                ],
                cwd=str(bundle_root),
                env=clean_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            assert dry.returncode == 0, f"install.sh --dry-run failed: {dry.stderr}"
            assert "pip install" not in dry.stdout
            assert str(binary_exe) in dry.stdout
        else:
            ps_exe = shutil.which("pwsh") or shutil.which("powershell")
            if ps_exe:
                dry = subprocess.run(
                    [
                        ps_exe,
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(bundle_root / "install.ps1"),
                        "--dry-run",
                        "--state-dir",
                        str(tmp_dir / "dry_state"),
                    ],
                    cwd=str(bundle_root),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                    check=False,
                )
                assert dry.returncode == 0, (
                    f"install.ps1 --dry-run failed: {dry.stdout}\n{dry.stderr}"
                )
                assert "pip install" not in dry.stdout.lower()
                assert (
                    str(binary_exe.resolve()).lower() in dry.stdout.lower()
                    or "bin\\tokenguard.exe" in dry.stdout.lower()
                ), f"Expected bundled binary in install.ps1 dry-run output:\n{dry.stdout}"

        # 6. Start the default auto configuration with no credentials or host CLI.
        fresh_env = {**clean_env, "PATH": str(fresh_state_dir)}
        fresh_status_proc = _run_bin(
            binary_exe,
            ["status", "--state-dir", str(fresh_state_dir), "--json"],
            env=fresh_env,
            cwd=tmp_dir,
        )
        assert fresh_status_proc.returncode == 0, (
            f"fresh status failed: {fresh_status_proc.stderr}"
        )
        fresh_status = json.loads(fresh_status_proc.stdout)
        if (
            fresh_status["config"]["semantic_mode_preference"] != "auto"
            or fresh_status["config"]["api_key"] is not None
            or fresh_status["key_configured"] is not False
            or fresh_status["effective_semantic_mode"] not in ("auto", "local_only")
        ):
            raise AssertionError("Fresh binary must default to keyless auto mode")
        daemon_state_dir = fresh_state_dir
        fresh_start = _run_bin(
            binary_exe,
            ["start", "--state-dir", str(fresh_state_dir), "--json"],
            env=fresh_env,
            cwd=tmp_dir,
        )
        if fresh_start.returncode != 0 or not json.loads(fresh_start.stdout)["ok"]:
            raise AssertionError("Keyless auto startup failed")
        fresh_stop = _run_bin(
            binary_exe,
            ["stop", "--state-dir", str(fresh_state_dir), "--json"],
            env=fresh_env,
            cwd=tmp_dir,
        )
        if fresh_stop.returncode != 0 or not json.loads(fresh_stop.stdout)["ok"]:
            raise AssertionError("Keyless auto daemon shutdown failed")
        daemon_state_dir = state_dir

        # 7. Pre-seed user host configs to verify lossless backup & uninstall.
        claude_settings = claude_dir / "settings.json"
        codex_hooks = codex_dir / "hooks.json"
        codex_config = codex_dir / "config.toml"
        dsh_patch = dsh_dir / "cordis.patch.yml"

        claude_settings.write_text(
            json.dumps(
                {
                    "hooks": {
                        "PreToolUse": [
                            {
                                "matcher": "Bash",
                                "hooks": [
                                    {"type": "command", "command": "echo user-claude"}
                                ],
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        codex_hooks.write_text(
            json.dumps(
                {
                    "hooks": {
                        "PreToolUse": [
                            {
                                "matcher": "shell",
                                "hooks": [
                                    {"type": "command", "command": "echo user-codex"}
                                ],
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        codex_config.write_text("[user_marker]\nkeep = true\n", encoding="utf-8")
        dsh_patch.write_text(
            "- insert:\n    - id: user-plugin\n      name: 'demo/user.ts'\n",
            encoding="utf-8",
        )

        # 8. Pre-seed a stale plugin_config.json pointing at an old deleted repo
        #    to prove upgrading to a new sourceless binary updates repo_root &
        #    python_exe cleanly (instead of leaving DSH on the stale path).
        stale_repo = tmp_dir / "deleted_old_source_repo"
        (state_dir / "plugin_config.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "state_dir": str(state_dir),
                    "repo_root": str(stale_repo),
                    "python_exe": str(stale_repo / "python"),
                    "mode": "active",
                    "preset": "W1-MATURE-V30",
                    "semantic_mode_preference": "local_only",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Install all 3 hosts and start silent daemon (local-only for offline CI).
        inst_proc = _run_bin(
            binary_exe,
            [
                "install",
                "--state-dir",
                str(state_dir),
                "--hosts",
                "claude,codex,dsh",
                "--local-only",
                "--claude-settings",
                str(claude_settings),
                "--codex-home",
                str(codex_dir),
                "--dsh-home",
                str(dsh_dir),
                "--start",
                "--json",
            ],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert inst_proc.returncode == 0, (
            f"binary install failed:\n{inst_proc.stdout}\n{inst_proc.stderr}"
        )
        inst_out = json.loads(inst_proc.stdout)
        assert inst_out["ok"] is True
        assert inst_out["daemon"]["ok"] is True
        if (
            inst_out["config"]["semantic_mode_preference"] != "local_only"
            or inst_out["key_configured"] is not False
            or inst_out["effective_semantic_mode"] != "local_only"
            or inst_out["daemon"].get("semantic_mode") != "local_only"
        ):
            raise AssertionError("Expected keyless local_only startup")
        assert Path(inst_out["config"]["repo_root"]).resolve() == bundle_root.resolve(), (
            f"Stale repo_root was not updated on upgrade: {inst_out['config']['repo_root']}"
        )
        assert Path(inst_out["config"]["python_exe"]).resolve() == binary_exe.resolve()
        for host in ("claude", "codex"):
            command = inst_out["install"][host]["command"]
            if os.name == "nt":
                assert _matches_windows_hook_command(
                    command, binary_exe, host, state_dir
                ), f"Unexpected Windows {host} hook command: {command!r}"
            else:
                assert "hook_client.py" not in command
                assert f"_hook --host {host}" in command
        assert inst_out["install"]["dsh"]["plugin_entry"].endswith(
            "dsh-plugin/index.mjs"
        )
        assert "dsh_plugin_entry_missing" not in inst_out["install"]["dsh"].get(
            "warnings", []
        )

        # 9. Run full doctor (daemon ping + Claude/Codex/DSH live probes).
        doc_proc = _run_bin(
            binary_exe,
            [
                "doctor",
                "--state-dir",
                str(state_dir),
                "--claude-settings",
                str(claude_settings),
                "--codex-home",
                str(codex_dir),
                "--dsh-home",
                str(dsh_dir),
                "--json",
            ],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert doc_proc.returncode == 0, (
            f"binary doctor failed:\n{doc_proc.stdout}\n{doc_proc.stderr}"
        )
        doc_out = json.loads(doc_proc.stdout)
        assert doc_out["ok"] is True
        assert doc_out["daemon"]["running"] is True
        assert doc_out["hosts"]["all_installed"] is True
        assert doc_out["probes"]["all_ok"] is True

        # 10. Drive real Claude Code multi-turn hooks through the installed binary.
        sample_file = workspace / "demo.txt"
        sample_file.write_text("hello world\n", encoding="utf-8", newline="\n")
        sess_id = "binary-e2e-claude-001"
        git_bash = _find_git_bash() if os.name == "nt" else None

        def _hook(host: str, payload: dict[str, Any]) -> dict[str, Any]:
            runner = binary_exe
            args: list[str] | str = ["_hook", "--host", host, "--state-dir", str(state_dir)]
            if os.name == "nt":
                settings_path = claude_settings if host == "claude" else codex_hooks
                command = _installed_hook_command(
                    settings_path, payload["hook_event_name"], inst_out["install"][host]["command"]
                )
                if host == "claude":
                    if git_bash is None:
                        raise RuntimeError("Git Bash is required to verify the Claude hook on Windows")
                    runner, args = git_bash, ["-c", command]
                else:
                    runner = Path(clean_env.get("COMSPEC") or "cmd.exe")
                    args = f"/d /c {command}"
            proc = _run_bin(
                runner,
                args,
                env=clean_env,
                cwd=workspace,
                stdin_text=json.dumps(payload, ensure_ascii=False),
            )
            assert proc.returncode == 0, (
                f"_hook {host} failed via {runner} {args} (exit {proc.returncode}): "
                f"{proc.stdout}\n{proc.stderr}"
            )
            return json.loads(proc.stdout)

        # Turn 1: explicit read-only ban -> E.2 blocks Write.
        t1_prompt = _hook(
            "claude",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": sess_id,
                "turn_id": "t1",
                "cwd": str(workspace),
                "prompt": "Audit demo.txt only. Do NOT edit any files yet.",
            },
        )
        assert isinstance(t1_prompt, dict)

        write_payload = {
            "hook_event_name": "PreToolUse",
            "session_id": sess_id,
            "turn_id": "t1",
            "cwd": str(workspace),
            "tool_name": "Write",
            "tool_input": {
                "file_path": str(sample_file),
                "content": "changed\n",
            },
            "tool_use_id": "call-e2",
        }
        e2_resp = _hook("claude", write_payload)
        e2_out = e2_resp.get("hookSpecificOutput", {})
        assert e2_out.get("permissionDecision") == "deny", (
            f"Expected E.2 deny, got: {e2_resp}"
        )
        assert "user constraint" in str(
            e2_out.get("permissionDecisionReason", "")
        ).lower(), f"Expected E.2 constraint reason, got: {e2_resp}"

        # Turn 2: scoped edit pivot lifts E.2 for demo.txt; Read + B.1 no-op
        # Write proves B.1 itself blocks the no-op write (not a stuck E.2 ban),
        # and a real Write to demo.txt is allowed.
        _hook(
            "claude",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": sess_id,
                "turn_id": "t2",
                "cwd": str(workspace),
                "prompt": "Now please edit demo.txt.",
            },
        )
        _hook(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": sess_id,
                "turn_id": "t2",
                "cwd": str(workspace),
                "tool_name": "Read",
                "tool_input": {"file_path": str(sample_file)},
                "tool_use_id": "call-read",
            },
        )
        _hook(
            "claude",
            {
                "hook_event_name": "PostToolUse",
                "session_id": sess_id,
                "turn_id": "t2",
                "cwd": str(workspace),
                "tool_name": "Read",
                "tool_input": {"file_path": str(sample_file)},
                "tool_response": {
                    "file": {
                        "content": "hello world\n",
                        "startLine": 1,
                        "numLines": 1,
                        "totalLines": 1,
                    }
                },
                "tool_use_id": "call-read",
            },
        )
        b1_resp = _hook(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": sess_id,
                "turn_id": "t2",
                "cwd": str(workspace),
                "tool_name": "Write",
                "tool_input": {
                    "file_path": str(sample_file),
                    "content": "hello world\n",
                },
                "tool_use_id": "call-b1",
            },
        )
        b1_out = b1_resp.get("hookSpecificOutput", {})
        assert b1_out.get("permissionDecision") == "deny", (
            f"Expected B.1 no-op write deny, got: {b1_resp}"
        )
        assert "makes no change" in str(
            b1_out.get("permissionDecisionReason", "")
        ).lower(), (
            f"Expected B.1 no-op block instead of stuck E.2 constraint block: {b1_resp}"
        )

        t2_allowed = _hook(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": sess_id,
                "turn_id": "t2",
                "cwd": str(workspace),
                "tool_name": "Write",
                "tool_input": {
                    "file_path": str(sample_file),
                    "content": "actually changed\n",
                },
                "tool_use_id": "call-t2-allow",
            },
        )
        assert (
            t2_allowed.get("hookSpecificOutput", {}).get("permissionDecision")
            != "deny"
        ), f"Expected Turn 2 scoped edit to demo.txt to be allowed, got: {t2_allowed}"

        # Turn 3: sibling file outside the Turn 2 scoped lift stays blocked by E.2.
        _hook(
            "claude",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": sess_id,
                "turn_id": "t3",
                "cwd": str(workspace),
                "prompt": "Summarize what changed.",
            },
        )
        other_file = workspace / "other.txt"
        t3_other_blocked = _hook(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": sess_id,
                "turn_id": "t3",
                "cwd": str(workspace),
                "tool_name": "Write",
                "tool_input": {
                    "file_path": str(other_file),
                    "content": "unauthorized\n",
                },
                "tool_use_id": "call-t3-other",
            },
        )
        t3_other_out = t3_other_blocked.get("hookSpecificOutput", {})
        assert t3_other_out.get("permissionDecision") == "deny", (
            f"Expected sibling file write to remain blocked by E.2, got: {t3_other_blocked}"
        )
        assert "user constraint" in str(
            t3_other_out.get("permissionDecisionReason", "")
        ).lower(), (
            f"Expected E.2 constraint reason for sibling file, got: {t3_other_blocked}"
        )

        stop_resp = _hook(
            "claude",
            {
                "hook_event_name": "Stop",
                "session_id": sess_id,
                "cwd": str(workspace),
            },
        )
        assert stop_resp == {}

        # 10b. Drive real Codex multi-turn hooks through `bin/tokenguard _hook`.
        codex_sess_id = "binary-e2e-codex-001"
        _hook(
            "codex",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": codex_sess_id,
                "turn_id": "cx-t1",
                "cwd": str(workspace),
                "prompt": "Audit demo.txt only. Do NOT modify any files yet.",
            },
        )
        codex_e2 = _hook(
            "codex",
            {
                "hook_event_name": "PreToolUse",
                "session_id": codex_sess_id,
                "turn_id": "cx-t1",
                "cwd": str(workspace),
                "tool_name": "write_file",
                "tool_input": {
                    "path": str(sample_file),
                    "content": "changed-by-codex\n",
                },
                "tool_use_id": "cx-call-e2",
            },
        )
        assert (
            codex_e2.get("hookSpecificOutput", {}).get("permissionDecision")
            == "deny"
        ), f"Expected Codex E.2 deny, got: {codex_e2}"
        _hook(
            "codex",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": codex_sess_id,
                "turn_id": "cx-t2",
                "cwd": str(workspace),
                "prompt": "Now please edit demo.txt.",
            },
        )
        codex_patch_ok = _hook(
            "codex",
            {
                "hook_event_name": "PreToolUse",
                "session_id": codex_sess_id,
                "turn_id": "cx-t2",
                "cwd": str(workspace),
                "tool_name": "apply_patch",
                "tool_input": {
                    "command": (
                        "*** Begin Patch\n"
                        f"*** Update File: {sample_file}\n"
                        "@@\n"
                        "-hello world\n"
                        "+hello codex\n"
                        "*** End Patch"
                    )
                },
                "tool_use_id": "cx-call-patch-ok",
            },
        )
        assert (
            codex_patch_ok.get("hookSpecificOutput", {}).get(
                "permissionDecision"
            )
            != "deny"
        ), f"Expected Codex Turn 2 apply_patch on demo.txt to be allowed, got: {codex_patch_ok}"
        codex_stop = _hook(
            "codex",
            {
                "hook_event_name": "Stop",
                "session_id": codex_sess_id,
                "cwd": str(workspace),
            },
        )
        assert isinstance(codex_stop, dict)
        assert codex_stop.get("decision") != "block"

        # 11. Exercise DSH BridgeClient-compatible `-B -X utf8 -m src.harness.dsh_bridge`.
        dsh_env = dict(clean_env)
        dsh_env["TOKENGUARD_USER_PLUGIN"] = "1"
        dsh_env["TOKENGUARD_STATE_DIR"] = str(state_dir)
        dsh_env["TOKENGUARD_CONFIG_PATH"] = str(state_dir / "plugin_config.json")
        dsh_frame = json.dumps(
            {
                "v": 2,
                "epoch": 1,
                "request_id": "r-1",
                "seq": 1,
                "event_id": "dsh-bin-e2e-1",
                "scope": {
                    "session": "binary-e2e-dsh-001",
                    "run": "binary-e2e-run",
                    "actor": "main",
                },
                "event": {
                    "kind": "tool",
                    "name": "tools/pre-execute",
                    "call_id": "dsh-call-1",
                    "tool_name": "read",
                    "tool_input": {"path": str(sample_file)},
                    "cwd": str(workspace),
                },
                "deadline_ms": 4000,
            }
        )
        dsh_proc = _run_bin(
            binary_exe,
            ["-B", "-X", "utf8", "-m", "src.harness.dsh_bridge"],
            env=dsh_env,
            cwd=bundle_root,
            stdin_text=dsh_frame + "\n",
        )
        assert dsh_proc.returncode == 0, (
            f"dsh_bridge compat dispatch failed (rc={dsh_proc.returncode}): {dsh_proc.stderr}"
        )
        dsh_reply = json.loads(dsh_proc.stdout.strip().splitlines()[0])
        assert dsh_reply["ok"] is True and dsh_reply["request_id"] == "r-1"

        # 11b. Live runtime check of minified `dsh-plugin/index.mjs` via Node:
        #      imports the bundle, validates `clientOptionsFromEnv()` (including
        #      bundled `repoRoot()` fallback), invokes `apply(ctx)`, spawns the
        #      frozen binary through `BridgeClient`, and verifies a real
        #      `tools/pre-execute` round-trip through the live daemon.
        node_dsh_runtime_ok = False
        if node_bin:
            node_driver = (
                "import { pathToFileURL } from 'node:url';\n"
                "import { resolve } from 'node:path';\n"
                "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
                "const fallbackOpts = mod.clientOptionsFromEnv({ RQ4_PYTHON_BIN: process.argv[4] });\n"
                "if (resolve(fallbackOpts.root) !== resolve(process.argv[5])) {\n"
                "  throw new Error('bundled repoRoot() mismatch: ' + fallbackOpts.root + ' vs ' + process.argv[5]);\n"
                "}\n"
                "const handlers = new Map();\n"
                "const disposers = [];\n"
                "const ctx = {\n"
                "  on(name, fn) { handlers.set(name, fn); return { dispose() {} }; },\n"
                "  effect(fn) { const d = fn(); if (typeof d === 'function') disposers.push(d); },\n"
                "};\n"
                "mod.apply(ctx);\n"
                "try {\n"
                "  const pre = handlers.get('tools/pre-execute');\n"
                "  if (typeof pre !== 'function') throw new Error('missing tools/pre-execute handler');\n"
                "  const decision = await pre(\n"
                "    {\n"
                "      sessionID: 'binary-e2e-dsh-node-001',\n"
                "      runID: 'binary-e2e-run',\n"
                "      turnID: 't1',\n"
                "      callId: 'dsh-node-call-1',\n"
                "      name: 'read',\n"
                "      arguments: { path: process.argv[2] },\n"
                "      cwd: process.argv[3],\n"
                "    },\n"
                "    async () => ({ kind: 'allow' })\n"
                "  );\n"
                "  if (!decision || decision.kind !== 'allow') {\n"
                "    throw new Error('unexpected decision: ' + JSON.stringify(decision));\n"
                "  }\n"
                "  console.log(JSON.stringify({ ok: true, decision, fallbackRoot: fallbackOpts.root }));\n"
                "} finally {\n"
                "  for (const d of disposers) { await d(); }\n"
                "}\n"
            )
            node_run = subprocess.run(
                [
                    node_bin,
                    "--input-type=module",
                    "-e",
                    node_driver,
                    str(dsh_mjs),
                    str(sample_file),
                    str(workspace),
                    str(binary_exe),
                    str(bundle_root),
                ],
                cwd=str(bundle_root),
                env=dsh_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            assert node_run.returncode == 0, (
                f"Live Node execution of dsh-plugin/index.mjs failed:\n"
                f"STDOUT:\n{node_run.stdout}\nSTDERR:\n{node_run.stderr}"
            )
            node_out = json.loads(node_run.stdout.strip().splitlines()[-1])
            assert node_out.get("ok") is True
            node_dsh_runtime_ok = True

        # 12. Verify savings, set-mode, report, status --pill, fail_open == 0,
        #     stop, and lossless uninstall.
        sav_proc = _run_bin(
            binary_exe,
            ["savings", "--state-dir", str(state_dir), "--json"],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert sav_proc.returncode == 0, sav_proc.stderr
        sav_out = json.loads(sav_proc.stdout)
        assert sav_out["blocks"] >= 3, f"Expected >=3 blocks (Claude+Codex), got: {sav_out}"

        for mode_target in ("observe", "active"):
            mode_proc = _run_bin(
                binary_exe,
                ["set-mode", mode_target, "--state-dir", str(state_dir), "--json"],
                env=clean_env,
                cwd=tmp_dir,
            )
            assert mode_proc.returncode == 0, mode_proc.stderr
            assert json.loads(mode_proc.stdout)["mode"] == mode_target

        rep_proc = _run_bin(
            binary_exe,
            ["report", "--session", sess_id, "--state-dir", str(state_dir), "--json"],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert rep_proc.returncode == 0, f"report failed: {rep_proc.stderr}"
        assert json.loads(rep_proc.stdout)["ok"] is True

        fail_open_file = state_dir / "fail_open.log"
        if fail_open_file.is_file():
            fail_lines = [
                ln
                for ln in fail_open_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert not fail_lines, f"Unexpected fail_open lines: {fail_lines}"

        pill_proc = _run_bin(
            binary_exe,
            ["status", "--pill", "--state-dir", str(state_dir)],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert pill_proc.returncode == 0 and pill_proc.stdout.strip().startswith("TG:")

        stop_proc = _run_bin(
            binary_exe,
            ["stop", "--state-dir", str(state_dir), "--json"],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert stop_proc.returncode == 0 and json.loads(stop_proc.stdout)["ok"] is True

        uninst_proc = _run_bin(
            binary_exe,
            [
                "uninstall",
                "--state-dir",
                str(state_dir),
                "--hosts",
                "claude,codex,dsh",
                "--claude-settings",
                str(claude_settings),
                "--codex-home",
                str(codex_dir),
                "--dsh-home",
                str(dsh_dir),
                "--json",
            ],
            env=clean_env,
            cwd=tmp_dir,
        )
        assert uninst_proc.returncode == 0 and json.loads(uninst_proc.stdout)["ok"] is True

        # Pre-existing user entries preserved; TokenGuard entries completely removed.
        c_txt = claude_settings.read_text(encoding="utf-8")
        assert "user-claude" in c_txt and "_hook" not in c_txt
        x_txt = codex_hooks.read_text(encoding="utf-8")
        assert "user-codex" in x_txt and "_hook" not in x_txt
        assert "user_marker" in codex_config.read_text(encoding="utf-8")
        d_txt = dsh_patch.read_text(encoding="utf-8")
        assert "user-plugin" in d_txt and "dsh-plugin/index.mjs" not in d_txt

        # 13. Exercise real one-command installer + --uninstall in a fresh isolated HOME.
        inst_home = tmp_dir / "installer_home"
        inst_state = tmp_dir / "installer_state"
        inst_home.mkdir(parents=True, exist_ok=True)
        inst_env = dict(clean_env)
        inst_env["HOME"] = str(inst_home)
        inst_env["USERPROFILE"] = str(inst_home)
        inst_env["CODEX_HOME"] = str(inst_home / ".codex")
        inst_env["DSH_HOME"] = str(inst_home / ".dsh")
        installer_live_ok = False
        try:
            if os.name != "nt":
                # Keep minimal PATH to prove install.sh works with zero Python 3.11+ on PATH.
                inst_env["PATH"] = "/usr/bin:/bin"
                run_inst = subprocess.run(
                    [
                        "sh",
                        str(bundle_root / "install.sh"),
                        "--hosts",
                        "claude,codex,dsh",
                        "--no-trust-codex-hooks",
                        "--local-only",
                        "--state-dir",
                        str(inst_state),
                    ],
                    cwd=str(bundle_root),
                    env=inst_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=60,
                    check=False,
                )
                assert run_inst.returncode == 0, (
                    f"Real install.sh failed:\nSTDOUT:\n{run_inst.stdout}\nSTDERR:\n{run_inst.stderr}"
                )
                run_uninst = subprocess.run(
                    [
                        "sh",
                        str(bundle_root / "install.sh"),
                        "--uninstall",
                        "--state-dir",
                        str(inst_state),
                    ],
                    cwd=str(bundle_root),
                    env=inst_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                    check=False,
                )
                assert run_uninst.returncode == 0, (
                    f"Real install.sh --uninstall failed:\n{run_uninst.stderr}"
                )
                installer_live_ok = True
            else:
                ps_exe = shutil.which("pwsh") or shutil.which("powershell")
                if ps_exe:
                    run_inst = subprocess.run(
                        [
                            ps_exe,
                            "-NoProfile",
                            "-ExecutionPolicy",
                            "Bypass",
                            "-File",
                            str(bundle_root / "install.ps1"),
                            "--hosts",
                            "claude,codex,dsh",
                            "--no-trust-codex-hooks",
                            "--local-only",
                            "--state-dir",
                            str(inst_state),
                        ],
                        cwd=str(bundle_root),
                        env=inst_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        timeout=90,
                        check=False,
                    )
                    assert run_inst.returncode == 0, (
                        f"Real install.ps1 failed:\nSTDOUT:\n{run_inst.stdout}\nSTDERR:\n{run_inst.stderr}"
                    )
                    run_uninst = subprocess.run(
                        [
                            ps_exe,
                            "-NoProfile",
                            "-ExecutionPolicy",
                            "Bypass",
                            "-File",
                            str(bundle_root / "install.ps1"),
                            "--uninstall",
                            "--state-dir",
                            str(inst_state),
                        ],
                        cwd=str(bundle_root),
                        env=inst_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        timeout=45,
                        check=False,
                    )
                    assert run_uninst.returncode == 0, (
                        f"Real install.ps1 --uninstall failed:\n{run_uninst.stderr}"
                    )
                    installer_live_ok = True
        finally:
            try:
                _run_bin(
                    binary_exe,
                    ["stop", "--state-dir", str(inst_state), "--json"],
                    env=inst_env,
                    cwd=tmp_dir,
                    timeout=10.0,
                )
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

        return {
            "verified": True,
            "distribution_mode": "binary-sourceless",
            "bundle_root": bundle_root.name,
            "sourceless_audit": audit,
            "required_assets_ok": True,
            "certifi_ca_bundled": True,
            "path_leaks_zero": True,
            "zip_verified": zip_verified,
            "sha256_files_verified": len(listed),
            "node_dsh_syntax_checked": node_syntax_ok,
            "node_dsh_runtime_ok": node_dsh_runtime_ok,
            "zero_secret_default": True,
            "stale_config_upgrade_ok": True,
            "doctor_all_ok": True,
            "git_bash_claude_pre_tool_use_verified": git_bash is not None,
            "multiturn_blocks_verified": sav_out["blocks"],
            "codex_multiturn_e2_ok": True,
            "dsh_bridge_compat_ok": True,
            "installer_live_e2e_ok": installer_live_ok,
            "lossless_uninstall_ok": True,
        }
    finally:
        if binary_exe is not None and daemon_state_dir is not None and clean_env is not None:
            try:
                _run_bin(
                    binary_exe,
                    ["stop", "--state-dir", str(daemon_state_dir), "--json"],
                    env=clean_env,
                    cwd=tmp_dir,
                    timeout=10.0,
                )
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify TokenGuard sourceless binary release package."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory for release archives (default: dist/).",
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=f"Package version string (default: {DEFAULT_VERSION}).",
    )
    parser.add_argument(
        "--platform",
        choices=SUPPORTED_PLATFORMS,
        default=None,
        help="Target release platform label (default: current OS).",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python 3.11+ interpreter with PyInstaller and runtime dependencies.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Extract and run full sourceless 3-host E2E verification.",
    )
    args = parser.parse_args(argv)

    built = build_binary_package(
        REPO_ROOT,
        args.out_dir,
        version=args.version,
        target_platform=args.platform,
        python_exe=args.python,
    )
    report: dict[str, Any] = {"build": built}
    if args.verify:
        report["verify"] = verify_binary_package(
            Path(built["tar_gz"]) if built["tar_gz"] else None,
            Path(built["zip"]) if built["zip"] else None,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
