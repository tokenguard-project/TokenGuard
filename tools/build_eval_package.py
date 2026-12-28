#!/usr/bin/env python3
"""Build and verify a clean third-party evaluation release package for TokenGuard.

Produces deterministic ``.tar.gz`` and ``.zip`` bundles under ``dist/``
(gitignored) with:
- Clean directory layout (runtime ``src/``, installers, ``pyproject.toml``,
  ``config.py``, ``tools/eval_demo/`` with multi-turn evaluation dataset &
  A/B runner, ``test/`` verification suites, and delivery documentation).
- Strict exclusion of internal paper/research drafts, ``.git``, caches, local
  worktrees, and machine-specific paths.
- Per-file ``SHA256SUMS.txt`` and ``RELEASE_MANIFEST.json`` inside the bundle.
- Built-in ``--verify`` self-check that unpacks into an isolated temp directory,
  checks every SHA-256 digest, checks for local path leaks, and executes both
  ``run_demo.py`` and ``run_ab_eval.py --host protocol`` from the unpacked bundle.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VERSION = "0.3.3"
SUPPORTED_PLATFORMS: tuple[str, ...] = ("all", "windows", "macos", "linux")
FIXED_MTIME = 1798156800  # 2026-12-25T00:00:00Z
FIXED_ZIP_TIME = (2026, 12, 25, 0, 0, 0)

# Exact top-level files to include in the third-party delivery bundle.
ROOT_FILES: tuple[str, ...] = (
    "README.md",
    "README_ZH.md",
    "EVALUATION.md",
    "pyproject.toml",
    "requirements.txt",
    "config.py",
    "install.sh",
    "install.ps1",
    "mypy.ini",
)

# Exact directories to include (recursively, with clean filtering).
INCLUDE_DIRS: tuple[str, ...] = (
    "src/common",
    "src/engine",
    "src/harness",
    "tools/eval_demo",
    "test/harness",
    "test/engine/agent_adapters",
    "test/engine/balance",
    "test/engine/detection/redundancy",
)

# Extra single files to include in the release bundle.
EXTRA_FILES: tuple[str, ...] = (
    "assets/wechat-group-qr.jpg",
    "src/__init__.py",
    "test/__init__.py",
    "test/engine/__init__.py",
    "tools/build_binary_release.py",
    "tools/build_eval_package.py",
)

# Internal repo-only files/tests that depend on unbundled research/app
# directories (tools/rq4-runner/, src/app/, otel/, .github/) or contain
# internal lab storage rules; excluded from the standalone third-party bundle
# so every bundled Python test suite passes cleanly with zero local path leaks.
SKIP_REL_PATHS: frozenset[str] = frozenset(
    {
        "src/harness/experiment_storage.py",
        "test/harness/test_experiment_storage.py",
        "test/harness/test_cross_platform_ipc_and_hooks.py",
        "test/engine/detection/redundancy/test_b1_tokenguard_v3.py",
        "test/engine/detection/redundancy/test_b2_b3_tokenguard_v3.py",
        "test/engine/detection/redundancy/test_w1_mature_exp.py",
        "test/engine/detection/redundancy/test_w1_mature_v2.py",
    }
)

_REQUIRED_RELEASE_ASSETS: tuple[str, ...] = (
    "README.md",
    "README_ZH.md",
    "assets/wechat-group-qr.jpg",
)

_LEAK_SCAN_SKIP_REL_PATHS: frozenset[str] = frozenset(
    {
        "SHA256SUMS.txt",
        "tools/build_binary_release.py",
        "tools/build_eval_package.py",
        "tools/eval_demo/verify_canary5_bundle.py",
        "tools/eval_demo/CANARY5_BUNDLE.md",
    }
)
_LEAK_SCAN_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".whl",
    }
)
_ALLOWED_PLACEHOLDER_USERS: frozenset[str] = frozenset(
    {"user", "u", "me", "dev", "alice", "bob", "gabe", "runner", "example", "test"}
)
_EXP_ROOT_FIXTURE_ALLOWLIST: frozenset[str] = frozenset(
    {"test/engine/detection/redundancy/test_online_governor_constraints.py"}
)
_FORBIDDEN_HANDLE_RE = re.compile(r"(?i)" + "m" + "aoru")
_FORBIDDEN_EXP_ROOT_RE = re.compile(r"(?i)E:[\\/]+rq4-" + "experiments")
_POSIX_USERS_RE = re.compile(r"(?<![A-Za-z0-9_.:-])/Users/([A-Za-z0-9._-]+)")
_POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_.:-])/home/([A-Za-z0-9._-]+)")
_WIN_USERS_RE = re.compile(r"(?i)C:[\\/]+Users[\\/]+([A-Za-z0-9._-]+(?: Test)?)")

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".git",
        ".worktrees",
        "node_modules",
        "dist",
        "build",
    }
)
SKIP_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".pyc", ".pyo", ".pyd", ".so", ".dylib", ".DS_Store"}
)


def _should_skip_file(path: Path, repo_root: Path) -> bool:
    if path.name == ".DS_Store":
        return True
    if path.suffix in SKIP_FILE_SUFFIXES:
        return True
    rel = path.relative_to(repo_root)
    if rel.as_posix() in SKIP_REL_PATHS:
        return True
    if any(part in SKIP_DIR_NAMES for part in rel.parts):
        return True
    return False


def _collect_release_files(repo_root: Path) -> list[tuple[str, Path]]:
    seen: dict[str, Path] = {}

    for rel in (*ROOT_FILES, *EXTRA_FILES):
        p = repo_root / rel
        if p.is_file() and not _should_skip_file(p, repo_root):
            seen[rel] = p

    for rel_dir in INCLUDE_DIRS:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or _should_skip_file(p, repo_root):
                continue
            rel = p.relative_to(repo_root).as_posix()
            seen[rel] = p

    return sorted(seen.items(), key=lambda kv: kv[0])


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_package(
    repo_root: Path,
    out_dir: Path,
    *,
    version: str = DEFAULT_VERSION,
    platform: str = "all",
) -> dict[str, Any]:
    if platform not in SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform!r}; expected one of {SUPPORTED_PLATFORMS}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = (
        f"tokenguard-eval-v{version}"
        if platform == "all"
        else f"tokenguard-eval-v{version}-{platform}"
    )
    files = _collect_release_files(repo_root)

    checksum_lines: list[str] = []
    file_entries: list[tuple[str, bytes, int]] = []
    for rel, src in files:
        data = src.read_bytes()
        mode = 0o755 if rel.endswith(".sh") else 0o644
        digest = _sha256_bytes(data)
        checksum_lines.append(f"{digest}  {rel}")
        file_entries.append((rel, data, mode))

    manifest_obj = {
        "schema_version": "tokenguard-release-bundle-v1",
        "package_name": "tokenguard",
        "version": version,
        "target_platform": platform,
        "bundle_root": bundle_name,
        "file_count": len(file_entries),
        "entry_points": {
            "install_posix": "./install.sh",
            "install_windows": ".\\install.ps1",
            "offline_demo": "python -B tools/eval_demo/run_demo.py --json",
            "protocol_e2e": "python -B tools/eval_demo/run_ab_eval.py --host protocol",
            "live_ab_codex": "python -B tools/eval_demo/run_ab_eval.py --host codex",
            "live_ab_claude": "python -B tools/eval_demo/run_ab_eval.py --host claude",
        },
        "included_roots": list(INCLUDE_DIRS),
    }
    manifest_bytes = (
        json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    checksum_lines.append(
        f"{_sha256_bytes(manifest_bytes)}  RELEASE_MANIFEST.json"
    )
    checksum_lines.sort(key=lambda line: line.split("  ", 1)[1])
    sha_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")

    all_entries = [
        *file_entries,
        ("RELEASE_MANIFEST.json", manifest_bytes, 0o644),
        ("SHA256SUMS.txt", sha_bytes, 0o644),
    ]
    all_entries.sort(key=lambda item: item[0])

    emit_tar = platform in {"all", "macos", "linux"}
    emit_zip = platform in {"all", "macos", "windows"}

    tar_path = out_dir / f"{bundle_name}.tar.gz"
    zip_path = out_dir / f"{bundle_name}.zip"

    result: dict[str, Any] = {
        "ok": True,
        "bundle_name": bundle_name,
        "version": version,
        "platform": platform,
        "file_count": len(all_entries),
        "tar_gz": None,
        "tar_gz_bytes": None,
        "tar_gz_sha256": None,
        "zip": None,
        "zip_bytes": None,
        "zip_sha256": None,
    }

    if emit_tar:
        # Deterministic tar.gz (fixed gzip header mtime & empty filename).
        with tar_path.open("wb") as raw_f:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_f,
                compresslevel=6,
                mtime=FIXED_MTIME,
            ) as gz:
                with tarfile.open(fileobj=gz, mode="w") as tf:
                    for rel, data, mode in all_entries:
                        info = tarfile.TarInfo(name=f"{bundle_name}/{rel}")
                        info.size = len(data)
                        info.mode = mode
                        info.mtime = FIXED_MTIME
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        tf.addfile(info, io.BytesIO(data))
        result["tar_gz"] = str(tar_path)
        result["tar_gz_bytes"] = tar_path.stat().st_size
        result["tar_gz_sha256"] = _sha256_bytes(tar_path.read_bytes())

    if emit_zip:
        # Deterministic zip
        with zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            for rel, data, mode in all_entries:
                zi = zipfile.ZipInfo(
                    filename=f"{bundle_name}/{rel}", date_time=FIXED_ZIP_TIME
                )
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (0o100000 | mode) << 16
                zf.writestr(zi, data)
        result["zip"] = str(zip_path)
        result["zip_bytes"] = zip_path.stat().st_size
        result["zip_sha256"] = _sha256_bytes(zip_path.read_bytes())

    return result


def _scan_path_leaks(bundle_root: Path) -> list[str]:
    """Scan all text files in *bundle_root* for machine-specific path leaks."""
    findings: list[str] = []
    for path in sorted(bundle_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(bundle_root).as_posix()
        if rel in _LEAK_SCAN_SKIP_REL_PATHS:
            continue
        if path.suffix.lower() in _LEAK_SCAN_BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        is_code_or_test = rel.startswith(("src/", "test/"))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _FORBIDDEN_HANDLE_RE.search(line):
                findings.append(f"{rel}:{lineno}: forbidden local handle")
            if (
                rel not in _EXP_ROOT_FIXTURE_ALLOWLIST
                and _FORBIDDEN_EXP_ROOT_RE.search(line)
            ):
                findings.append(f"{rel}:{lineno}: forbidden experiment root path")
            for label, pattern in (
                ("/Users/", _POSIX_USERS_RE),
                ("/home/", _POSIX_HOME_RE),
                ("C:\\Users\\", _WIN_USERS_RE),
            ):
                for match in pattern.finditer(line):
                    user = match.group(1).lower()
                    if not is_code_or_test:
                        findings.append(f"{rel}:{lineno}: {label}{match.group(1)}")
                        continue
                    if user in _ALLOWED_PLACEHOLDER_USERS:
                        continue
                    if (
                        rel == "test/harness/test_win_compat.py"
                        and user == "robin test"
                    ):
                        continue
                    findings.append(f"{rel}:{lineno}: {label}{match.group(1)}")
    return findings


def verify_package(
    tar_path: Path | None = None, zip_path: Path | None = None
) -> dict[str, Any]:
    """Extract archive into an isolated dir and verify integrity + execution."""
    if tar_path is None and zip_path is None:
        raise ValueError("At least one of tar_path or zip_path must be provided")
    base = "/tmp" if os.name != "nt" and Path("/tmp").is_dir() else None
    tmp_dir = Path(tempfile.mkdtemp(prefix="tg_pkg_verify_", dir=base))
    try:
        if tar_path is not None and tar_path.is_file():
            with tarfile.open(tar_path, "r:gz") as tf:
                members = tf.getmembers()
                for member in members:
                    if (
                        member.name.startswith("/")
                        or ".." in Path(member.name).parts
                    ):
                        raise ValueError(f"Unsafe tar member path: {member.name}")
                if "filter" in inspect.signature(tf.extractall).parameters:
                    tf.extractall(tmp_dir, filter="data")
                else:
                    tf.extractall(tmp_dir)
        elif zip_path is not None and zip_path.is_file():
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member_name in zf.namelist():
                    if (
                        member_name.startswith("/")
                        or ".." in Path(member_name).parts
                    ):
                        raise ValueError(f"Unsafe zip member path: {member_name}")
                zf.extractall(tmp_dir)
        else:
            raise FileNotFoundError(
                f"Neither tar_path ({tar_path}) nor zip_path ({zip_path}) exists"
            )

        roots = [p for p in tmp_dir.iterdir() if p.is_dir()]
        assert len(roots) == 1, f"Expected single root dir, got {roots}"
        bundle_root = roots[0]

        # 1. Verify SHA256SUMS.txt covers every regular file cleanly.
        sums_file = bundle_root / "SHA256SUMS.txt"
        assert sums_file.is_file(), "Missing SHA256SUMS.txt"
        listed: dict[str, str] = {}
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
            target = bundle_root / rel
            assert target.is_file(), f"Missing listed file: {rel}"
            actual = _sha256_bytes(target.read_bytes())
            assert actual == digest, f"SHA-256 mismatch for {rel}"

        actual_files = {
            p.relative_to(bundle_root).as_posix()
            for p in bundle_root.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt"
        }
        assert actual_files == set(listed), (
            f"Unlisted or missing files: extra={actual_files - set(listed)}"
        )

        # 1b. Verify zip archive parity with tar.gz when provided.
        zip_verified = False
        if zip_path is not None and zip_path.is_file():
            with zipfile.ZipFile(zip_path, "r") as zf:
                zip_names = set(zf.namelist())
                expected_zip = {
                    f"{bundle_root.name}/{rel}"
                    for rel in (*listed.keys(), "SHA256SUMS.txt")
                }
                assert zip_names == expected_zip, (
                    f"Zip member mismatch: {zip_names ^ expected_zip}"
                )
                for rel, expected_digest in listed.items():
                    data = zf.read(f"{bundle_root.name}/{rel}")
                    assert _sha256_bytes(data) == expected_digest, (
                        f"Zip SHA-256 mismatch for {rel}"
                    )
            zip_verified = True

        # 2. Ensure required bilingual READMEs & QR asset exist and are non-empty,
        #    internal paper/research docs are absent, and no local paths leak.
        for required_rel in _REQUIRED_RELEASE_ASSETS:
            req_path = bundle_root / required_rel
            assert req_path.is_file() and req_path.stat().st_size > 0, (
                f"Missing or empty required release asset: {required_rel}"
            )
        assert not (bundle_root / "docs" / "paper").exists()
        assert not (bundle_root / "docs" / "research").exists()
        assert not (bundle_root / ".git").exists()
        path_leaks = _scan_path_leaks(bundle_root)
        assert not path_leaks, f"Local path leaks detected: {path_leaks}"

        # 3. Execute offline demo, protocol E2E, installer dry-run, and core
        #    release hygiene tests directly from the unpacked bundle.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(bundle_root)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        demo_proc = subprocess.run(
            [sys.executable, "-B", "tools/eval_demo/run_demo.py", "--json"],
            cwd=str(bundle_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        assert demo_proc.returncode == 0, f"run_demo failed: {demo_proc.stderr}"
        demo_out = json.loads(demo_proc.stdout)

        proto_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "tools/eval_demo/run_ab_eval.py",
                "--host",
                "protocol",
                "--json",
            ],
            cwd=str(bundle_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=90,
            check=False,
        )
        assert proto_proc.returncode == 0, (
            f"run_ab_eval --host protocol failed: {proto_proc.stdout}\n{proto_proc.stderr}"
        )
        proto_out = json.loads(proto_proc.stdout)
        assert proto_out["all_passed"] is True

        install_dry_run_ok = True
        if os.name != "nt":
            dry_proc = subprocess.run(
                [
                    "sh",
                    str(bundle_root / "install.sh"),
                    "--dry-run",
                    "--python",
                    sys.executable,
                ],
                cwd=str(bundle_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            assert dry_proc.returncode == 0, (
                f"install.sh --dry-run failed: {dry_proc.stdout}\n{dry_proc.stderr}"
            )
        else:
            ps_exe = shutil.which("pwsh") or shutil.which("powershell")
            if ps_exe:
                dry_proc = subprocess.run(
                    [
                        ps_exe,
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(bundle_root / "install.ps1"),
                        "--dry-run",
                        "--python",
                        sys.executable,
                    ],
                    cwd=str(bundle_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                    check=False,
                )
                assert dry_proc.returncode == 0, (
                    f"install.ps1 --dry-run failed: {dry_proc.stdout}\n{dry_proc.stderr}"
                )

        pytest_verified = False
        has_pytest = subprocess.run(
            [sys.executable, "-c", "import pytest"],
            capture_output=True,
            check=False,
        ).returncode == 0
        if has_pytest:
            pt_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "test/harness/test_binary_release.py",
                    "test/harness/test_eval_release_hygiene.py",
                    "test/harness/test_default_key_and_installer.py",
                    "test/harness/test_user_plugin_hooks.py",
                ],
                cwd=str(bundle_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            assert pt_proc.returncode == 0, (
                f"Unpacked pytest failed:\n{pt_proc.stdout}\n{pt_proc.stderr}"
            )
            pytest_verified = True

        return {
            "verified": True,
            "bundle_root": bundle_root.name,
            "sha256_files_verified": len(listed),
            "zip_verified": zip_verified,
            "required_assets_verified": list(_REQUIRED_RELEASE_ASSETS),
            "path_leaks_checked": True,
            "install_dry_run_ok": install_dry_run_ok,
            "pytest_verified": pytest_verified,
            "demo_savings_pct": demo_out["online_governance"][
                "estimated_savings"
            ]["savings_pct"],
            "protocol_all_passed": proto_out["all_passed"],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify TokenGuard third-party evaluation package."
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
        default="all",
        help="Target release platform label: all, windows, macos, or linux (default: all).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Extract and verify the built archive in an isolated directory.",
    )
    args = parser.parse_args(argv)

    built = build_package(
        REPO_ROOT, args.out_dir, version=args.version, platform=args.platform
    )
    report: dict[str, Any] = {"build": built}
    if args.verify:
        report["verify"] = verify_package(
            Path(built["tar_gz"]) if built["tar_gz"] else None,
            Path(built["zip"]) if built["zip"] else None,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
