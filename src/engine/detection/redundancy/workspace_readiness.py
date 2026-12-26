"""Read-only Node project dependency readiness (V28).

Answers one question for online reminder gating: are the Node dependencies a
workspace needs already installed, missing but installable, or unknown?  Never
runs a subprocess, never writes to disk and never touches the network; it only
inspects files and consults an injected ``which`` lookup.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

Status = Literal["ready", "missing", "unknown"]

_SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
        "target",
        "__pycache__",
        ".next",
        ".nuxt",
        ".cache",
        ".turbo",
        "coverage",
    }
)

_LOCKFILES = {
    "pnpm-lock.yaml": "pnpm",
    "yarn.lock": "yarn",
    "bun.lockb": "bun",
    "bun.lock": "bun",
    "package-lock.json": "npm",
    "npm-shrinkwrap.json": "npm",
}

_PACKAGE_MANAGERS = ("pnpm", "yarn", "bun", "npm")

_INSTALL_RE = re.compile(
    r"\bnpm\s+(?:install|i|ci)\b"
    r"|\bpnpm\s+(?:install|i|add)\b"
    r"|\bbun\s+(?:install|i|add)\b"
    r"|\byarn\s+(?:install|add)\b"
    r"|\byarn(?:\s+--[\w-]+(?:=[^\s;|&]+)?)*(?=\s*(?:$|[;|&]))",
    re.IGNORECASE,
)

_STILL_RUNNING_RE = re.compile(
    r"still running after \d+\s*ms|moved to background job",
    re.IGNORECASE,
)
_TIMED_OUT_RE = re.compile(r"timed?\s*out", re.IGNORECASE)
_BG_JOB_ID_RE = re.compile(
    r"moved to background job\s+([^\s\]\)]+)", re.IGNORECASE
)
_JOB_STATUS_LINE_RE = re.compile(
    r"^\s*\[?\s*status\s*[:=]\s*"
    r"(running|completed|exited|finished|failed|error|killed|terminated)\b",
    re.IGNORECASE,
)
_JOB_EXIT_CODE_LINE_RE = re.compile(
    r"^\s*\[?\s*exit\s+code\s*[:=]\s*(\d+)\b", re.IGNORECASE
)


def is_node_install_command(command: str) -> bool:
    return bool(_INSTALL_RE.search(command or ""))


def parse_job_output_status(
    result: str,
) -> Literal["running", "failed", "completed", "unknown"]:
    text = result or ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "unknown"
    considered = lines[:2] + lines[-3:]
    status: str | None = None
    exit_code: int | None = None
    for line in considered:
        match = _JOB_STATUS_LINE_RE.match(line)
        if match:
            status = match.group(1).lower()
            inline_code = re.search(r"exit\s+code\s*[:=]\s*(\d+)", line, re.IGNORECASE)
            if inline_code:
                exit_code = int(inline_code.group(1))
            continue
        match = _JOB_EXIT_CODE_LINE_RE.match(line)
        if match:
            exit_code = int(match.group(1))
    if status == "running":
        return "running"
    if status in ("failed", "error", "killed", "terminated"):
        return "failed"
    if exit_code is not None and exit_code > 0:
        return "failed"
    if status in ("completed", "finished"):
        return "completed"
    if exit_code == 0:
        return "completed"
    if status == "exited":
        if exit_code is not None:
            return "failed" if exit_code != 0 else "completed"
        return "unknown"
    return "unknown"


@dataclass(frozen=True)
class WorkspaceReadiness:
    status: Status
    installable_deps: bool
    missing_reason: str = ""
    manifests: tuple[str, ...] = ()
    package_manager: str = ""
    install_cmd: str = ""
    install_failed: bool = False
    install_fail_reason: str = ""


def _has_nonempty_node_modules(
    nm_dir: Path,
) -> Literal["yes", "no", "unknown", "error"]:
    try:
        if not nm_dir.exists() or not nm_dir.is_dir():
            return "no"
        entries = os.listdir(nm_dir)
    except OSError:
        return "error"
    saw_non_dot_entry = False
    for entry in entries:
        if entry.startswith("."):
            continue
        saw_non_dot_entry = True
        item = nm_dir / entry
        if not entry.startswith("@"):
            try:
                if item.is_dir() and (item / "package.json").is_file():
                    return "yes"
            except OSError:
                return "error"
        else:
            try:
                if item.is_dir():
                    for sub in os.listdir(item):
                        sub_item = item / sub
                        if (
                            sub_item.is_dir()
                            and (sub_item / "package.json").is_file()
                        ):
                            return "yes"
            except OSError:
                return "error"
    if saw_non_dot_entry:
        return "unknown"
    return "no"


class WorkspaceReadinessTracker:
    def __init__(
        self,
        *,
        max_depth: int = 3,
        which: Callable[[str], str | None] | None = None,
    ) -> None:
        self._max_depth = max(0, int(max_depth))
        self._which = which if which is not None else shutil.which
        self._root: Path | None = None
        self._scanned: bool = False
        self._scan_error: bool = False
        self._manifests: tuple[Path, ...] = ()
        self._install_failed: bool = False
        self._install_fail_reason: str = ""
        self._pending_install_jobs: set[str] = set()
        self._state: WorkspaceReadiness = WorkspaceReadiness(
            status="unknown",
            installable_deps=False,
            missing_reason="no_root",
        )

    @property
    def root(self) -> Path | None:
        return self._root

    @property
    def state(self) -> WorkspaceReadiness:
        return self._state

    def set_root(self, cwd: str | None) -> None:
        if self._root is not None:
            return
        if not cwd:
            return
        try:
            if not os.path.isdir(cwd):
                return
            root = Path(cwd)
        except OSError:
            return
        self._root = root
        self._scan_manifests()
        self._scanned = True
        self._state = self._evaluate()

    def reset_request(self) -> None:
        self._install_failed = False
        self._install_fail_reason = ""
        self._pending_install_jobs.clear()
        if self._scanned:
            self._state = self._evaluate()

    def observe_shell_result(
        self, command: str, *, success: bool, result: str = ""
    ) -> bool:
        if not is_node_install_command(command):
            return False
        text = result or ""
        if _STILL_RUNNING_RE.search(text):
            match = _BG_JOB_ID_RE.search(text)
            if match:
                self._pending_install_jobs.add(match.group(1))
            return True
        timed_out = bool(_TIMED_OUT_RE.search(text))
        if not success or timed_out:
            self._install_failed = True
            self._install_fail_reason = "install_timed_out" if timed_out else "install_failed"
            self._state = self._evaluate()
            return True
        self._install_failed = False
        self._install_fail_reason = ""
        self._state = self._evaluate()
        return True

    def observe_job_result(
        self, job_id: str | None, *, success: bool, result: str = ""
    ) -> bool:
        if not job_id or job_id not in self._pending_install_jobs:
            return False
        text = result or ""
        job_status = parse_job_output_status(text)
        if job_status == "running":
            return True
        if not success or job_status == "failed" or _TIMED_OUT_RE.search(text):
            self._pending_install_jobs.discard(job_id)
            self._install_failed = True
            self._install_fail_reason = "install_job_failed"
            self._state = self._evaluate()
            return True
        if job_status == "completed":
            self._pending_install_jobs.discard(job_id)
            self._install_failed = False
            self._install_fail_reason = ""
            self._state = self._evaluate()
            return True
        return True

    # -- scanning / evaluation ---------------------------------------------

    def _scan_manifests(self) -> None:
        root = self._root
        if root is None:
            return

        def _onerror(_exc: OSError) -> None:
            self._scan_error = True

        found: list[Path] = []
        try:
            for dirpath, dirnames, filenames in os.walk(
                root, followlinks=False, onerror=_onerror
            ):
                dir_path = Path(dirpath)
                try:
                    depth = len(dir_path.relative_to(root).parts)
                except ValueError:
                    depth = 0
                if "package.json" in filenames:
                    candidate = dir_path / "package.json"
                    try:
                        if not os.path.islink(candidate):
                            found.append(candidate)
                    except OSError:
                        self._scan_error = True
                kept: list[str] = []
                for name in dirnames:
                    if name in _SKIP_DIRS:
                        continue
                    full = os.path.join(dirpath, name)
                    try:
                        if os.path.islink(full):
                            continue
                    except OSError:
                        self._scan_error = True
                        continue
                    if depth + 1 > self._max_depth:
                        continue
                    kept.append(name)
                dirnames[:] = kept
        except OSError:
            self._scan_error = True

        self._manifests = tuple(
            sorted(
                found,
                key=lambda p: (
                    len(p.relative_to(root).parts),
                    p.relative_to(root).as_posix(),
                ),
            )
        )

    def _evaluate(self) -> WorkspaceReadiness:
        root = self._root
        if root is None or not self._scanned:
            return WorkspaceReadiness(
                status="unknown",
                installable_deps=False,
                missing_reason="no_root",
            )
        if self._scan_error:
            return WorkspaceReadiness(
                status="unknown",
                installable_deps=False,
                missing_reason="io_error",
            )
        rel_manifests = tuple(p.relative_to(root).as_posix() for p in self._manifests)
        if not self._manifests:
            return WorkspaceReadiness(
                status="ready",
                installable_deps=False,
                missing_reason="no_package_json",
                manifests=(),
            )

        parse_error = False
        root_pkg_data: dict | None = None
        candidates: list[tuple[Path, dict]] = []
        for pkg_path in self._manifests:
            try:
                raw = pkg_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                return WorkspaceReadiness(
                    status="unknown",
                    installable_deps=False,
                    missing_reason=(
                        "unparsed_package_json"
                        if isinstance(exc, UnicodeDecodeError)
                        else "io_error"
                    ),
                    manifests=rel_manifests,
                )
            try:
                data = json.loads(raw)
            except ValueError:
                parse_error = True
                continue
            if not isinstance(data, dict):
                parse_error = True
                continue
            if pkg_path == root / "package.json":
                root_pkg_data = data
            deps = data.get("dependencies")
            dev_deps = data.get("devDependencies")
            if (deps is not None and not isinstance(deps, dict)) or (
                dev_deps is not None and not isinstance(dev_deps, dict)
            ):
                parse_error = True
                continue
            has_deps = (isinstance(deps, dict) and len(deps) > 0) or (
                isinstance(dev_deps, dict) and len(dev_deps) > 0
            )
            if has_deps:
                candidates.append((pkg_path, data))

        if not candidates:
            if parse_error:
                return WorkspaceReadiness(
                    status="unknown",
                    installable_deps=False,
                    missing_reason="unparsed_package_json",
                    manifests=rel_manifests,
                )
            return WorkspaceReadiness(
                status="ready",
                installable_deps=False,
                missing_reason="no_deps_declared",
                manifests=rel_manifests,
            )

        missing_candidates: list[tuple[Path, dict]] = []
        for pkg_path, pkg_data in candidates:
            ready = False
            for pnp in (
                pkg_path.parent / ".pnp.cjs",
                pkg_path.parent / ".pnp.js",
                root / ".pnp.cjs",
                root / ".pnp.js",
            ):
                try:
                    if pnp.is_file():
                        ready = True
                        break
                except OSError:
                    continue
            if not ready:
                nm_unknown = False
                for nm_dir in (pkg_path.parent / "node_modules", root / "node_modules"):
                    result = _has_nonempty_node_modules(nm_dir)
                    if result == "error":
                        return WorkspaceReadiness(
                            status="unknown",
                            installable_deps=False,
                            missing_reason="io_error",
                            manifests=rel_manifests,
                        )
                    if result == "yes":
                        ready = True
                        break
                    if result == "unknown":
                        nm_unknown = True
                if not ready and nm_unknown:
                    return WorkspaceReadiness(
                        status="unknown",
                        installable_deps=False,
                        missing_reason="unverified_node_modules",
                        manifests=rel_manifests,
                    )
            if not ready:
                missing_candidates.append((pkg_path, pkg_data))

        if not missing_candidates:
            if parse_error:
                return WorkspaceReadiness(
                    status="unknown",
                    installable_deps=False,
                    missing_reason="unparsed_package_json",
                    manifests=rel_manifests,
                )
            return WorkspaceReadiness(
                status="ready",
                installable_deps=False,
                missing_reason="",
                manifests=rel_manifests,
            )

        pkg_path, pkg_data = missing_candidates[0]
        pm, failure = self._resolve_package_manager(
            pkg_path, pkg_data, root_pkg_data
        )
        if failure is not None:
            return WorkspaceReadiness(
                status="unknown",
                installable_deps=False,
                missing_reason=failure,
                manifests=rel_manifests,
            )
        if not self._which(pm):
            return WorkspaceReadiness(
                status="unknown",
                installable_deps=False,
                missing_reason="package_manager_unavailable",
                manifests=rel_manifests,
                package_manager=pm,
                install_cmd="",
            )
        install_cmd = f"{pm} install"
        return WorkspaceReadiness(
            status="missing",
            installable_deps=not self._install_failed and bool(install_cmd),
            missing_reason="missing_node_modules",
            manifests=rel_manifests,
            package_manager=pm,
            install_cmd=install_cmd,
            install_failed=self._install_failed,
            install_fail_reason=self._install_fail_reason,
        )

    def _resolve_package_manager(
        self,
        pkg_path: Path,
        pkg_data: dict,
        root_pkg_data: dict | None = None,
    ) -> tuple[str, str | None]:
        def _declared(value: object) -> tuple[str | None, str | None]:
            if isinstance(value, str) and value:
                for known in _PACKAGE_MANAGERS:
                    if value.startswith(known + "@") or value == known:
                        return known, None
                return "", "unsupported_package_manager"
            return None, None

        pm, failure = _declared(pkg_data.get("packageManager"))
        if pm is not None or failure is not None:
            return pm or "", failure
        if isinstance(root_pkg_data, dict) and pkg_path.parent != self._root:
            pm, failure = _declared(root_pkg_data.get("packageManager"))
            if pm is not None or failure is not None:
                return pm or "", failure
        assert self._root is not None
        for directory in (pkg_path.parent, self._root):
            found = set()
            for filename, manager in _LOCKFILES.items():
                try:
                    if (directory / filename).is_file():
                        found.add(manager)
                except OSError:
                    continue
            if len(found) > 1:
                return "", "ambiguous_lockfiles"
            if len(found) == 1:
                return next(iter(found)), None
        return "npm", None
