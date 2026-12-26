"""Read-only pinned four-harness environment auditor reusing shared version probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
    LOCKED_HARNESS_VERSIONS,
    canonical_harness_name,
)
from src.harness import harness_version_probe
from src.harness.experiment_storage import DEFAULT_EXPERIMENT_ROOT
from src.harness.harness_version_probe import (
    HarnessVersionProbeError,
    probe_harness_version,
)

DEFAULT_PINNED_ROOT: Final[Path] = DEFAULT_EXPERIMENT_ROOT / "pinned-harnesses"
DEFAULT_AUDIT_OUT: Final[Path] = DEFAULT_EXPERIMENT_ROOT / "probe" / "pinned_env_audit.json"
DEFAULT_NODE_PATH: Final[Path] = Path(r"D:\node.exe")

PINNED_MANIFEST: Final[dict[str, dict[str, Any]]] = {
    "claude": {
        "locked_version": "2.1.335.0",
        "size": 422_021_280,
        "sha256": EXPERIMENT_LOCKED_BINARY_SHA256["claude"],
        "relative_entry": r"claude-2.1.335.0\claude.exe",
        "expected_stdout": "2.1.335 (Claude Code)",
    },
    "codex": {
        "locked_version": "0.160.0",
        "size": 326_872_368,
        "sha256": EXPERIMENT_LOCKED_BINARY_SHA256["codex"],
        "relative_entry": r"codex-0.160.0\codex.exe",
        "expected_stdout": "codex-cli 0.160.0",
        "source_commit": "a956835d020762cb2b570053af06f643a11c0ecc",
    },
    "opencode": {
        "locked_version": "2.1.2",
        "size": 218_989_960,
        "sha256": EXPERIMENT_LOCKED_BINARY_SHA256["opencode"],
        "relative_entry": r"opencode-2.1.2\opencode.exe",
        "expected_stdout": "opencode v2.1.2",
        "source_commit": "a517687fde98a7329ada3ae644a01a9fc6c4e99e",
    },
    "dsh": {
        "locked_version": "0.2.3-alpha.3",
        "size": 1_182,
        "sha256": EXPERIMENT_LOCKED_BINARY_SHA256["dsh"],
        "relative_entry": r"dsh-0.2.3-alpha.3\node_modules\@deepseek-ai\dsh\lib\bin.js",
        "expected_stdout": "0.2.3-alpha.3",
        "node_path": r"D:\node.exe",
        "node_sha256": "63c259c81e5d472b5f11c8d506070130cb04a1ecf84b80377a34ed6ec9048088",
        "lockfile_relative": r"dsh-0.2.3-alpha.3\package-lock.json",
        "lockfile_sha256": "839b611b2a1d6676763b9842bf0f32c878c38f56adf3d4fb88d48aec125b8920",
        "dsh_tarball_integrity": "sha512-oyhEaAD52NzCU+rCW8yTTKnMh8K1OaG0y6CEf3pY9HWslwwlnCnDkstk2WmeIi51ByTZOoROQdUBrV4VRcAttg==",
        "dsh_tools_tarball_integrity": "sha512-ei+dXtSQJBgA4A0w9x7apn5YV96zEdaFxly8YdFjnEgWZNrBpUYKrCexIcpJVq5PUUMXBD3eoGPjyEaNl62RRg==",
        "source_commit": "841f76d3c51966375ebed9b25512ebce4ac02079",
    },
}

_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {"config.py", "auth.json", "opencode.db", ".env"}
)


class SensitivePathAccessError(PermissionError):
    """Raised if an audit caller attempts to inspect a restricted secret/config path."""


@dataclass(frozen=True)
class BinaryAuditRecord:
    """Audit outcome for one pinned harness binary or Node entrypoint."""

    host: str
    entry_path: str
    status: str
    expected_version: str
    observed_version: str | None
    expected_sha256: str
    observed_sha256: str | None
    observed_size: int | None
    detail: str


def _guard_non_sensitive_path(path: Path) -> None:
    name_low = path.name.lower()
    if name_low in _FORBIDDEN_NAMES or ("key" in name_low and name_low.endswith(".txt")):
        raise SensitivePathAccessError(f"forbidden sensitive path: {path}")
    for part in path.parts:
        if part.lower() in {".codex", ".opencodex", ".zcode"}:
            raise SensitivePathAccessError(f"forbidden sensitive directory in path: {path}")


def _stream_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _probe_dsh_node_entry(
    node_path: Path,
    bin_js: Path,
    *,
    timeout_seconds: float = 5.0,
) -> tuple[str | None, str]:
    shared_dsh_probe = getattr(harness_version_probe, "probe_dsh_node_version", None)
    if callable(shared_dsh_probe):
        try:
            evidence = shared_dsh_probe(node_path, bin_js, timeout_seconds=timeout_seconds)
            return evidence.version, "ok_shared_probe"
        except HarnessVersionProbeError as exc:
            return None, str(exc)

    try:
        completed = subprocess.run(
            [str(node_path), str(bin_js), "--version"],
            shell=False,
            cwd=str(bin_js.parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return None, f"probe_unavailable: {type(exc).__name__}"

    if completed.returncode != 0 or completed.stderr.strip():
        return None, f"probe_failed: rc={completed.returncode}"
    line = completed.stdout.strip()
    if "\n" in line or "\r" in line or line not in LOCKED_HARNESS_VERSIONS["dsh"]:
        return None, f"unsupported_version: {line!r}"
    return line, "ok_node_entry"


def audit_local_harnesses(
    paths: Mapping[str, Path],
    *,
    pinned_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    node_path: Path | None = None,
    timeout_seconds: float = 5.0,
) -> list[BinaryAuditRecord]:
    """Audit selected local harness paths against pinned SHA-256 and shared version probe."""
    manifest = pinned_manifest or PINNED_MANIFEST
    node_bin = node_path or DEFAULT_NODE_PATH
    records: list[BinaryAuditRecord] = []

    for raw_host, entry_path in paths.items():
        path = Path(entry_path)
        _guard_non_sensitive_path(path)
        host = canonical_harness_name(raw_host)
        if host is None or host not in manifest:
            raise ValueError(f"unsupported harness host: {raw_host!r}")
        spec = manifest[host]
        expected_sha = str(spec["sha256"])
        expected_ver = str(spec["locked_version"])
        if expected_ver not in LOCKED_HARNESS_VERSIONS[host]:
            raise ValueError(f"manifest version {expected_ver!r} not in LOCKED_HARNESS_VERSIONS[{host!r}]")

        if not path.is_file():
            status = "NOT_READY" if host == "dsh" else "MISSING"
            records.append(
                BinaryAuditRecord(
                    host=host,
                    entry_path=str(path),
                    status=status,
                    expected_version=expected_ver,
                    observed_version=None,
                    expected_sha256=expected_sha,
                    observed_sha256=None,
                    observed_size=None,
                    detail=f"missing entry file: {path}",
                )
            )
            continue

        obs_sha = _stream_sha256(path)
        obs_size = path.stat().st_size
        if obs_sha != expected_sha:
            records.append(
                BinaryAuditRecord(
                    host=host,
                    entry_path=str(path),
                    status="HASH_MISMATCH",
                    expected_version=expected_ver,
                    observed_version=None,
                    expected_sha256=expected_sha,
                    observed_sha256=obs_sha,
                    observed_size=obs_size,
                    detail=f"sha256 mismatch: {obs_sha} != {expected_sha}",
                )
            )
            continue

        if host == "dsh":
            if not node_bin.is_file():
                records.append(
                    BinaryAuditRecord(
                        host=host,
                        entry_path=str(path),
                        status="NOT_READY",
                        expected_version=expected_ver,
                        observed_version=None,
                        expected_sha256=expected_sha,
                        observed_sha256=obs_sha,
                        observed_size=obs_size,
                        detail=f"missing node binary: {node_bin}",
                    )
                )
                continue
            if "node_sha256" in spec and _stream_sha256(node_bin) != spec["node_sha256"]:
                records.append(
                    BinaryAuditRecord(
                        host=host,
                        entry_path=str(path),
                        status="HASH_MISMATCH",
                        expected_version=expected_ver,
                        observed_version=None,
                        expected_sha256=expected_sha,
                        observed_sha256=obs_sha,
                        observed_size=obs_size,
                        detail="node.exe sha256 mismatch",
                    )
                )
                continue
            lock_rel = spec.get("lockfile_relative")
            if lock_rel:
                lock_path = path.parents[4] / "package-lock.json"
                if not lock_path.is_file():
                    records.append(
                        BinaryAuditRecord(
                            host=host,
                            entry_path=str(path),
                            status="NOT_READY",
                            expected_version=expected_ver,
                            observed_version=None,
                            expected_sha256=expected_sha,
                            observed_sha256=obs_sha,
                            observed_size=obs_size,
                            detail=f"missing package-lock.json: {lock_path}",
                        )
                    )
                    continue
                if "lockfile_sha256" in spec and _stream_sha256(lock_path) != spec["lockfile_sha256"]:
                    records.append(
                        BinaryAuditRecord(
                            host=host,
                            entry_path=str(path),
                            status="HASH_MISMATCH",
                            expected_version=expected_ver,
                            observed_version=None,
                            expected_sha256=expected_sha,
                            observed_sha256=obs_sha,
                            observed_size=obs_size,
                            detail="package-lock.json sha256 mismatch",
                        )
                    )
                    continue
            obs_ver, detail = _probe_dsh_node_entry(node_bin, path, timeout_seconds=timeout_seconds)
            records.append(
                BinaryAuditRecord(
                    host=host,
                    entry_path=str(path),
                    status="OK" if obs_ver == expected_ver else "PROBE_MISMATCH",
                    expected_version=expected_ver,
                    observed_version=obs_ver,
                    expected_sha256=expected_sha,
                    observed_sha256=obs_sha,
                    observed_size=obs_size,
                    detail=detail,
                )
            )
            continue

        try:
            evidence = probe_harness_version(host, path, timeout_seconds=timeout_seconds)
        except HarnessVersionProbeError as exc:
            records.append(
                BinaryAuditRecord(
                    host=host,
                    entry_path=str(path),
                    status="PROBE_MISMATCH",
                    expected_version=expected_ver,
                    observed_version=None,
                    expected_sha256=expected_sha,
                    observed_sha256=obs_sha,
                    observed_size=obs_size,
                    detail=f"shared probe error: {exc}",
                )
            )
            continue

        status = "OK" if evidence.version == expected_ver else "PROBE_MISMATCH"
        records.append(
            BinaryAuditRecord(
                host=host,
                entry_path=str(path),
                status=status,
                expected_version=expected_ver,
                observed_version=evidence.version,
                expected_sha256=expected_sha,
                observed_sha256=obs_sha,
                observed_size=obs_size,
                detail="ok" if status == "OK" else f"version={evidence.version} != {expected_ver}",
            )
        )

    return records


def default_pinned_paths(pinned_root: Path = DEFAULT_PINNED_ROOT) -> dict[str, Path]:
    return {
        host: pinned_root / str(spec["relative_entry"])
        for host, spec in PINNED_MANIFEST.items()
    }


def write_audit_outputs(
    records: Sequence[BinaryAuditRecord],
    *,
    audit_out: Path = DEFAULT_AUDIT_OUT,
    pinned_manifest_out: Path | None = None,
) -> None:
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "all_ok": all(r.status == "OK" for r in records),
        "records": [asdict(r) for r in records],
    }
    audit_out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if pinned_manifest_out is not None:
        pinned_manifest_out.parent.mkdir(parents=True, exist_ok=True)
        pinned_manifest_out.write_text(
            json.dumps(PINNED_MANIFEST, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit pinned RQ4 four-harness environment.")
    parser.add_argument("--pinned-root", type=Path, default=DEFAULT_PINNED_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_AUDIT_OUT)
    parser.add_argument("--write-pinned-manifest", action="store_true")
    args = parser.parse_args(argv)

    records = audit_local_harnesses(default_pinned_paths(args.pinned_root))
    manifest_out = (args.pinned_root / "pinned_manifest.json") if args.write_pinned_manifest else None
    write_audit_outputs(records, audit_out=args.out, pinned_manifest_out=manifest_out)
    print(json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2))
    return 0 if all(r.status == "OK" for r in records) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "BinaryAuditRecord",
    "DEFAULT_AUDIT_OUT",
    "DEFAULT_NODE_PATH",
    "DEFAULT_PINNED_ROOT",
    "PINNED_MANIFEST",
    "SensitivePathAccessError",
    "audit_local_harnesses",
    "default_pinned_paths",
    "main",
    "write_audit_outputs",
]
