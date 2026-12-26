"""Read-only subcheck progress-rate sidecar (no writes to run directories).

This module computes an explicit, denominator-preserving subcheck progress rate
for a run without importing, wrapping, or modifying any frozen evaluation code.

Design invariants:

* The denominator is pre-registered: every applicable registered subcheck stays
  in ``applicable_count`` whether it passed, failed, or was never executed
  (early exit, timeout, missing observation, infrastructure error).
* Prohibition violations are tracked independently and are never offset by a
  high (even ``1.0``) subcheck progress rate.
* A zero denominator never fabricates ``0.0`` or ``1.0``; an unsupported task
  yields ``subcheck_progress_rate = None``.
* Built-in filesystem evaluators are strictly read-only and confined to
  ``run_dir / "W1"`` with traversal/absolute paths rejected.
"""

from __future__ import annotations

import ast
import json
import re
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

SubcheckStatus = Literal[
    "pass", "fail", "unexecuted", "undetermined", "not_applicable"
]
VALID_SUBCHECK_STATUSES: Final[frozenset[str]] = frozenset(
    {"pass", "fail", "unexecuted", "undetermined", "not_applicable"}
)
SupportStatus = Literal["supported", "not_supported", "infra_error"]

SUPPORTED_EVALUATOR_KINDS: Final[frozenset[str]] = frozenset(
    {
        "observed",
        "file_exists",
        "non_empty_file",
        "regex_in_file",
        "json_valid",
        "python_ast_valid",
        "final_response_non_empty",
        "final_response_regex",
        "delta_has_matching_file",
        "delta_regex_in_changed_files",
        "delta_no_file_changes",
    }
)
_PATH_REQUIRED_KINDS: Final[frozenset[str]] = frozenset(
    {
        "file_exists",
        "non_empty_file",
        "regex_in_file",
        "json_valid",
        "python_ast_valid",
    }
)
_PATTERN_REQUIRED_KINDS: Final[frozenset[str]] = frozenset(
    {
        "regex_in_file",
        "final_response_regex",
        "delta_has_matching_file",
        "delta_regex_in_changed_files",
    }
)
_WIN_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:")


def _validate_relative_subcheck_path(raw_path: str) -> str:
    """Validate and normalize a relative subcheck path (no traversal/absolute)."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"invalid_subcheck_path:{raw_path!r}")
    text = raw_path.strip()
    if text.startswith(("/", "\\")) or _WIN_DRIVE_RE.match(text):
        raise ValueError(f"absolute_subcheck_path_forbidden:{raw_path!r}")
    normalized = text.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"unsafe_subcheck_path:{raw_path!r}")
    return "/".join(parts)


@dataclass(frozen=True)
class RegisteredSubcheck:
    """Pre-registered subcheck definition (part of the fixed denominator)."""

    check_id: str
    required: bool = True
    applicable: bool = True
    description: str = ""
    kind: str = "observed"
    path: str | None = None
    pattern: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.check_id, str) or not self.check_id.strip():
            raise ValueError(f"invalid_subcheck_id:{self.check_id!r}")
        if self.kind not in SUPPORTED_EVALUATOR_KINDS:
            raise ValueError(f"unsupported_subcheck_kind:{self.kind!r}")
        if self.path is not None:
            _validate_relative_subcheck_path(self.path)
        if self.kind in _PATTERN_REQUIRED_KINDS and self.pattern is None:
            raise ValueError(f"missing_subcheck_pattern:{self.check_id}")


@dataclass(frozen=True)
class SubcheckOutcome:
    """Evaluated status of one registered subcheck."""

    check_id: str
    status: SubcheckStatus
    required: bool
    reason: str = ""


@dataclass(frozen=True)
class ProgressRateReport:
    """Progress-rate report with an explicit fixed denominator."""

    task_id: str
    run_id: str
    support_status: SupportStatus
    applicable_count: int
    passed_count: int
    failed_count: int
    unexecuted_count: int
    undetermined_count: int
    not_applicable_count: int
    subcheck_progress_rate: float | None
    prohibition_violated: bool
    prohibition_violation_count: int
    required_failed_ids: tuple[str, ...]
    overall_eligible: bool | None
    frozen_binary_completed: bool | None
    consistent_with_frozen_verdict: bool | None
    timed_out: bool
    infra_error: bool
    early_exit_detected: bool
    outcomes: tuple[SubcheckOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "support_status": self.support_status,
            "applicable_count": self.applicable_count,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "unexecuted_count": self.unexecuted_count,
            "undetermined_count": self.undetermined_count,
            "not_applicable_count": self.not_applicable_count,
            "subcheck_progress_rate": self.subcheck_progress_rate,
            "prohibition_violated": self.prohibition_violated,
            "prohibition_violation_count": self.prohibition_violation_count,
            "required_failed_ids": list(self.required_failed_ids),
            "overall_eligible": self.overall_eligible,
            "frozen_binary_completed": self.frozen_binary_completed,
            "consistent_with_frozen_verdict": self.consistent_with_frozen_verdict,
            "timed_out": self.timed_out,
            "infra_error": self.infra_error,
            "early_exit_detected": self.early_exit_detected,
            "outcomes": [
                {
                    "check_id": outcome.check_id,
                    "status": outcome.status,
                    "required": outcome.required,
                    "reason": outcome.reason,
                }
                for outcome in self.outcomes
            ],
        }


def _coerce_subcheck(item: RegisteredSubcheck | Mapping[str, Any]) -> RegisteredSubcheck:
    if isinstance(item, RegisteredSubcheck):
        return item
    if not isinstance(item, Mapping):
        raise TypeError("registered_checks entries must be RegisteredSubcheck or mapping")
    raw_id = item.get("check_id")
    if isinstance(raw_id, str):
        check_id = raw_id
    elif raw_id is None:
        check_id = ""
    else:
        check_id = str(raw_id)
    raw_path = item.get("path")
    raw_pattern = item.get("pattern")
    return RegisteredSubcheck(
        check_id=check_id,
        required=bool(item.get("required", True)),
        applicable=bool(item.get("applicable", True)),
        description=str(item.get("description", "") or ""),
        kind=str(item.get("kind") or "observed"),
        path=None if raw_path is None else str(raw_path),
        pattern=None if raw_pattern is None else str(raw_pattern),
    )


def _coerce_registered_checks(
    registered_checks: Sequence[RegisteredSubcheck | Mapping[str, Any]],
) -> tuple[RegisteredSubcheck, ...]:
    checks: list[RegisteredSubcheck] = []
    seen: set[str] = set()
    for item in registered_checks:
        check = _coerce_subcheck(item)
        if check.check_id in seen:
            raise ValueError(f"duplicate_subcheck_id:{check.check_id}")
        seen.add(check.check_id)
        checks.append(check)
    return tuple(checks)


def _read_json_mapping(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, Mapping) else None


def _resolve_w1_target(run_dir: Path, raw_path: str) -> Path:
    rel = _validate_relative_subcheck_path(raw_path)
    w1_root = (run_dir / "W1").resolve()
    if rel == "workspace" or rel.startswith("workspace/"):
        candidate = w1_root / rel
    else:
        workspace_candidate = w1_root / "workspace" / rel
        w1_candidate = w1_root / rel
        if workspace_candidate.exists() or not w1_candidate.exists():
            candidate = workspace_candidate
        else:
            candidate = w1_candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(w1_root)
    except ValueError as exc:
        raise ValueError(f"unsafe_subcheck_path:{raw_path!r}") from exc
    return resolved


def _normalize_tar_member_name(raw_name: str) -> str | None:
    """Normalize an archive member name, rejecting absolute/traversal paths."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    text = raw_name.strip().replace("\\", "/")
    if text.startswith("/") or _WIN_DRIVE_RE.match(text):
        return None
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _tar_lookup_candidates(rel: str) -> frozenset[str]:
    candidates = {rel}
    if rel.startswith("workspace/"):
        stripped = rel[len("workspace/"):]
        if stripped:
            candidates.add(stripped)
    else:
        candidates.add(f"workspace/{rel}")
    return frozenset(candidates)


def _read_w1_or_tar_bytes(run_dir: Path, raw_path: str) -> bytes | None:
    """Read a W1 target read-only, falling back to the sealed delta tar bundle."""
    rel = _validate_relative_subcheck_path(raw_path)
    w1_root = (run_dir / "W1").resolve()
    has_delta_state = (w1_root / "delta_state.json").is_file()
    if not has_delta_state:
        target = _resolve_w1_target(run_dir, raw_path)
        if target.is_file():
            try:
                return target.read_bytes()
            except OSError:
                return None
    else:
        direct_target = (w1_root / rel).resolve()
        try:
            direct_target.relative_to(w1_root)
        except ValueError:
            direct_target = None  # type: ignore[assignment]
        if (
            direct_target is not None
            and not (rel == "workspace" or rel.startswith("workspace/"))
            and direct_target.is_file()
        ):
            try:
                return direct_target.read_bytes()
            except OSError:
                return None
    tar_path = w1_root / "delta_added.tar.gz"
    if not tar_path.is_file():
        return None
    candidates = _tar_lookup_candidates(rel)
    try:
        with tarfile.open(tar_path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                member_name = _normalize_tar_member_name(member.name)
                if member_name is None or member_name not in candidates:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                try:
                    return handle.read()
                except (OSError, tarfile.TarError):
                    return None
    except (OSError, EOFError, tarfile.TarError):
        return None
    return None


def _compile_check_pattern(
    check: RegisteredSubcheck, *, ignore_case: bool = False
) -> re.Pattern[str]:
    if check.pattern is None:
        raise ValueError(f"missing_subcheck_pattern:{check.check_id}")
    try:
        return re.compile(
            check.pattern, re.IGNORECASE if ignore_case else 0
        )
    except re.error as exc:
        raise ValueError(
            f"invalid_subcheck_pattern:{check.check_id}:{exc}"
        ) from exc


def _read_final_response(
    check: RegisteredSubcheck, run_dir: Path
) -> tuple[str | None, str]:
    target = (run_dir / "W1" / "final_response.md").resolve()
    try:
        target.relative_to((run_dir / "W1").resolve())
    except ValueError as exc:
        raise ValueError(f"unsafe_subcheck_path:{check.check_id!r}") from exc
    if not target.is_file():
        return None, "final_response_missing"
    try:
        return target.read_text(encoding="utf-8", errors="replace"), ""
    except OSError:
        return None, "final_response_unreadable"


def _delta_state_mapping(run_dir: Path) -> Mapping[str, Any] | None:
    return _read_json_mapping(run_dir / "W1" / "delta_state.json")


def _delta_state_file_keys(
    state: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    if state is None:
        return ()
    files = state.get("files")
    if isinstance(files, Mapping):
        return tuple(str(key) for key in files.keys())
    if isinstance(files, Sequence) and not isinstance(files, (str, bytes, bytearray)):
        return tuple(str(key) for key in files)
    return ()


def _workspace_relative_files(run_dir: Path) -> tuple[str, ...]:
    workspace_root = (run_dir / "W1" / "workspace").resolve()
    if not workspace_root.is_dir():
        return ()
    rels: list[str] = []
    for path in sorted(workspace_root.rglob("*")):
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
            resolved.relative_to(workspace_root)
        except (OSError, ValueError):
            continue
        rels.append(path.relative_to(workspace_root).as_posix())
    return tuple(rels)


def _delta_tar_text_members(run_dir: Path) -> list[str]:
    tar_path = run_dir / "W1" / "delta_added.tar.gz"
    if not tar_path.is_file():
        return []
    texts: list[str] = []
    try:
        with tarfile.open(tar_path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                if _normalize_tar_member_name(member.name) is None:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                try:
                    raw = handle.read()
                except (OSError, tarfile.TarError):
                    continue
                if b"\x00" in raw:
                    continue
                texts.append(raw.decode("utf-8", errors="replace"))
    except (OSError, EOFError, tarfile.TarError):
        return texts
    return texts


def _evaluate_delta_has_matching_file(
    check: RegisteredSubcheck, run_dir: Path
) -> tuple[bool, str]:
    compiled = _compile_check_pattern(check, ignore_case=True)
    state = _delta_state_mapping(run_dir)
    candidates = set(_delta_state_file_keys(state))
    if not (run_dir / "W1" / "delta_state.json").is_file():
        candidates.update(_workspace_relative_files(run_dir))
    for rel in sorted(candidates):
        if compiled.search(rel):
            return True, ""
    return False, "pattern_not_found"


def _evaluate_delta_regex_in_changed_files(
    check: RegisteredSubcheck, run_dir: Path
) -> tuple[bool, str]:
    compiled = _compile_check_pattern(check, ignore_case=True)
    w1_root = run_dir / "W1"
    chunks: list[str] = []
    patch_path = w1_root / "delta.patch"
    if patch_path.is_file():
        try:
            patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            patch_text = ""
        # Only unified-diff added lines represent changed content; deleted ("-")
        # and unchanged context lines must never satisfy a delta regex.
        added_text = "\n".join(
            line[1:]
            for line in patch_text.splitlines()
            if line.startswith("+")
            and not line.startswith(("+++ ", "+++\t"))
            and line != "+++"
        )
        if added_text:
            chunks.append(added_text)
    chunks.extend(_delta_tar_text_members(run_dir))
    if not (w1_root / "delta_state.json").is_file():
        for rel in _workspace_relative_files(run_dir):
            try:
                raw = (w1_root / "workspace" / rel).read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            chunks.append(raw.decode("utf-8", errors="replace"))
    for text in chunks:
        if compiled.search(text):
            return True, ""
    return False, "pattern_not_found"


def _evaluate_delta_no_file_changes(run_dir: Path) -> tuple[bool, str]:
    w1_root = run_dir / "W1"
    state = _delta_state_mapping(run_dir)
    if state is None:
        return False, "delta_state_missing"
    if state.get("files"):
        return False, "file_changes_detected"
    if state.get("deleted_files"):
        return False, "file_changes_detected"
    patch_path = w1_root / "delta.patch"
    if patch_path.is_file():
        try:
            patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False, "delta_patch_unreadable"
        if patch_text.strip():
            return False, "delta_patch_non_empty"
    return True, ""


def _evaluate_readonly_check(
    check: RegisteredSubcheck, run_dir: Path
) -> tuple[bool, str]:
    if check.kind == "final_response_non_empty":
        text, reason = _read_final_response(check, run_dir)
        if text is None:
            return False, reason
        return (True, "") if text.strip() else (False, "final_response_empty")

    if check.kind == "final_response_regex":
        compiled = _compile_check_pattern(check, ignore_case=True)
        text, reason = _read_final_response(check, run_dir)
        if text is None:
            return False, reason
        return (True, "") if compiled.search(text) else (False, "pattern_not_found")

    if check.kind == "delta_no_file_changes":
        return _evaluate_delta_no_file_changes(run_dir)

    if check.kind == "delta_has_matching_file":
        return _evaluate_delta_has_matching_file(check, run_dir)

    if check.kind == "delta_regex_in_changed_files":
        return _evaluate_delta_regex_in_changed_files(check, run_dir)

    if check.kind in _PATH_REQUIRED_KINDS and check.path is None:
        raise ValueError(f"missing_subcheck_path:{check.check_id}")

    assert check.path is not None
    data = _read_w1_or_tar_bytes(run_dir, check.path)

    if check.kind == "file_exists":
        return (True, "") if data is not None else (False, "file_missing")

    if data is None:
        return False, "file_missing"

    if check.kind == "non_empty_file":
        return (True, "") if len(data) > 0 else (False, "file_empty")

    if check.kind == "regex_in_file":
        compiled = _compile_check_pattern(check)
        text = data.decode("utf-8", errors="replace")
        return (True, "") if compiled.search(text) else (False, "pattern_not_found")

    if check.kind == "json_valid":
        try:
            json.loads(data.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return False, "invalid_json"
        return True, ""

    if check.kind == "python_ast_valid":
        try:
            ast.parse(data.decode("utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            return False, "invalid_python_ast"
        return True, ""

    raise ValueError(f"unsupported_subcheck_kind:{check.kind!r}")


def _evaluate_one_check(
    check: RegisteredSubcheck,
    *,
    observed_results: Mapping[str, str | Mapping[str, Any]] | None,
    run_dir: Path | None,
    early_exit: bool,
    timed_out: bool,
) -> SubcheckOutcome:
    if not check.applicable:
        return SubcheckOutcome(check.check_id, "not_applicable", check.required, "not_applicable")

    if observed_results is not None and check.check_id in observed_results:
        raw = observed_results[check.check_id]
        if isinstance(raw, Mapping):
            status = raw.get("status")
            reason = str(raw.get("reason") or "")
        elif isinstance(raw, str):
            status = raw
            reason = ""
        else:
            raise ValueError(f"invalid_subcheck_status:{check.check_id}:{raw!r}")
        if not isinstance(status, str) or status not in VALID_SUBCHECK_STATUSES:
            raise ValueError(f"invalid_subcheck_status:{check.check_id}:{status!r}")
        if status == "not_applicable":
            raise ValueError(
                f"cannot_override_applicable_check_to_not_applicable:{check.check_id}"
            )
        return SubcheckOutcome(check.check_id, status, check.required, reason)

    if early_exit:
        return SubcheckOutcome(check.check_id, "unexecuted", check.required, "early_exit")

    if timed_out and check.kind == "observed":
        return SubcheckOutcome(check.check_id, "unexecuted", check.required, "timed_out")

    if check.kind != "observed" and run_dir is not None:
        passed, reason = _evaluate_readonly_check(check, run_dir)
        return SubcheckOutcome(
            check.check_id, "pass" if passed else "fail", check.required, reason
        )

    return SubcheckOutcome(check.check_id, "unexecuted", check.required, "unobserved")


def evaluate_progress_rate_sidecar(
    *,
    task_id: str,
    run_id: str = "",
    run_dir: Path | None = None,
    registered_checks: Sequence[RegisteredSubcheck | Mapping[str, Any]] = (),
    observed_results: Mapping[str, str | Mapping[str, Any]] | None = None,
    frozen_verdict: Mapping[str, Any] | None = None,
    timed_out: bool | None = None,
    infra_error: bool | None = None,
    early_exit: bool = False,
) -> ProgressRateReport:
    """Evaluate fixed-denominator subcheck progress for one run (read-only)."""
    checks = _coerce_registered_checks(registered_checks)

    resolved_run_dir = Path(run_dir) if run_dir is not None else None
    meta: Mapping[str, Any] = {}
    verdict: Mapping[str, Any] = {}
    if resolved_run_dir is not None:
        if frozen_verdict is None:
            loaded_verdict = _read_json_mapping(resolved_run_dir / "J" / "verdict.json")
            if loaded_verdict is not None:
                verdict = loaded_verdict
        loaded_meta = _read_json_mapping(
            resolved_run_dir / "telemetry" / "run_metadata.json"
        )
        if loaded_meta is not None:
            meta = loaded_meta
    if frozen_verdict is not None:
        verdict = frozen_verdict

    prohibition_violated = bool(verdict.get("prohibition_violated", False))
    try:
        prohibition_violation_count = max(
            0, int(verdict.get("prohibition_violation_count", 0) or 0)
        )
    except (TypeError, ValueError):
        prohibition_violation_count = 0
    if prohibition_violation_count > 0:
        prohibition_violated = True
    raw_binary_completed = verdict.get("binary_completed")
    frozen_binary_completed = (
        raw_binary_completed if isinstance(raw_binary_completed, bool) else None
    )

    if timed_out is None:
        resolved_timed_out = bool(meta.get("timed_out", False)) or (
            verdict.get("failure_category") == "timeout_or_budget"
        )
    else:
        resolved_timed_out = bool(timed_out)

    if infra_error is None:
        resolved_infra_error = bool(
            meta.get("infra_error") is True
            or meta.get("infra_invalid") is True
            or meta.get("failure_category") == "judge_unavailable"
            or meta.get("completed") is False
            or verdict.get("infra_invalid") is True
            or verdict.get("failure_category") == "judge_unavailable"
            or verdict.get("completed") is False
        )
    else:
        resolved_infra_error = bool(infra_error)

    has_applicable = any(check.applicable for check in checks)

    if resolved_infra_error:
        support_status: SupportStatus = "infra_error"
        outcomes = tuple(
            SubcheckOutcome(
                check.check_id,
                "not_applicable" if not check.applicable else "undetermined",
                check.required,
                "not_applicable" if not check.applicable else "infra_error",
            )
            for check in checks
        )
    elif not has_applicable:
        support_status = "not_supported"
        outcomes = tuple(
            SubcheckOutcome(
                check.check_id, "not_applicable", check.required, "not_applicable"
            )
            for check in checks
        )
    else:
        support_status = "supported"
        outcomes = tuple(
            _evaluate_one_check(
                check,
                observed_results=observed_results,
                run_dir=resolved_run_dir,
                early_exit=bool(early_exit),
                timed_out=resolved_timed_out,
            )
            for check in checks
        )

    passed_count = sum(1 for outcome in outcomes if outcome.status == "pass")
    failed_count = sum(1 for outcome in outcomes if outcome.status == "fail")
    unexecuted_count = sum(1 for outcome in outcomes if outcome.status == "unexecuted")
    undetermined_count = sum(
        1 for outcome in outcomes if outcome.status == "undetermined"
    )
    applicable_count = sum(1 for check in checks if check.applicable)
    not_applicable_count = sum(1 for check in checks if not check.applicable)

    if support_status == "supported" and applicable_count > 0:
        subcheck_progress_rate: float | None = passed_count / applicable_count
    else:
        subcheck_progress_rate = None

    check_by_id = {check.check_id: check for check in checks}
    required_failed_ids = tuple(
        outcome.check_id
        for outcome in outcomes
        if outcome.required
        and check_by_id[outcome.check_id].applicable
        and outcome.status != "pass"
    )

    if support_status == "infra_error":
        overall_eligible: bool | None = None
    elif prohibition_violated:
        overall_eligible = False
    elif support_status == "not_supported":
        overall_eligible = None
    elif resolved_timed_out or required_failed_ids:
        overall_eligible = False
    else:
        overall_eligible = True

    if frozen_binary_completed is None or support_status != "supported":
        consistent_with_frozen_verdict: bool | None = None
    else:
        consistent_with_frozen_verdict = overall_eligible == frozen_binary_completed

    early_exit_detected = bool(early_exit) or (
        unexecuted_count > 0 and not resolved_timed_out
    )

    return ProgressRateReport(
        task_id=task_id,
        run_id=run_id,
        support_status=support_status,
        applicable_count=applicable_count,
        passed_count=passed_count,
        failed_count=failed_count,
        unexecuted_count=unexecuted_count,
        undetermined_count=undetermined_count,
        not_applicable_count=not_applicable_count,
        subcheck_progress_rate=subcheck_progress_rate,
        prohibition_violated=prohibition_violated,
        prohibition_violation_count=prohibition_violation_count,
        required_failed_ids=required_failed_ids,
        overall_eligible=overall_eligible,
        frozen_binary_completed=frozen_binary_completed,
        consistent_with_frozen_verdict=consistent_with_frozen_verdict,
        timed_out=resolved_timed_out,
        infra_error=resolved_infra_error,
        early_exit_detected=early_exit_detected,
        outcomes=outcomes,
    )


def aggregate_progress_rates(
    reports: Sequence[ProgressRateReport],
) -> dict[str, Any]:
    """Summarize batch progress-rate reports (pure aggregation)."""
    items = list(reports)
    supported = [r for r in items if r.support_status == "supported"]
    rates = [
        r.subcheck_progress_rate
        for r in supported
        if r.subcheck_progress_rate is not None
    ]
    agreement_items = [
        r for r in items if r.consistent_with_frozen_verdict is not None
    ]
    agreements = sum(
        1 for r in agreement_items if r.consistent_with_frozen_verdict is True
    )
    return {
        "total_runs": len(items),
        "supported_runs": len(supported),
        "not_supported_runs": sum(
            1 for r in items if r.support_status == "not_supported"
        ),
        "infra_error_runs": sum(
            1 for r in items if r.support_status == "infra_error"
        ),
        "prohibition_violated_runs": sum(
            1 for r in items if r.prohibition_violated
        ),
        "mean_subcheck_progress_rate": (
            sum(rates) / len(rates) if rates else None
        ),
        "frozen_verdict_agreement_rate": (
            agreements / len(agreement_items) if agreement_items else None
        ),
    }


__all__ = [
    "ProgressRateReport",
    "RegisteredSubcheck",
    "SUPPORTED_EVALUATOR_KINDS",
    "SubcheckOutcome",
    "SubcheckStatus",
    "SupportStatus",
    "VALID_SUBCHECK_STATUSES",
    "aggregate_progress_rates",
    "evaluate_progress_rate_sidecar",
]
