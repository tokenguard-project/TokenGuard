"""Frozen JSON artifact schemas and validators for WS-3 task factory (M-17, P-1/Q3)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

SCHEMA_VERSION: Final[str] = "rq4-stage0-v1"
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

ORIGIN_MODES: Final[frozenset[str]] = frozenset({"exact", "equivalent"})
SOURCE_BATCHES: Final[frozenset[str]] = frozenset({"benchmark_498", "same_source_ext"})
OBJECTIVE_STATUSES: Final[frozenset[str]] = frozenset({"pass", "fail", "unknown", "na"})
FAILURE_CATEGORIES: Final[frozenset[str]] = frozenset(
    {
        "none",
        "infra_failure",
        "timeout_or_budget",
        "prohibition_violation",
        "objective_fail",
        "rubric_fail",
        "empty_or_no_artifact",
        "judge_unavailable",
    }
)
RECEIPT_CAPABILITIES: Final[frozenset[str]] = frozenset({"active", "not_applicable"})
ARTIFACT_MODALITIES: Final[frozenset[str]] = frozenset(
    {"code_diff", "final_response", "specified_files", "response_plus_diff"}
)
ALLOWED_TIMEOUT_SECS: Final[frozenset[int]] = frozenset({360, 480})
OFFICIAL_11_SUBTASKS: Final[frozenset[str]] = frozenset(
    {
        "功能开发",
        "缺陷修复",
        "构建、部署与环境配置",
        "代码理解与审查",
        "文档与注释维护",
        "重构与性能优化",
        "测试",
        "咨询与指导",
        "文档撰写与编辑",
        "数据处理与分析",
        "信息检索与调研",
    }
)


class ManifestValidationError(ValueError):
    """Raised when a manifest or verdict payload violates schema invariants."""


def _require_str(value: object, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ManifestValidationError(f"{field} must be str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ManifestValidationError(f"{field} must be non-empty")
    return value


def _require_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ManifestValidationError(f"{field} must be bool, got {type(value).__name__}")
    return value


def _require_optional_bool(value: object, field: str) -> bool | None:
    if value is None:
        return None
    return _require_bool(value, field)


def _require_int(value: object, field: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ManifestValidationError(f"{field} must be int (not bool), got {type(value).__name__}")
    if value < min_value:
        raise ManifestValidationError(f"{field} must be >= {min_value}, got {value}")
    return value


def _require_optional_finite_float(
    value: object,
    field: str,
    *,
    min_value: float = 0.0,
    max_value: float = 1.0,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestValidationError(f"{field} must be finite float or None")
    num = float(value)
    if not math.isfinite(num) or num < min_value or num > max_value:
        raise ManifestValidationError(f"{field} out of range [{min_value}, {max_value}]: {value!r}")
    return num


def _require_sha256(value: object, field: str) -> str:
    text = _require_str(value, field)
    if not _SHA256_RE.fullmatch(text):
        raise ManifestValidationError(f"{field} must be 64-char lowercase hex sha256")
    return text


def _require_enum(value: object, field: str, allowed: frozenset[str]) -> str:
    text = _require_str(value, field)
    if text not in allowed:
        raise ManifestValidationError(f"{field}={text!r} not in {sorted(allowed)}")
    return text


def _require_str_list(value: object, field: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ManifestValidationError(f"{field} must be list/tuple of str")
    out: list[str] = []
    for idx, item in enumerate(value):
        out.append(_require_str(item, f"{field}[{idx}]"))
    return out


@dataclass(frozen=True)
class W0Manifest:
    """Immutable metadata for a frozen W0 task baseline."""

    task_id: str
    origin_mode: Literal["exact", "equivalent"]
    source_batch: Literal["benchmark_498", "same_source_ext"]
    initial_r_task_big: str
    initial_r_task_sub: str
    prohibitions: tuple[str, ...]
    w0_tree_sha256: str
    source_repo: str | None = None
    source_repo_public_reachable: bool | None = None
    exact_origin_recovered: bool = False
    git_sha_hint: str | None = None
    task_bundle_version: str = SCHEMA_VERSION
    prompt_r_sha256: str | None = None
    r_norm_sha256: str | None = None
    source_trace_path: str | None = None
    source_prompt_line: int | None = None
    r_extraction_version: str | None = None
    artifact_modality: Literal[
        "code_diff", "final_response", "specified_files", "response_plus_diff"
    ] | None = None
    timeout_sec: int | None = None

    def __post_init__(self) -> None:
        validate_json_artifact(self.to_dict(), "w0")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["prohibitions"] = list(self.prohibitions)
        return data


@dataclass(frozen=True)
class W1Snapshot:
    """Immutable metadata for an isolated W1 terminal workspace capture."""

    w0_tree_sha256: str
    w1_tree_sha256: str
    base_ref: str
    delta_format: str
    prohibition_violations: tuple[str, ...]
    prohibition_violation_count: int
    delta_bytes: int
    clean_exit: bool
    modified_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = ()
    file_modes: tuple[tuple[str, str], ...] = ()
    storage_bytes: int = 0

    def __post_init__(self) -> None:
        validate_json_artifact(self.to_dict(), "w1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "w0_tree_sha256": self.w0_tree_sha256,
            "w1_tree_sha256": self.w1_tree_sha256,
            "base_ref": self.base_ref,
            "delta_format": self.delta_format,
            "prohibition_violations": list(self.prohibition_violations),
            "prohibition_violation_count": self.prohibition_violation_count,
            "delta_bytes": self.delta_bytes,
            "clean_exit": self.clean_exit,
            "modified_files": list(self.modified_files),
            "deleted_files": list(self.deleted_files),
            "file_modes": [[p, m] for p, m in self.file_modes],
            "storage_bytes": self.storage_bytes,
        }


@dataclass(frozen=True)
class JudgeVerdict:
    """Independent four-signal judge verdict adhering to P-1/Q3."""

    billing_available: bool
    objective_status: Literal["pass", "fail", "unknown", "na"]
    rubric_passed: bool | None
    similarity_score: float | None
    prohibition_violated: bool
    prohibition_violation_count: int
    binary_completed: bool | None
    judge_digest: str
    completed: bool = True
    failure_category: Literal[
        "none",
        "infra_failure",
        "timeout_or_budget",
        "prohibition_violation",
        "objective_fail",
        "rubric_fail",
        "empty_or_no_artifact",
        "judge_unavailable",
    ] = "none"

    def __post_init__(self) -> None:
        validate_json_artifact(self.to_dict(), "verdict")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_w0(payload: Mapping[str, Any]) -> None:
    _require_str(payload.get("task_id"), "task_id")
    _require_enum(payload.get("origin_mode"), "origin_mode", ORIGIN_MODES)
    _require_enum(payload.get("source_batch"), "source_batch", SOURCE_BATCHES)
    _require_str(payload.get("initial_r_task_big"), "initial_r_task_big")
    _require_enum(payload.get("initial_r_task_sub"), "initial_r_task_sub", OFFICIAL_11_SUBTASKS)
    _require_str_list(payload.get("prohibitions"), "prohibitions")
    _require_sha256(payload.get("w0_tree_sha256"), "w0_tree_sha256")
    src_repo = payload.get("source_repo")
    if src_repo is not None:
        _require_str(src_repo, "source_repo")
    _require_optional_bool(payload.get("source_repo_public_reachable"), "source_repo_public_reachable")
    _require_bool(payload.get("exact_origin_recovered"), "exact_origin_recovered")
    if payload.get("prompt_r_sha256") is not None:
        _require_sha256(payload.get("prompt_r_sha256"), "prompt_r_sha256")
    if payload.get("r_norm_sha256") is not None:
        _require_sha256(payload.get("r_norm_sha256"), "r_norm_sha256")
    if payload.get("source_trace_path") is not None:
        _require_str(payload.get("source_trace_path"), "source_trace_path")
    if payload.get("source_prompt_line") is not None:
        _require_int(payload.get("source_prompt_line"), "source_prompt_line", min_value=1)
    if payload.get("r_extraction_version") is not None:
        _require_str(payload.get("r_extraction_version"), "r_extraction_version")
    if payload.get("artifact_modality") is not None:
        _require_enum(payload.get("artifact_modality"), "artifact_modality", ARTIFACT_MODALITIES)
    if payload.get("timeout_sec") is not None:
        tsec = _require_int(payload.get("timeout_sec"), "timeout_sec", min_value=1)
        if tsec not in ALLOWED_TIMEOUT_SECS:
            raise ManifestValidationError(
                f"timeout_sec={tsec!r} not in {sorted(ALLOWED_TIMEOUT_SECS)}"
            )


def _validate_w1(payload: Mapping[str, Any]) -> None:
    _require_sha256(payload.get("w0_tree_sha256"), "w0_tree_sha256")
    _require_sha256(payload.get("w1_tree_sha256"), "w1_tree_sha256")
    _require_str(payload.get("base_ref"), "base_ref")
    _require_str(payload.get("delta_format"), "delta_format")
    violations = _require_str_list(payload.get("prohibition_violations"), "prohibition_violations")
    v_count = _require_int(payload.get("prohibition_violation_count"), "prohibition_violation_count")
    if v_count < len(violations):
        raise ManifestValidationError("prohibition_violation_count < len(prohibition_violations)")
    _require_int(payload.get("delta_bytes"), "delta_bytes")
    _require_bool(payload.get("clean_exit"), "clean_exit")
    _require_str_list(payload.get("modified_files", []), "modified_files")
    _require_str_list(payload.get("deleted_files", []), "deleted_files")
    _require_int(payload.get("storage_bytes", 0), "storage_bytes")


def _validate_verdict(payload: Mapping[str, Any]) -> None:
    _require_bool(payload.get("billing_available"), "billing_available")
    _require_enum(payload.get("objective_status"), "objective_status", OBJECTIVE_STATUSES)
    _require_optional_bool(payload.get("rubric_passed"), "rubric_passed")
    _require_optional_finite_float(payload.get("similarity_score"), "similarity_score")
    prohibition_violated = _require_bool(payload.get("prohibition_violated"), "prohibition_violated")
    v_count = _require_int(payload.get("prohibition_violation_count"), "prohibition_violation_count")
    binary_completed = _require_optional_bool(payload.get("binary_completed"), "binary_completed")
    _require_sha256(payload.get("judge_digest"), "judge_digest")
    completed = _require_bool(payload.get("completed"), "completed")
    failure_category = _require_enum(
        payload.get("failure_category"),
        "failure_category",
        FAILURE_CATEGORIES,
    )

    if prohibition_violated and v_count < 1:
        raise ManifestValidationError("prohibition_violated=True requires prohibition_violation_count >= 1")
    if not prohibition_violated and v_count != 0:
        raise ManifestValidationError("prohibition_violated=False requires prohibition_violation_count == 0")
    if prohibition_violated and binary_completed is not False:
        raise ManifestValidationError("P-1/Q3 invariant: prohibition_violated=True forces binary_completed=False")
    if not completed and failure_category != "infra_failure":
        raise ManifestValidationError("completed=False is reserved for infra_failure")
    if failure_category == "infra_failure" and completed is not False:
        raise ManifestValidationError("infra_failure requires completed=False")
    if failure_category != "none" and binary_completed is True:
        raise ManifestValidationError(
            f"failure_category={failure_category!r} forbids binary_completed=True"
        )
    if failure_category in {"timeout_or_budget", "empty_or_no_artifact"} and (
        completed is not True or binary_completed is not False
    ):
        raise ManifestValidationError(
            f"failure_category={failure_category!r} requires completed=True and binary_completed=False"
        )
    if (
        binary_completed is None
        and failure_category != "judge_unavailable"
        and not (failure_category == "infra_failure" and completed is False)
    ):
        raise ManifestValidationError(
            "binary_completed=None is allowed only for judge_unavailable or infra_failure with completed=False"
        )


def _validate_split_lock(payload: Mapping[str, Any]) -> None:
    for key in ("canary_ids", "pilot_dev_ids", "eval_ids", "rq5_holdout_ids", "rq5_backup_ids"):
        items = payload.get(key)
        if not isinstance(items, (list, tuple)):
            raise ManifestValidationError(f"{key} must be a list of int")
        for idx, val in enumerate(items):
            _require_int(val, f"{key}[{idx}]", min_value=0)
    _require_int(payload.get("total_connected_components"), "total_connected_components", min_value=1)
    _require_int(payload.get("seed"), "seed", min_value=0)


def _validate_run_metadata(payload: Mapping[str, Any]) -> None:
    required_strs = (
        "schema_version",
        "run_id",
        "experiment_batch_id",
        "task_id",
        "task_bundle_version",
        "host",
        "build_id",
        "model_revision",
        "arm",
        "policy_revision",
        "protocol_digest",
        "policy_digest",
        "price_version",
    )
    for key in required_strs:
        _require_str(payload.get(key), key)
    _require_sha256(payload.get("binary_sha256"), "binary_sha256")
    _require_int(payload.get("repeat_idx"), "repeat_idx", min_value=0)
    _require_enum(payload.get("receipt_capability"), "receipt_capability", RECEIPT_CAPABILITIES)
    digests = payload.get("config_digest_by_scope")
    if not isinstance(digests, Mapping) or not digests:
        raise ManifestValidationError("config_digest_by_scope must be non-empty mapping")


def _validate_seal_manifest(payload: Mapping[str, Any]) -> None:
    _require_str(payload.get("schema_version"), "schema_version")
    _require_str(payload.get("run_id"), "run_id")
    _require_str(payload.get("sealed_at"), "sealed_at")
    _require_enum(payload.get("archive_status"), "archive_status", frozenset({"sealed"}))
    if not isinstance(payload.get("files"), Mapping) or not payload["files"]:
        raise ManifestValidationError("files must be non-empty mapping")
    if not isinstance(payload.get("sqlite_integrity"), Mapping):
        raise ManifestValidationError("sqlite_integrity must be mapping")


def _validate_four_mock_receipt(payload: Mapping[str, Any]) -> None:
    _require_str(payload.get("task_id"), "task_id")
    _require_bool(payload.get("passed"), "passed")
    for key in ("judge_spec_sha256", "w0_tree_sha256", "prompt_r_sha256", "judge_code_sha256"):
        _require_sha256(payload.get(key), key)
    results = payload.get("mock_results")
    if not isinstance(results, Mapping) or set(results.keys()) != {"empty", "wrong", "prohibition", "golden"}:
        raise ManifestValidationError("mock_results must cover exact 4 mock cases")


_VALIDATORS: Final[dict[str, Any]] = {
    "w0": _validate_w0,
    "w1": _validate_w1,
    "verdict": _validate_verdict,
    "split_lock": _validate_split_lock,
    "run_metadata": _validate_run_metadata,
    "seal_manifest": _validate_seal_manifest,
    "four_mock_receipt": _validate_four_mock_receipt,
}


def validate_json_artifact(
    payload: Mapping[str, Any],
    schema_kind: Literal[
        "w0",
        "w1",
        "verdict",
        "split_lock",
        "run_metadata",
        "seal_manifest",
        "four_mock_receipt",
    ],
) -> None:
    """Validate a serialized RQ4 JSON artifact against its frozen schema."""
    if not isinstance(payload, Mapping):
        raise ManifestValidationError("payload must be a mapping")
    validator = _VALIDATORS.get(schema_kind)
    if validator is None:
        raise ManifestValidationError(f"unknown schema_kind={schema_kind!r}")
    validator(payload)


__all__ = [
    "ALLOWED_TIMEOUT_SECS",
    "ARTIFACT_MODALITIES",
    "FAILURE_CATEGORIES",
    "JudgeVerdict",
    "ManifestValidationError",
    "OBJECTIVE_STATUSES",
    "OFFICIAL_11_SUBTASKS",
    "ORIGIN_MODES",
    "RECEIPT_CAPABILITIES",
    "SCHEMA_VERSION",
    "SOURCE_BATCHES",
    "W0Manifest",
    "W1Snapshot",
    "validate_json_artifact",
]
