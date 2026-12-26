"""Unified frozen task contract reader, R normalization, and joint judge-code hashing (P0-23, P0-27, P0-28, P1-18)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import manifest_schema
import workspace_packer

FACTORY_DIR: Final[Path] = Path(__file__).resolve().parent
R_EXTRACTION_VERSION: Final[str] = "funnel-498-v1"
ALLOWED_TIMEOUT_SECS: Final[frozenset[int]] = manifest_schema.ALLOWED_TIMEOUT_SECS
VALID_ARTIFACT_MODALITIES: Final[frozenset[str]] = manifest_schema.ARTIFACT_MODALITIES
VALID_EVALUATION_MODES: Final[frozenset[str]] = frozenset({"objective", "rubric"})
DEFAULT_E_TMP_ROOT: Final[Path] = Path(r"E:\rq4-experiments\tmp")

_USER_QUERY_RE: Final[re.Pattern[str]] = re.compile(r"(?is)<user_query>(.*?)</user_query>")
_IDE_SETUP_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)^#+ (?:context from my IDE setup|files mentioned by the user)"
)
_CODEX_REQUEST_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)^#+ My request for Codex:\s*"
)
_TRAILING_HR_RE: Final[re.Pattern[str]] = re.compile(r"(?s)\s*\n---\s*$")
_WIN_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")


def get_e_drive_temp_root() -> Path:
    """Return an E-drive temporary directory on Windows, or OS temp dir on POSIX (P1-24)."""
    if os.name == "nt" and DEFAULT_E_TMP_ROOT.parent.is_dir():
        DEFAULT_E_TMP_ROOT.mkdir(parents=True, exist_ok=True)
        return DEFAULT_E_TMP_ROOT
    fallback = Path(tempfile.gettempdir()) / "rq4-experiments-tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract_r_for_funnel_norm(raw_prompt_r: str) -> str:
    """Extract normalized Turn-1 prompt text matching ``build_funnel_498.py`` rules (P0-23)."""
    mat = _USER_QUERY_RE.search(raw_prompt_r)
    if mat:
        return mat.group(1).strip()
    text = raw_prompt_r
    if _IDE_SETUP_RE.search(text):
        text = _CODEX_REQUEST_SPLIT_RE.split(text)[-1]
    return _TRAILING_HR_RE.sub("", text).strip()


def compute_r_norm_sha256(raw_prompt_r: str) -> str:
    """Compute canonical NFKC + client-wrapper-stripped SHA-256 matching 498 TSV ``R_norm_sha256``."""
    extracted = extract_r_for_funnel_norm(raw_prompt_r)
    norm = " ".join(unicodedata.normalize("NFKC", extracted).lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def default_judge_code_paths() -> tuple[Path, ...]:
    """Return canonical judge dependency files hashed into ``judge_code_sha256`` (P0-27)."""
    candidates = [
        FACTORY_DIR / "content_judges.py",
        FACTORY_DIR / "dev25_judges_ext.py",
    ]
    existing = tuple(p for p in candidates if p.is_file())
    if not existing:
        raise FileNotFoundError(f"no judge code modules found under {FACTORY_DIR}")
    return existing


def compute_judge_code_sha256(code_paths: Sequence[Path] | None = None) -> str:
    """Compute canonical joint SHA-256 over ``content_judges.py`` + ``dev25_judges_ext.py``."""
    paths = tuple(code_paths) if code_paths is not None else default_judge_code_paths()
    if not paths:
        raise ValueError("code_paths must be non-empty")
    per_file: dict[str, str] = {}
    for p in sorted(paths, key=lambda item: item.name):
        if not p.is_file():
            raise FileNotFoundError(f"missing judge code dependency: {p}")
        per_file[p.name] = _file_sha256(p)
    canonical = json.dumps(per_file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_artifact_rel_path(raw: str) -> str:
    """Normalize a relative artifact path while strictly preserving dotfiles (P1-18)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid empty similarity_artifact_path: {raw!r}")
    text = raw.strip().replace("\\", "/")
    if text.startswith("/") or _WIN_DRIVE_RE.match(text):
        raise ValueError(f"absolute similarity_artifact_path forbidden: {raw!r}")
    while text.startswith("./"):
        text = text[2:]
    if not text or text in {".", ".."}:
        raise ValueError(f"invalid similarity_artifact_path: {raw!r}")
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe traversal or empty segment in similarity_artifact_path: {raw!r}")
    return "/".join(parts)


def validate_similarity_artifact_paths(
    paths: Sequence[str] | None, *, modality: str
) -> tuple[str, ...]:
    """Validate and normalize ``similarity_artifact_paths`` for a frozen task contract."""
    if paths is None:
        items: list[str] = []
    elif isinstance(paths, (str, bytes)):
        raise ValueError("similarity_artifact_paths must be a list of relative paths, not str")
    else:
        items = list(paths)

    if modality == "specified_files" and not items:
        raise ValueError("artifact_modality='specified_files' requires non-empty similarity_artifact_paths")

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in items:
        norm = normalize_artifact_rel_path(raw)
        if norm in seen:
            raise ValueError(f"duplicate normalized similarity_artifact_path: {norm!r}")
        seen.add(norm)
        normalized.append(norm)
    return tuple(normalized)


@dataclass(frozen=True)
class FrozenTaskContract:
    """Single-source-of-truth frozen contract consumed by runners, judges, and recompute."""

    task_id: str
    task_bundle_version: str
    w0_tree_sha256: str
    prompt_r_sha256: str
    r_norm_sha256: str
    judge_spec_sha256: str
    judge_code_sha256: str
    evaluation_mode: Literal["objective", "rubric"]
    artifact_modality: Literal[
        "code_diff", "final_response", "specified_files", "response_plus_diff"
    ]
    timeout_sec: int
    similarity_artifact_paths: tuple[str, ...]
    prohibitions: tuple[str, ...]
    origin_mode: Literal["exact", "equivalent"]
    source_trace_path: str | None = None
    source_prompt_line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_bundle_version": self.task_bundle_version,
            "w0_tree_sha256": self.w0_tree_sha256,
            "prompt_r_sha256": self.prompt_r_sha256,
            "r_norm_sha256": self.r_norm_sha256,
            "judge_spec_sha256": self.judge_spec_sha256,
            "judge_code_sha256": self.judge_code_sha256,
            "evaluation_mode": self.evaluation_mode,
            "artifact_modality": self.artifact_modality,
            "timeout_sec": self.timeout_sec,
            "similarity_artifact_paths": list(self.similarity_artifact_paths),
            "prohibitions": list(self.prohibitions),
            "origin_mode": self.origin_mode,
            "source_trace_path": self.source_trace_path,
            "source_prompt_line": self.source_prompt_line,
        }


def load_frozen_task_contract(
    task_dir: Path,
    *,
    verify_tree_sha: bool = True,
    verify_judge_code_sha: bool = True,
) -> FrozenTaskContract:
    """Load and strictly validate a frozen task bundle contract (P0-27, P0-28)."""
    w0_dir = task_dir / "W0"
    judge_pkg = task_dir / "judge_pkg"
    w0_manifest_path = w0_dir / "w0_manifest.json"
    prompt_path = w0_dir / "prompt_R.md"
    judge_spec_path = judge_pkg / "judge_spec.json"

    for req in (w0_manifest_path, prompt_path, judge_spec_path):
        if not req.is_file():
            raise FileNotFoundError(f"missing frozen task contract artifact: {req}")

    w0_data = json.loads(w0_manifest_path.read_text(encoding="utf-8"))
    manifest_schema.validate_json_artifact(w0_data, "w0")
    spec = json.loads(judge_spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"judge_spec.json must be JSON object in {task_dir}")

    task_id = str(w0_data["task_id"])
    if spec.get("task_id") != task_id:
        raise ValueError(f"task_id mismatch between W0 ({task_id}) and judge_spec ({spec.get('task_id')})")

    eval_mode = spec.get("evaluation_mode")
    if eval_mode not in VALID_EVALUATION_MODES:
        raise ValueError(f"invalid evaluation_mode={eval_mode!r} in {task_id}")

    modality = spec.get("artifact_modality")
    if modality not in VALID_ARTIFACT_MODALITIES:
        raise ValueError(f"invalid artifact_modality={modality!r} in {task_id}")
    if w0_data.get("artifact_modality") is not None and w0_data["artifact_modality"] != modality:
        raise ValueError(
            f"artifact_modality mismatch between W0 ({w0_data['artifact_modality']}) and judge_spec ({modality})"
        )

    timeout_sec = spec.get("timeout_sec")
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int) or timeout_sec not in ALLOWED_TIMEOUT_SECS:
        raise ValueError(
            f"invalid timeout_sec={timeout_sec!r} in {task_id}; must be in {sorted(ALLOWED_TIMEOUT_SECS)}"
        )
    if w0_data.get("timeout_sec") is not None and w0_data["timeout_sec"] != timeout_sec:
        raise ValueError(
            f"timeout_sec mismatch between W0 ({w0_data['timeout_sec']}) and judge_spec ({timeout_sec})"
        )

    sim_paths = validate_similarity_artifact_paths(
        spec.get("similarity_artifact_paths"), modality=modality
    )

    prompt_sha = _file_sha256(prompt_path)
    if w0_data.get("prompt_r_sha256") != prompt_sha:
        raise ValueError(f"prompt_r_sha256 mismatch in {task_id}")
    if spec.get("prompt_r_sha256") is not None and spec["prompt_r_sha256"] != prompt_sha:
        raise ValueError(f"judge_spec prompt_r_sha256 mismatch in {task_id}")

    prompt_text = prompt_path.read_text(encoding="utf-8")
    actual_r_norm = compute_r_norm_sha256(prompt_text)
    spec_r_norm = spec.get("r_norm_sha256")
    if not isinstance(spec_r_norm, str) or spec_r_norm != actual_r_norm:
        raise ValueError(
            f"r_norm_sha256 mismatch in {task_id}: spec={spec_r_norm!r} != actual={actual_r_norm!r}"
        )
    if w0_data.get("r_norm_sha256") is not None and w0_data["r_norm_sha256"] != actual_r_norm:
        raise ValueError(f"W0 r_norm_sha256 mismatch in {task_id}")

    w0_sha = str(w0_data["w0_tree_sha256"])
    if verify_tree_sha:
        actual_w0_sha, _ = workspace_packer.compute_tree_manifest(w0_dir / "workspace")
        if actual_w0_sha != w0_sha:
            raise ValueError(f"W0 tree sha mismatch in {task_id}: {actual_w0_sha} != {w0_sha}")

    spec_code_sha = spec.get("judge_code_sha256")
    if not isinstance(spec_code_sha, str) or len(spec_code_sha) != 64:
        raise ValueError(f"missing or invalid judge_code_sha256 in {task_id}")
    if verify_judge_code_sha:
        current_code_sha = compute_judge_code_sha256()
        if spec_code_sha != current_code_sha:
            raise ValueError(
                f"stale judge_code_sha256 in {task_id}: spec={spec_code_sha} != current={current_code_sha}"
            )

    spec_sha = _file_sha256(judge_spec_path)
    return FrozenTaskContract(
        task_id=task_id,
        task_bundle_version=str(w0_data.get("task_bundle_version", manifest_schema.SCHEMA_VERSION)),
        w0_tree_sha256=w0_sha,
        prompt_r_sha256=prompt_sha,
        r_norm_sha256=actual_r_norm,
        judge_spec_sha256=spec_sha,
        judge_code_sha256=spec_code_sha,
        evaluation_mode=eval_mode,
        artifact_modality=modality,
        timeout_sec=timeout_sec,
        similarity_artifact_paths=sim_paths,
        prohibitions=tuple(w0_data.get("prohibitions", ())),
        origin_mode=w0_data["origin_mode"],
        source_trace_path=w0_data.get("source_trace_path"),
        source_prompt_line=w0_data.get("source_prompt_line"),
    )


__all__ = [
    "ALLOWED_TIMEOUT_SECS",
    "DEFAULT_E_TMP_ROOT",
    "FACTORY_DIR",
    "FrozenTaskContract",
    "R_EXTRACTION_VERSION",
    "VALID_ARTIFACT_MODALITIES",
    "VALID_EVALUATION_MODES",
    "compute_judge_code_sha256",
    "compute_r_norm_sha256",
    "default_judge_code_paths",
    "extract_r_for_funnel_norm",
    "get_e_drive_temp_root",
    "load_frozen_task_contract",
    "normalize_artifact_rel_path",
    "validate_similarity_artifact_paths",
]
