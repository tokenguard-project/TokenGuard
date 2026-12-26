"""12 standard top-venue metrics calculator for RQ4 (S1-04).

Strictly follows the Stage 1 dual-reviewed arithmetic closure and boundaries:
- Columns 1-4: full-scope ``M + X`` closure so ``U + C + O == T`` on every row,
  with bucket ``M`` and bucket ``X`` stored separately underneath.
- Column 5: paired total/mean cost savings ratio.
- Column 6: ``main_usage.attempt_count + total_overhead_usage.attempt_count``.
- Columns 8-9: dual ``executed_tool_count`` & ``tool_attempt_count``; ``loop_count``
  per ``(trace_id, actor)`` on executed calls with normalized Windows ``cwd``.
- Column 10: ``shadow_rescan`` count with explicit ``rescan_mode``.
- Column 11: ``timed_out`` remains in completion denominator; ``infra_error`` separate.
- Column 12: frozen ``artifact_modality`` from ``judge_spec.json``; ``r=1`` native
  returns ``None``; dual-empty disallowed by default (``None``); O(min(A,B)) space
  Levenshtein with line fallback above 50,000 chars.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import tarfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.engine.modeling.metrics.rq4_accounting import TrajectorySummary
from src.engine.modeling.tool_action_identity import canonical_command_text

__all__ = [
    "Run12Metrics",
    "canonical_tool_call_signature",
    "compute_loop_count",
    "compute_run_12_metrics",
    "normalized_levenshtein_similarity",
    "normalized_levenshtein_similarity_detailed",
    "serialize_run_artifact",
]

_TOOL_NAME_SYNONYMS: dict[str, str] = {
    "bash": "bash",
    "shell": "bash",
    "shell_command": "bash",
    "local_shell_call": "bash",
    "run_command": "bash",
    "execute_command": "bash",
    "read": "read",
    "read_file": "read",
    "view_file": "read",
    "cat": "read",
    "edit": "edit",
    "edit_file": "edit",
    "apply_patch": "edit",
    "str_replace": "edit",
    "replace_file_content": "edit",
    "write": "write",
    "write_file": "write",
    "create_file": "write",
    "grep": "grep",
    "search": "grep",
    "grep_search": "grep",
    "ripgrep": "grep",
    "glob": "glob",
    "find_files": "glob",
    "list_dir": "glob",
}

_PATH_KEYS = frozenset(
    {
        "file_path",
        "filepath",
        "path",
        "target",
        "target_file",
        "directory",
        "cwd",
    }
)
_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):(/.*)?$")
_DIFF_INDEX_RE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: \d+)?$")
_VALID_ARTIFACT_MODALITIES = frozenset(
    {"code_diff", "final_response", "response_plus_diff", "specified_files"}
)


@dataclass(frozen=True)
class Run12Metrics:
    """Complete 12-metric vector plus M/X sub-buckets for one trajectory run."""

    run_id: str
    task_id: str
    framework: str
    arm: str
    repeat_idx: int
    # Full-scope M + X paper columns 1-4
    uncached_input_display: int | None
    non_cached_input_tokens: int | None
    cache_write_tokens: int | None
    cache_read_tokens: int | None
    output_tokens: int | None
    net_total_tokens: int | None
    tool_overhead_tokens: int | None
    # Column 5-7
    net_cost_usd: float | None
    cost_savings_pct: float | None
    interaction_turns: int
    host_llm_turns: int
    tool_llm_turns: int
    wall_time_sec: float | None
    # Columns 8-10
    executed_tool_count: int
    tool_attempt_count: int
    loop_count: int
    loop_count_initiated: int
    unnecessary_events_count: int
    # Columns 11-12
    completed: bool
    binary_completed: bool | None
    output_similarity_pct: float | None
    similarity_granularity: Literal["char", "line", "na"]
    # Explicit M and X underlying buckets & diagnostic provenance
    main_non_cached_input_tokens: int | None = None
    main_cache_write_tokens: int | None = None
    main_cache_read_tokens: int | None = None
    main_output_tokens: int | None = None
    main_total_tokens: int | None = None
    overhead_non_cached_input_tokens: int | None = None
    overhead_cache_write_tokens: int | None = None
    overhead_cache_read_tokens: int | None = None
    overhead_output_tokens: int | None = None
    rescan_mode: str = "structure_only"
    timed_out: bool = False
    infra_error: bool = False
    artifact_modality: str | None = None
    both_empty_excluded_count: int = 0
    similarity_granularity_detail: Literal[
        "char_exact", "line_exact", "chunk_approx", "na"
    ] = "na"


def _normalize_path_like(raw: str, *, strip_dot_slash: bool = True) -> str:
    text = raw.strip().replace("\\", "/")
    if strip_dot_slash:
        while text.startswith("./"):
            text = text[2:]
    match = _WINDOWS_DRIVE_RE.match(text)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2) or ""
        text = f"{drive}:{rest}"
    if len(text) > 1 and not (len(text) == 3 and text.endswith(":/")):
        text = text.rstrip("/")
    return text


def _normalize_relative_artifact_path(raw: str) -> str:
    """Normalize a relative artifact path without corrupting leading-dot names."""
    if not isinstance(raw, str):
        raise ValueError(f"invalid_artifact_path:{raw!r}")
    if not raw.strip():
        raise ValueError(f"invalid_artifact_path:{raw!r}")
    if "\x00" in raw:
        raise ValueError(f"invalid_artifact_path:{raw!r}")
    s = raw.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if s.startswith("/") or _WINDOWS_DRIVE_RE.match(s):
        raise ValueError(f"invalid_artifact_path:{raw!r}")
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        raise ValueError(f"invalid_artifact_path:drive_path:{raw!r}")
    segments: list[str] = []
    for seg in s.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ValueError(f"invalid_artifact_path:{raw!r}")
        segments.append(seg)
    normalized = "/".join(segments)
    if not normalized or normalized == ".":
        raise ValueError(f"invalid_artifact_path:{raw!r}")
    return normalized


def _normalize_args_value(value: Any, *, key_name: str | None = None) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _normalize_args_value(v, key_name=str(k).casefold())
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_args_value(item) for item in value]
    if isinstance(value, str) and key_name in _PATH_KEYS:
        return _normalize_path_like(value)
    return value


def canonical_tool_call_signature(
    event: Mapping[str, Any], *, dialect: str = ""
) -> str:
    """Compute canonical SHA-256 signature for loop detection."""
    _ = dialect
    raw_name = str(
        event.get("tool_name_raw")
        or event.get("tool_name")
        or event.get("name")
        or ""
    ).strip()
    canonical_name = _TOOL_NAME_SYNONYMS.get(
        raw_name.casefold(), raw_name.casefold()
    )

    arg_status = event.get("argument_status")
    raw_args = event.get("arguments")
    if not isinstance(raw_args, Mapping) and arg_status not in (None, "valid"):
        fallback = str(event.get("arguments_raw") or "").strip()
        digest = hashlib.sha256(fallback.encode("utf-8")).hexdigest()
        return f"{canonical_name}:{digest}"

    args_map = raw_args if isinstance(raw_args, Mapping) else {}
    cwd_raw = event.get("cwd") or args_map.get("cwd")
    norm_cwd = (
        _normalize_path_like(cwd_raw, strip_dot_slash=False)
        if isinstance(cwd_raw, str) and cwd_raw.strip()
        else ""
    )

    if canonical_name == "bash" or "command" in args_map or "cmd" in args_map:
        cmd_raw = args_map.get("command")
        if not isinstance(cmd_raw, str):
            cmd_raw = args_map.get("cmd")
        if isinstance(cmd_raw, str):
            payload_obj: dict[str, Any] = {
                "command": canonical_command_text(cmd_raw),
            }
            if norm_cwd:
                payload_obj["cwd"] = norm_cwd
            serialized = json.dumps(
                payload_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            return f"{canonical_name}:{digest}"

    norm_args = _normalize_args_value(args_map)
    if norm_cwd and isinstance(norm_args, dict) and "cwd" not in norm_args:
        norm_args["cwd"] = norm_cwd
    serialized = json.dumps(
        norm_args, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{canonical_name}:{digest}"


def _event_actor(ev: Mapping[str, Any]) -> str:
    ref = ev.get("source_ref")
    if isinstance(ref, Mapping):
        actor = ref.get("actor")
        if isinstance(actor, str) and actor.strip():
            return actor.strip()
    actor = ev.get("actor")
    if isinstance(actor, str) and actor.strip():
        return actor.strip()
    return "main"


def compute_loop_count(
    events: Sequence[Mapping[str, Any]],
    *,
    dialect: str = "",
    exclude_denied_call_ids: frozenset[str] = frozenset(),
    respect_denied_flag: bool = True,
) -> int:
    """Compute ``sum_{c_i >= 2} (c_i - 1)`` scoped per ``(trace_id, actor)``."""
    executed_ids = {
        str(ev["call_id"])
        for ev in events
        if ev.get("kind") == "tool_result"
        and isinstance(ev.get("call_id"), str)
        and ev.get("call_id")
        and ev.get("status") != "denied"
    }
    counts_by_stream: dict[tuple[str, str], Counter[str]] = {}
    for ev in events:
        if ev.get("kind") != "tool_call":
            continue
        cid = ev.get("call_id")
        cid_str = str(cid) if isinstance(cid, str) else ""
        if respect_denied_flag and (
            (ev.get("denied_before_start") is True and cid_str not in executed_ids)
            or (cid_str and cid_str in exclude_denied_call_ids and cid_str not in executed_ids)
        ):
            continue
        stream_key = (str(ev.get("trace_id") or ""), _event_actor(ev))
        sig = canonical_tool_call_signature(ev, dialect=dialect)
        counts_by_stream.setdefault(stream_key, Counter())[sig] += 1

    total_loops = 0
    for counter in counts_by_stream.values():
        total_loops += sum(c - 1 for c in counter.values() if c >= 2)
    return total_loops


def _preprocess_similarity_text(text: str) -> str:
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _trim_common_prefix_suffix(
    seq_a: Sequence[Any], seq_b: Sequence[Any]
) -> tuple[Sequence[Any], Sequence[Any]]:
    """Strip identical prefix and suffix elements without changing edit distance."""
    start = 0
    end_a = len(seq_a)
    end_b = len(seq_b)
    while start < end_a and start < end_b and seq_a[start] == seq_b[start]:
        start += 1
    while end_a > start and end_b > start and seq_a[end_a - 1] == seq_b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    return seq_a[start:end_a], seq_b[start:end_b]


def _levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    seq_a, seq_b = _trim_common_prefix_suffix(seq_a, seq_b)
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    m = len(seq_b)
    if m == 0:
        return len(seq_a)
    if len(seq_a) * m > 10_000:
        # Exact Myers bit-parallel global edit distance using C-backed Python bigints.
        peq: dict[Any, int] = {}
        for idx, item_b in enumerate(seq_b):
            peq[item_b] = peq.get(item_b, 0) | (1 << idx)
        full_mask = (1 << m) - 1
        high_bit = 1 << (m - 1)
        pv = full_mask
        mv = 0
        score = m
        for item_a in seq_a:
            eq = peq.get(item_a, 0)
            xv = eq | mv
            xh = ((((eq & pv) + pv) ^ pv) | eq) & full_mask
            ph = (mv | (full_mask ^ (xh | pv))) & full_mask
            mh = pv & xh
            if ph & high_bit:
                score += 1
            elif mh & high_bit:
                score -= 1
            ph = ((ph << 1) | 1) & full_mask
            mh = (mh << 1) & full_mask
            pv = (mh | (full_mask ^ (xv | ph))) & full_mask
            mv = ph & xv
        return score

    prev = list(range(m + 1))
    for item_a in seq_a:
        curr = [prev[0] + 1]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_levenshtein_similarity_detailed(
    text_a: str,
    text_b: str,
    *,
    max_char_len: int = 50_000,
    allow_both_empty: bool = False,
) -> tuple[
    float | None, Literal["char_exact", "line_exact", "chunk_approx", "na"]
]:
    """Compute normalized Levenshtein similarity with an explicit granularity tag."""
    a = _preprocess_similarity_text(text_a)
    b = _preprocess_similarity_text(text_b)
    if not a and not b:
        return (100.0, "char_exact") if allow_both_empty else (None, "na")
    if not a or not b:
        return 0.0, "char_exact"

    max_len = max(len(a), len(b))
    if max_len > max_char_len or max_len > 200_000:
        lines_a = a.split("\n")
        lines_b = b.split("\n")
        if lines_a == lines_b:
            return 100.0, "line_exact"
        trimmed_a, trimmed_b = _trim_common_prefix_suffix(lines_a, lines_b)
        denom = max(len(lines_a), len(lines_b))
        granularity: Literal["line_exact", "chunk_approx"] = "line_exact"
        if not trimmed_a or not trimmed_b:
            dist = max(len(trimmed_a), len(trimmed_b))
        elif min(len(trimmed_a), len(trimmed_b)) > 20_000 and len(trimmed_a) * len(trimmed_b) > 50_000_000:
            # Cap extreme symmetric multi-million-line pairs while running exact Myers on normal/asymmetric pairs.
            granularity = "chunk_approx"
            target_cells = 1_000_000
            block_size = max(1, math.ceil(math.sqrt((len(trimmed_a) * len(trimmed_b)) / target_cells)))
            blocks_a = [tuple(trimmed_a[i : i + block_size]) for i in range(0, len(trimmed_a), block_size)]
            blocks_b = [tuple(trimmed_b[i : i + block_size]) for i in range(0, len(trimmed_b), block_size)]
            block_dist = _levenshtein_distance(blocks_a, blocks_b)
            dist = min(max(len(trimmed_a), len(trimmed_b)), block_dist * block_size)
        else:
            dist = _levenshtein_distance(trimmed_a, trimmed_b)
        return max(0.0, (1.0 - dist / denom) * 100.0), granularity

    if a == b:
        return 100.0, "char_exact"
    dist = _levenshtein_distance(a, b)
    return max(0.0, (1.0 - dist / max_len) * 100.0), "char_exact"


def normalized_levenshtein_similarity(
    text_a: str,
    text_b: str,
    *,
    max_char_len: int = 50_000,
    allow_both_empty: bool = False,
    detailed: bool = False,
) -> tuple[float | None, Literal["char", "line", "na"]] | tuple[
    float | None, Literal["char_exact", "line_exact", "chunk_approx", "na"]
]:
    """Compute normalized Levenshtein similarity in ``[0.0, 100.0]``."""
    score, granularity = normalized_levenshtein_similarity_detailed(
        text_a,
        text_b,
        max_char_len=max_char_len,
        allow_both_empty=allow_both_empty,
    )
    if detailed:
        return score, granularity
    if granularity == "char_exact":
        return score, "char"
    if granularity in ("line_exact", "chunk_approx"):
        return score, "line"
    return score, "na"


def _summarize_similarity_granularity(
    grans: Sequence[Literal["char_exact", "line_exact", "chunk_approx", "na"]],
) -> tuple[
    Literal["char", "line", "na"],
    Literal["char_exact", "line_exact", "chunk_approx", "na"],
]:
    if "chunk_approx" in grans:
        return "line", "chunk_approx"
    if "line_exact" in grans:
        return "line", "line_exact"
    if "char_exact" in grans:
        return "char", "char_exact"
    return "na", "na"


def _normalize_patch_text(patch_text: str) -> str:
    lines: list[str] = []
    for line in patch_text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        if _DIFF_INDEX_RE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _decode_b64_artifact_text(
    value: Any, *, strict: bool = False, artifact_key: str = ""
) -> str | None:
    if not isinstance(value, str):
        if strict:
            raise ValueError(f"invalid_base64_artifact:{artifact_key}")
        return None
    cleaned = re.sub(r"[ \t\r\n\f\v]", "", value)
    try:
        raw_bytes = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        if strict:
            raise ValueError(f"invalid_base64_artifact:{artifact_key}") from exc
        return None
    return raw_bytes.decode("utf-8", errors="replace")


def serialize_run_artifact(
    run_dir: Path,
    *,
    judge_spec: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> str:
    """Extract deterministic output artifact using frozen ``artifact_modality``."""
    w1_dir = run_dir / "W1"
    resolved_run_dir = run_dir.resolve()
    resolved_w1_dir = w1_dir.resolve()
    if not resolved_w1_dir.is_relative_to(resolved_run_dir):
        raise ValueError(f"artifact_path_escapes_root:{w1_dir.name}")

    def _ensure_within_w1(path: Path, label: str) -> Path:
        resolved = path.resolve()
        if (
            not resolved.is_relative_to(resolved_w1_dir)
            or not resolved.is_relative_to(resolved_run_dir)
        ):
            raise ValueError(f"artifact_path_escapes_root:{label}")
        return resolved

    spec = judge_spec if isinstance(judge_spec, Mapping) else {}
    modality = spec.get("artifact_modality")
    spec_paths = spec.get("similarity_artifact_paths")

    if modality is None:
        if (
            isinstance(spec_paths, Sequence)
            and not isinstance(spec_paths, (str, bytes))
            and len(spec_paths) > 0
        ):
            modality = "specified_files"
        elif strict:
            raise ValueError("missing_frozen_artifact_modality")
    if modality is not None and (
        not isinstance(modality, str) or modality not in _VALID_ARTIFACT_MODALITIES
    ):
        if strict:
            raise ValueError(f"unknown_artifact_modality:{modality!r}")

    def _read_patch() -> str:
        p = w1_dir / "delta.patch"
        if p.exists() or p.is_symlink():
            resolved_p = _ensure_within_w1(p, "delta.patch")
            if resolved_p.is_file():
                return _normalize_patch_text(
                    resolved_p.read_text(encoding="utf-8", errors="replace")
                )
        if strict:
            raise FileNotFoundError(f"missing_artifact_file:{p}")
        return ""

    def _read_response() -> str:
        p = w1_dir / "final_response.md"
        if p.exists() or p.is_symlink():
            resolved_p = _ensure_within_w1(p, "final_response.md")
            if resolved_p.is_file():
                return resolved_p.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
        if strict:
            raise FileNotFoundError(f"missing_artifact_file:{p}")
        return ""

    if modality == "specified_files" or (
        modality is None
        and isinstance(spec_paths, Sequence)
        and not isinstance(spec_paths, (str, bytes))
    ):
        if (
            not isinstance(spec_paths, Sequence)
            or isinstance(spec_paths, (str, bytes))
            or len(spec_paths) == 0
        ):
            if strict:
                raise ValueError("missing_similarity_artifact_paths")
            return ""
        workspace_dir = w1_dir / "workspace"
        if workspace_dir.exists() or workspace_dir.is_symlink():
            _ensure_within_w1(workspace_dir, "workspace")
        delta_b64: dict[str, Any] = {}
        bundle_name: str | None = None
        delta_path = w1_dir / "delta_state.json"
        if delta_path.exists() or delta_path.is_symlink():
            resolved_delta = _ensure_within_w1(delta_path, "delta_state.json")
            if resolved_delta.is_file():
                try:
                    delta_raw_text = resolved_delta.read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    delta_raw_text = None
                if delta_raw_text is not None:
                    try:
                        loaded_delta = json.loads(delta_raw_text)
                    except json.JSONDecodeError as exc:
                        if strict:
                            raise ValueError("malformed_delta_state_json") from exc
                        loaded_delta = None
                    if isinstance(loaded_delta, Mapping):
                        raw_file_bytes = loaded_delta.get("file_bytes_b64")
                        if isinstance(raw_file_bytes, Mapping):
                            for k, v in raw_file_bytes.items():
                                norm_key = _normalize_relative_artifact_path(k)
                                if norm_key in delta_b64:
                                    prev_value = delta_b64[norm_key]
                                    prev_decoded = _decode_b64_artifact_text(
                                        prev_value,
                                        strict=strict,
                                        artifact_key=norm_key,
                                    )
                                    curr_decoded = _decode_b64_artifact_text(
                                        v, strict=strict, artifact_key=norm_key
                                    )
                                    if (
                                        prev_value != v
                                        or prev_decoded != curr_decoded
                                    ):
                                        raise ValueError(
                                            "artifact_source_conflict:"
                                            f"delta_b64:{norm_key}"
                                        )
                                    continue
                                delta_b64[norm_key] = v
                        raw_bundle = loaded_delta.get("bundle_file")
                        if isinstance(raw_bundle, str) and raw_bundle.strip():
                            bundle_name = raw_bundle.strip()
        if bundle_name is None:
            default_bundle = w1_dir / "delta_added.tar.gz"
            if default_bundle.exists() or default_bundle.is_symlink():
                bundle_name = "delta_added.tar.gz"
        bundle_path: Path | None = None
        if bundle_name is not None:
            try:
                norm_bundle = _normalize_relative_artifact_path(bundle_name)
            except ValueError:
                if strict:
                    raise
                norm_bundle = None
            if norm_bundle is not None:
                candidate_bundle = w1_dir / norm_bundle
                if candidate_bundle.exists() or candidate_bundle.is_symlink():
                    resolved_bundle = _ensure_within_w1(
                        candidate_bundle, norm_bundle
                    )
                    if resolved_bundle.is_file():
                        bundle_path = resolved_bundle

        tar_index: dict[str, tarfile.TarInfo] | None = None
        tar_handle: tarfile.TarFile | None = None

        def _read_tar_member_bytes(
            tf: tarfile.TarFile, member: tarfile.TarInfo
        ) -> bytes | None:
            try:
                extracted = tf.extractfile(member)
                if extracted is None:
                    return None
                return extracted.read()
            except (tarfile.TarError, OSError, EOFError):
                return None

        def _load_tar_index() -> dict[str, tarfile.TarInfo]:
            nonlocal tar_index, tar_handle
            if tar_index is not None:
                return tar_index
            tar_index = {}
            if bundle_path is None:
                return tar_index
            try:
                tar_handle = tarfile.open(bundle_path, "r:*")
                for member in tar_handle.getmembers():
                    if not member.isfile():
                        continue
                    try:
                        norm_member = _normalize_relative_artifact_path(member.name)
                    except ValueError:
                        continue
                    if norm_member in tar_index:
                        prev_bytes = _read_tar_member_bytes(
                            tar_handle, tar_index[norm_member]
                        )
                        curr_bytes = _read_tar_member_bytes(tar_handle, member)
                        if prev_bytes != curr_bytes:
                            raise ValueError(
                                f"artifact_source_conflict:tar:{norm_member}"
                            )
                        continue
                    tar_index[norm_member] = member
            except (tarfile.TarError, OSError):
                tar_index = {}
                if tar_handle is not None:
                    try:
                        tar_handle.close()
                    except OSError:
                        pass
                    tar_handle = None
            return tar_index

        def _read_tar_entry(norm_rel: str) -> str | None:
            index = _load_tar_index()
            member = index.get(norm_rel)
            if member is None or tar_handle is None:
                return None
            raw_bytes = _read_tar_member_bytes(tar_handle, member)
            if raw_bytes is None:
                return None
            return raw_bytes.decode("utf-8", errors="replace")

        chunks: list[str] = []
        try:
            for rel in sorted(str(x) for x in spec_paths):
                norm_rel = _normalize_relative_artifact_path(rel)
                sources: list[str] = []
                for base in (workspace_dir, w1_dir):
                    candidate = base / norm_rel
                    if candidate.exists() or candidate.is_symlink():
                        resolved_candidate = _ensure_within_w1(
                            candidate, norm_rel
                        )
                        if resolved_candidate.is_file():
                            sources.append(
                                resolved_candidate.read_bytes().decode(
                                    "utf-8", errors="replace"
                                )
                            )
                if norm_rel in delta_b64:
                    decoded = _decode_b64_artifact_text(
                        delta_b64[norm_rel], strict=strict, artifact_key=norm_rel
                    )
                    if decoded is not None:
                        sources.append(decoded)
                tar_text = _read_tar_entry(norm_rel)
                if tar_text is not None:
                    sources.append(tar_text)
                if sources:
                    found_text = sources[0]
                    if any(other != found_text for other in sources[1:]):
                        raise ValueError(
                            f"artifact_source_conflict:multi_source:{norm_rel}"
                        )
                else:
                    found_text = None
                if found_text is None:
                    if strict:
                        raise FileNotFoundError(
                            f"missing_specified_artifact:{norm_rel}"
                        )
                    continue
                chunks.append(f"=== {rel} ===\n{found_text}")
        finally:
            if tar_handle is not None:
                try:
                    tar_handle.close()
                except OSError:
                    pass
        return "\n".join(chunks).strip()

    if modality == "code_diff":
        return _read_patch()

    if modality == "final_response":
        return _read_response()

    if modality == "response_plus_diff":
        resp = _read_response()
        patch = _read_patch()
        if not resp and not patch:
            return ""
        return f"{resp}\n---DIFF---\n{patch}".strip()

    # Legacy fallback only when judge_spec lacks frozen artifact_modality and strict=False
    patch = _read_patch()
    if patch:
        return patch
    return _read_response()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def compute_run_12_metrics(
    run_dir: Path,
    *,
    summary: TrajectorySummary,
    shadow_rescan: Mapping[str, Any],
    wall_time_sec: float | None = None,
    baseline_artifact_text: str | None = None,
    baseline_artifacts: Sequence[str] = (),
    peer_artifacts: Sequence[str] = (),
    is_native_baseline: bool = False,
    baseline_cost_usd: float | None = None,
    judge_spec: Mapping[str, Any] | None = None,
    arm: str = "",
    run_id: str = "",
    timed_out: bool = False,
    infra_error: bool = False,
    allow_both_empty: bool = False,
) -> Run12Metrics:
    """Compute all 12 standard venue metrics for one run directory."""
    telemetry_dir = run_dir / "telemetry"
    events = _read_jsonl(telemetry_dir / "events.jsonl")
    denied_rows = _read_jsonl(telemetry_dir / "denied_attempts.jsonl")

    m = summary.main_usage
    x = summary.total_overhead_usage

    m_known = bool(m.usage_known)
    x_has_attempts = x.attempt_count > 0
    x_known = (not x_has_attempts) or bool(x.usage_known)
    all_usage_known = m_known and x_known

    # When read_applicable=False (e.g. non-cached auxiliary models), rq4_accounting
    # already folds cache_read_tokens=0 with usage_known=True, read_known=False.
    # Only usage_known=False should propagate None to total/cache columns.
    if m_known:
        m_nc = m.non_cached_input_tokens
        m_cw = m.cache_write_tokens
        m_cr = m.cache_read_tokens
        m_out = m.output_tokens
        m_tot = m.total_tokens
    else:
        m_nc = m_cw = m_cr = m_out = m_tot = None

    if x_has_attempts and x_known:
        x_nc = x.non_cached_input_tokens
        x_cw = x.cache_write_tokens
        x_cr = x.cache_read_tokens
        x_out = x.output_tokens
        x_tot = x.total_tokens
    elif not x_has_attempts:
        x_nc = x_cw = x_cr = x_out = x_tot = 0
    else:
        x_nc = x_cw = x_cr = x_out = x_tot = None

    if all_usage_known and m_nc is not None and m_cw is not None and x_nc is not None and x_cw is not None and m_out is not None and x_out is not None:
        nc_total: int | None = m_nc + x_nc
        cw_total: int | None = m_cw + x_cw
        uncached_display: int | None = (m_nc + m_cw) + (x_nc + x_cw)
        out_total: int | None = m_out + x_out
    else:
        nc_total = cw_total = uncached_display = out_total = None

    if all_usage_known and m_cr is not None and x_cr is not None:
        cr_total: int | None = m_cr + x_cr
    else:
        cr_total = None

    if (
        uncached_display is not None
        and cr_total is not None
        and out_total is not None
    ):
        net_total_tokens: int | None = uncached_display + cr_total + out_total
    else:
        net_total_tokens = None

    net_cost_usd = summary.net_total_cost_usd
    cost_savings_pct: float | None = None
    if (
        not is_native_baseline
        and baseline_cost_usd is not None
        and baseline_cost_usd > 0
        and net_cost_usd is not None
    ):
        cost_savings_pct = (
            (baseline_cost_usd - net_cost_usd) / baseline_cost_usd * 100.0
        )

    host_turns = m.attempt_count
    tool_turns = x.attempt_count
    interaction_turns = host_turns + tool_turns

    executed_result_ids = {
        str(ev["call_id"])
        for ev in events
        if ev.get("kind") == "tool_result"
        and isinstance(ev.get("call_id"), str)
        and ev.get("call_id")
        and ev.get("status") != "denied"
    }
    denied_ids = frozenset(
        str(row[k])
        for row in denied_rows
        if row.get("denied_before_start", True) is True
        for k in ("call_id", "original_call_id")
        if isinstance(row.get(k), str) and row.get(k) and str(row[k]) not in executed_result_ids
    )
    tool_calls = [ev for ev in events if ev.get("kind") == "tool_call"]
    native_call_ids = {
        str(ev[k])
        for ev in tool_calls
        for k in ("call_id", "original_call_id")
        if isinstance(ev.get(k), str) and ev.get(k)
    }
    default_trace_id = next(
        (str(ev["trace_id"]) for ev in events if isinstance(ev.get("trace_id"), str) and ev.get("trace_id")),
        run_id or run_dir.name,
    )
    denied_only_calls: list[dict[str, Any]] = []
    seen_denied_only_ids: set[str] = set()
    for row in denied_rows:
        if row.get("denied_before_start", True) is not True:
            continue
        cid = str(row.get("call_id") or "")
        orig = str(row.get("original_call_id") or "")
        if (cid and (cid in native_call_ids or cid in executed_result_ids or cid in seen_denied_only_ids)) or (
            orig and (orig in native_call_ids or orig in executed_result_ids or orig in seen_denied_only_ids)
        ):
            continue
        key_id = cid or orig
        if not key_id:
            continue
        seen_denied_only_ids.add(key_id)
        raw_args = row.get("raw_arguments")
        args_dict = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        args_raw = (
            raw_args
            if isinstance(raw_args, str)
            else json.dumps(args_dict, ensure_ascii=False, sort_keys=True)
        )
        denied_only_calls.append(
            {
                "trace_id": str(row.get("trace_id") or default_trace_id),
                "kind": "tool_call",
                "call_id": key_id,
                "tool_name_raw": str(row.get("tool_name") or ""),
                "arguments": args_dict,
                "arguments_raw": args_raw,
                "argument_status": "valid",
                "denied_before_start": True,
                "cwd": row.get("cwd"),
                "source_ref": {"actor": str(row.get("actor") or "main")},
            }
        )

    tool_attempt_count = len(tool_calls) + len(denied_only_calls)
    executed_tool_count = sum(
        1
        for ev in tool_calls
        if not (
            (ev.get("denied_before_start") is True and str(ev.get("call_id") or "") not in executed_result_ids)
            or (isinstance(ev.get("call_id"), str) and str(ev["call_id"]) in denied_ids)
        )
    )
    loop_count = compute_loop_count(
        events, exclude_denied_call_ids=denied_ids, respect_denied_flag=True
    )
    loop_count_initiated = compute_loop_count(
        events + denied_only_calls, exclude_denied_call_ids=frozenset(), respect_denied_flag=False
    )

    subtype_counts = shadow_rescan.get("subtype_counts")
    unnecessary_events_count = (
        sum(int(v) for v in subtype_counts.values())
        if isinstance(subtype_counts, Mapping)
        else 0
    )
    raw_mode = str(shadow_rescan.get("mode") or "structure_only")
    rescan_mode = "structure_only" if raw_mode == "structure-only" else raw_mode

    completed = bool(summary.completed)
    binary_completed = summary.passed
    if timed_out and not infra_error:
        completed = True
        binary_completed = False

    modality = (
        str(judge_spec.get("artifact_modality"))
        if isinstance(judge_spec, Mapping) and judge_spec.get("artifact_modality")
        else None
    )
    both_empty_excluded = 0
    sim_pct: float | None = None
    sim_gran: Literal["char", "line", "na"] = "na"
    sim_gran_detail: Literal[
        "char_exact", "line_exact", "chunk_approx", "na"
    ] = "na"

    if is_native_baseline:
        if len(peer_artifacts) >= 2:
            scores: list[float] = []
            grans: list[
                Literal["char_exact", "line_exact", "chunk_approx", "na"]
            ] = []
            for i in range(len(peer_artifacts)):
                for j in range(i + 1, len(peer_artifacts)):
                    s, g = normalized_levenshtein_similarity_detailed(
                        peer_artifacts[i],
                        peer_artifacts[j],
                        allow_both_empty=allow_both_empty,
                    )
                    if s is None:
                        both_empty_excluded += 1
                    else:
                        scores.append(s)
                        grans.append(g)
            if scores:
                sim_pct = sum(scores) / len(scores)
                sim_gran, sim_gran_detail = _summarize_similarity_granularity(grans)
    else:
        targets = (
            list(baseline_artifacts)
            if baseline_artifacts
            else ([baseline_artifact_text] if baseline_artifact_text is not None else [])
        )
        if targets:
            my_artifact = serialize_run_artifact(run_dir, judge_spec=judge_spec)
            scores = []
            grans = []
            for t in targets:
                s, g = normalized_levenshtein_similarity_detailed(
                    my_artifact, t, allow_both_empty=allow_both_empty
                )
                if s is None:
                    both_empty_excluded += 1
                else:
                    scores.append(s)
                    grans.append(g)
            if scores:
                sim_pct = sum(scores) / len(scores)
                sim_gran, sim_gran_detail = _summarize_similarity_granularity(grans)

    return Run12Metrics(
        run_id=run_id or run_dir.name,
        task_id=summary.task_id,
        framework=summary.harness,
        arm=arm,
        repeat_idx=summary.repeat_idx,
        uncached_input_display=uncached_display,
        non_cached_input_tokens=nc_total,
        cache_write_tokens=cw_total,
        cache_read_tokens=cr_total,
        output_tokens=out_total,
        net_total_tokens=net_total_tokens,
        tool_overhead_tokens=x_tot,
        net_cost_usd=net_cost_usd,
        cost_savings_pct=cost_savings_pct,
        interaction_turns=interaction_turns,
        host_llm_turns=host_turns,
        tool_llm_turns=tool_turns,
        wall_time_sec=round(wall_time_sec, 2) if wall_time_sec is not None else None,
        executed_tool_count=executed_tool_count,
        tool_attempt_count=tool_attempt_count,
        loop_count=loop_count,
        loop_count_initiated=loop_count_initiated,
        unnecessary_events_count=unnecessary_events_count,
        completed=completed,
        binary_completed=binary_completed,
        output_similarity_pct=sim_pct,
        similarity_granularity=sim_gran,
        main_non_cached_input_tokens=m_nc,
        main_cache_write_tokens=m_cw,
        main_cache_read_tokens=m_cr,
        main_output_tokens=m_out,
        main_total_tokens=m_tot,
        overhead_non_cached_input_tokens=x_nc,
        overhead_cache_write_tokens=x_cw,
        overhead_cache_read_tokens=x_cr,
        overhead_output_tokens=x_out,
        rescan_mode=rescan_mode,
        timed_out=timed_out,
        infra_error=infra_error,
        artifact_modality=modality,
        both_empty_excluded_count=both_empty_excluded,
        similarity_granularity_detail=sim_gran_detail,
    )
