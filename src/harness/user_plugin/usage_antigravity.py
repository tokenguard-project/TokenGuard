"""Read measured token usage from Antigravity surface transcripts."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from threading import Lock
from typing import Any, BinaryIO

from src.harness.user_plugin.host_contracts import HostUsageSnapshot, UsageCoverage

__all__ = ["AntigravityUsageReader", "detect_antigravity_surface"]

_SURFACES = {"antigravity-cli": "cli", "antigravity": "app", "antigravity-ide": "ide"}
_LOG_PATH = Path(".system_generated", "logs", "transcript.jsonl")
_REQUIRED_TOKENS = ("input_tokens", "cache_read_tokens", "output_tokens")
_OPTIONAL_TOKENS = ("cache_write_tokens", "reasoning_tokens")
_ANCHOR_BYTES = 256


def detect_antigravity_surface(transcript_path: str | Path | None) -> str:
    """Recognize Antigravity directory components in Windows or POSIX paths."""
    if transcript_path is not None:
        for part in reversed(PureWindowsPath(transcript_path).parts):
            if part.lower() in _SURFACES:
                return _SURFACES[part.lower()]
    return "unknown"


def _token_count(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and value >= 0 and value.is_integer():
        return int(value)
    return None


@dataclass(frozen=True)
class _StepUsage:
    model: str | None
    counts: dict[str, int] | None
    complete: bool


def _step_usage(record: dict[str, Any]) -> _StepUsage:
    model = record.get("model")
    model = model.strip() if isinstance(model, str) else ""
    known_model = model if model and model.lower() != "auto" else None
    counts = {}
    complete = known_model is not None
    for key in _REQUIRED_TOKENS + _OPTIONAL_TOKENS:
        value = _token_count(record.get(key, 0 if key in _OPTIONAL_TOKENS else None))
        if value is None:
            if key in _REQUIRED_TOKENS:
                return _StepUsage(known_model, None, False)
            complete = False
        else:
            counts[key] = value
    return _StepUsage(known_model, counts, complete)


def _read_anchors(stream: BinaryIO, position: int) -> tuple[bytes, bytes]:
    stream.seek(0)
    prefix = stream.read(min(position, _ANCHOR_BYTES))
    start = max(0, position - _ANCHOR_BYTES)
    stream.seek(start)
    return prefix, stream.read(position - start)


def _planner_record(line: bytes) -> dict[str, Any] | None:
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if isinstance(record, dict) and record.get("type") == "PLANNER_RESPONSE":
        return record
    return None


@dataclass
class _LogCursor:
    requested_baseline: int
    baseline: int
    identity: tuple[int, int]
    position: int
    size: int = 0
    modified_ns: int = 0
    anchors: tuple[bytes, bytes] = (b"", b"")
    steps: dict[int, _StepUsage] = field(default_factory=dict)
    unindexed_record: bool = False
    trailing_record: tuple[int | None, _StepUsage] | None = None
    skip_baseline_line: bool = False

    def read(self, stream: BinaryIO, size: int) -> None:
        self.trailing_record = None
        stream.seek(self.position)
        while stream.tell() < size:
            line = stream.readline(size - stream.tell())
            terminated = line.endswith(b"\n")
            if terminated:
                self.position = stream.tell()
            if self.skip_baseline_line:
                if not terminated:
                    break
                self.skip_baseline_line = False
                continue
            record = _planner_record(line)
            if record is not None:
                step = record.get("step_index")
                step = step if type(step) is int and step >= 0 else None
                if not terminated:
                    # Accept a complete JSON value at EOF, but re-read it if the
                    # writer appends more bytes before the line terminator.
                    self.trailing_record = (step, _step_usage(record))
                elif step is None:
                    self.unindexed_record = True
                else:
                    self.steps[step] = _step_usage(record)
            if not terminated:
                break
        self.anchors = _read_anchors(stream, self.position)


class AntigravityUsageReader:
    """Incrementally summarize the latest planner usage for each conversation step."""

    host_id = "antigravity"

    def __init__(self) -> None:
        self._cursors: dict[Path, _LogCursor] = {}
        self._lock = Lock()

    def discover_logs(
        self,
        *,
        conversation_id: str | None = None,
        transcript_path: str | Path | None = None,
        home: Path | None = None,
    ) -> tuple[Path, ...]:
        if transcript_path:
            explicit = Path(transcript_path).expanduser()
            if explicit.is_file():
                return (explicit,)

        # A native conversation ID is one directory name on either platform.
        if conversation_id is not None and (
            not conversation_id
            or conversation_id in {".", ".."}
            or any(char in conversation_id for char in "/\\:\0*?[]")
        ):
            return ()
        gemini = (home or Path.home()) / ".gemini"
        paths = []
        for directory in _SURFACES:
            brain = gemini / directory / "brain"
            if conversation_id is None:
                paths.extend(
                    sorted(
                        path for path in brain.glob(f"*/{_LOG_PATH.as_posix()}") if path.is_file()
                    )
                )
            else:
                candidate = brain / conversation_id / _LOG_PATH
                if candidate.is_file():
                    paths.append(candidate)
        return tuple(paths)

    def _read_log(self, path: Path, requested_baseline: int) -> _LogCursor | None:
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                cursor = self._cursors.get(path)
                if cursor is None or cursor.requested_baseline != requested_baseline:
                    baseline = requested_baseline if requested_baseline <= stat.st_size else 0
                elif (
                    cursor.identity != identity
                    or stat.st_size < cursor.size
                    or _read_anchors(stream, cursor.position) != cursor.anchors
                ):
                    baseline = 0
                elif stat.st_size == cursor.size:
                    if stat.st_mtime_ns == cursor.modified_ns:
                        return cursor
                    # A same-size rewrite can alter records between the anchors.
                    baseline = cursor.baseline
                else:
                    baseline = None

                if baseline is not None:
                    cursor = _LogCursor(requested_baseline, baseline, identity, baseline)
                    if baseline:
                        stream.seek(baseline - 1)
                        cursor.skip_baseline_line = stream.read(1) != b"\n"
                assert cursor is not None
                cursor.read(stream, stat.st_size)
                cursor.size = stat.st_size
                cursor.modified_ns = stat.st_mtime_ns
                self._cursors[path] = cursor
                return cursor
        except OSError:
            return None

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | Path | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot:
        paths = self.discover_logs(
            conversation_id=conversation_id,
            transcript_path=transcript_path,
            home=home,
        )
        steps: dict[int, _StepUsage] = {}
        source_path = None
        incomplete = False
        with self._lock:
            # A conversation may have mirrored logs. Prefer the first discovered
            # surface for overlapping steps and retain unique steps from the others.
            for path in paths:
                baseline = max(0, (baseline_offsets or {}).get(str(path), 0))
                cursor = self._read_log(path, baseline)
                if cursor is not None:
                    source_path = source_path or path
                    incomplete |= cursor.unindexed_record
                    if cursor.trailing_record is not None:
                        step, usage = cursor.trailing_record
                        if step is None:
                            incomplete = True
                        else:
                            steps.setdefault(step, usage)
                    for step, usage in cursor.steps.items():
                        steps.setdefault(step, usage)

        totals = dict.fromkeys(_REQUIRED_TOKENS + _OPTIONAL_TOKENS, 0)
        per_model: dict[str, dict[str, int]] = {}
        measured = 0
        unknown_model = False
        for usage in steps.values():
            incomplete |= not usage.complete
            if usage.counts is None:
                continue
            measured += 1
            unknown_model |= usage.model is None
            bucket = (
                per_model.setdefault(usage.model, dict.fromkeys(totals, 0)) if usage.model else None
            )
            for key, count in usage.counts.items():
                totals[key] += count
                if bucket is not None:
                    bucket[key] += count

        coverage: UsageCoverage = "partial" if incomplete else "full" if measured else "missing"
        source_path = source_path or (paths[0] if paths else None)
        return HostUsageSnapshot(
            host=self.host_id,
            conversation_id=conversation_id,
            surface=detect_antigravity_surface(source_path or transcript_path),
            model_id=next(iter(per_model)) if len(per_model) == 1 and not unknown_model else None,
            per_model_usage=per_model,
            usage_coverage=coverage,
            measurement_kind="measured" if measured else "unavailable",
            pricing_confidence="exact" if measured and not unknown_model else "unknown",
            source_path=str(source_path) if source_path is not None else None,
            events_parsed=measured,
            **totals,
        )
