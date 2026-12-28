"""Read native usage or estimate visible text usage from Cursor transcripts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.harness.user_plugin.host_contracts import HostUsageSnapshot

__all__ = ["CursorUsageReader"]

_TOKEN_FIELDS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "reasoning_tokens",
)
_CJK = re.compile(
    "[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7ff\uf900-\ufaff"
    "\U00020000-\U000323af]"
)


def _model_id(row: Mapping[str, Any]) -> str | None:
    for field in ("model_id", "model"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _native_tokens(usage: object) -> dict[str, int]:
    if not isinstance(usage, Mapping):
        return {}
    return {
        field: value for field in _TOKEN_FIELDS
        if type(value := usage.get(field)) is int and value >= 0
    }


def _visible_text_tokens(message: Mapping[str, Any]) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    cjk_chars = other_chars = 0
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "text":
            continue
        body = block.get("text")
        if isinstance(body, str):
            count = sum(1 for _ in _CJK.finditer(body))
            cjk_chars += count
            other_chars += len(body) - count
    return cjk_chars + (other_chars + 3) // 4


class CursorUsageReader:
    """Discover and read the JSONL logs belonging to a Cursor conversation."""

    host_id = "cursor"

    def discover_logs(
        self,
        *,
        conversation_id: str | None = None,
        transcript_path: str | None = None,
        home: Path | None = None,
    ) -> tuple[Path, ...]:
        if transcript_path:
            explicit = Path(transcript_path)
            if explicit.is_file():
                return (explicit,)
        if not conversation_id or conversation_id in {".", ".."}:
            return ()
        if any(char in conversation_id for char in ("/", "\\", ":", "\0")):
            return ()

        projects = (home or Path.home()) / ".cursor" / "projects"
        primary: list[Path] = []
        fallback: list[Path] = []
        for transcripts in projects.glob("*/agent-transcripts"):
            directory = transcripts / conversation_id
            exact = directory / f"{conversation_id}.jsonl"
            if exact.is_file():
                primary.append(exact)
                continue
            flat = transcripts / exact.name
            if flat.is_file():
                fallback.append(flat)
            else:
                fallback.extend(path for path in directory.glob("*.jsonl") if path.is_file())
        return tuple(sorted(primary or fallback))

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot:
        logs = self.discover_logs(
            conversation_id=conversation_id, transcript_path=transcript_path, home=home,
        )
        totals = dict.fromkeys(_TOKEN_FIELDS, 0)
        per_model: dict[str, dict[str, int]] = {}
        models: set[str] = set()
        unattributed_usage = partial = False
        counts = events = estimated_input = estimated_output = 0
        source_path: str | None = None
        for log in logs:
            try:
                with log.open("rb") as stream:
                    source_path = source_path or str(log)
                    offset = (baseline_offsets or {}).get(str(log), 0)
                    if offset > 0:
                        stream.seek(offset - 1)
                        if stream.read(1) != b"\n":
                            # Discard the remainder of a record that began before the baseline.
                            stream.readline()
                    current_model: str | None = None
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except (ValueError, RecursionError):
                            partial = True
                            continue
                        if not isinstance(row, Mapping):
                            continue
                        message = row.get("message")
                        if not isinstance(message, Mapping):
                            message = {}
                        model = _model_id(row) or _model_id(message)
                        if model:
                            current_model = model
                            models.add(model)
                        usage = _native_tokens(row.get("usage")) or _native_tokens(message.get("usage"))
                        role = row.get("role", message.get("role"))
                        is_message = role in ("user", "assistant") and "content" in message
                        if not (usage or model or is_message):
                            continue
                        events += 1
                        if usage:
                            counts += 1
                            partial |= not {"input_tokens", "output_tokens"}.issubset(usage)
                            unattributed_usage |= current_model is None
                            model_totals = (
                                per_model.setdefault(current_model, {}) if current_model else None
                            )
                            for field, value in usage.items():
                                totals[field] += value
                                if model_totals is not None:
                                    model_totals[field] = model_totals.get(field, 0) + value
                        elif is_message:
                            estimate = _visible_text_tokens(message)
                            partial |= estimate > 0
                            if role == "user":
                                estimated_input += estimate
                            else:
                                estimated_output += estimate
            except OSError:
                partial = True

        common = {
            "host": self.host_id, "conversation_id": conversation_id,
            "model_id": next(iter(models)) if len(models) == 1 else None,
            "source_path": source_path, "events_parsed": events,
        }
        if counts:
            return HostUsageSnapshot(
                **common, **totals, per_model_usage=per_model, measurement_kind="measured",
                usage_coverage="partial" if partial else "full",
                pricing_confidence="unknown" if unattributed_usage else "exact",
            )
        if estimated_input or estimated_output:
            return HostUsageSnapshot(
                **common, input_tokens=estimated_input, output_tokens=estimated_output,
                measurement_kind="estimated", usage_coverage="partial",
                pricing_confidence="estimated",
                metadata={"estimation_method": "transcript_text_conservative"},
            )
        if models:
            return HostUsageSnapshot(
                **common, measurement_kind="measured", usage_coverage="partial",
                pricing_confidence="exact", metadata={"native_usage_records": 0},
            )
        return HostUsageSnapshot(**common)
