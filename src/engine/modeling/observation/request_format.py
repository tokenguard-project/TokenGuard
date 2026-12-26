"""Shared parsing of recorded tool request formats."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from src.engine.modeling.observation.records import PendingCall
from src.engine.modeling.observation.formats import (
    _XML_FIELD,
    _XML_ROOT,
    _cline_xml_parameters,
)


def _get(value: Any, name: str, default: Any = None) -> Any:
    return (
        value.get(name, default)
        if isinstance(value, Mapping)
        else getattr(value, name, default)
    )


def _text(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value)
    return result if result else None


def _parameters(call: PendingCall | Mapping[str, Any]) -> tuple[Any, str]:
    arguments = _get(call, "arguments")
    raw = _get(call, "arguments_raw")
    status_value = _get(call, "argument_status")
    status = str(
        status_value
        if status_value is not None
        else "valid"
        if arguments is not None or raw is not None
        else "missing"
    )
    if isinstance(call, PendingCall):
        if status == "valid":
            return arguments, status
        return (raw if raw is not None else arguments), status
    if raw is None:
        if arguments is None:
            return None, status
        if isinstance(arguments, str) and status != "invalid_json":
            try:
                return json.loads(arguments), "valid"
            except json.JSONDecodeError:
                return arguments, "invalid_json"
        return arguments, status if status != "missing" else "valid"
    if status == "invalid_json":
        return raw, status
    if status == "missing":
        return None, status
    try:
        return json.loads(raw), status
    except (json.JSONDecodeError, TypeError):
        return raw, "invalid_json"


def _mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None
