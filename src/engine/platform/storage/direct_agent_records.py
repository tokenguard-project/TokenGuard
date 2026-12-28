"""Neutral read-only compatibility boundary for legacy direct agent records.

Historic TaoWork diagnostic rows remain physically backed by the existing ORM
model, but active business code must reach them only through this module.
It performs physical table aliasing, historic source constants, and read-only
classification only: no database writes, no routers, no tasks, no graph
building, no process or network access.
"""

from __future__ import annotations

from typing import Literal

from src.engine.platform.storage.models import TaoWorkDiagnosticEvent

LEGACY_DIRECT_SOURCE = "taowork_diagnostics"

DirectAgentEventRecord = TaoWorkDiagnosticEvent

LegacyRecordClass = Literal["LEGACY_READ_ONLY", "NOT_LEGACY"]

LEGACY_READ_ONLY: LegacyRecordClass = "LEGACY_READ_ONLY"
NOT_LEGACY: LegacyRecordClass = "NOT_LEGACY"


class LegacyDirectIdentityContractError(Exception):
    """A legacy direct row carries a polluted identity; it must not be used."""

    error_code = "LEGACY_DIRECT_IDENTITY_CONFLICT"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.error_code = type(self).error_code


def classify_legacy_direct_record(
    source: str | None,
    agent_kind: str | None,
    ingress_kind: str | None,
) -> LegacyRecordClass:
    """Classify a direct record row by its physical identity columns.

    Returns ``LEGACY_READ_ONLY`` for valid historic TaoWork rows, raises
    :class:`LegacyDirectIdentityContractError` for polluted historic rows, and
    returns ``NOT_LEGACY`` for anything that is not a historic TaoWork row
    (including active Hermes direct rows and unknown sources).
    """
    if source != LEGACY_DIRECT_SOURCE:
        return NOT_LEGACY
    if agent_kind is not None:
        raise LegacyDirectIdentityContractError(
            "legacy taowork_diagnostics record carries non-null agent_kind"
        )
    if ingress_kind is not None and ingress_kind != "direct":
        raise LegacyDirectIdentityContractError(
            "legacy taowork_diagnostics record carries non-direct ingress_kind"
        )
    return LEGACY_READ_ONLY
