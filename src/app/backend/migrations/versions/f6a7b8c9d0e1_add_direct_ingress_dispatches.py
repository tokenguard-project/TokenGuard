"""Add the direct-ingress dispatch recovery ledger.

``direct_ingress_dispatches`` is the source-neutral recovery ledger for
direct-ingress agents (Phase 11 §1.3): one row per ``(session_id,
agent_kind, ingress_kind)``, four watermark generations that may only
advance in the fixed order ``0 <= scheduler_generation <=
revision_generation <= binding_generation <= generation``, both enforced by
named CHECK constraints.  The ledger contains no TaoWork rows, no Hermes
hook copy, no prompt and no action identity.  When a pre-existing table is
incompatible the upgrade fails fast with
``DIRECT_INGRESS_DISPATCHES_SCHEMA_CONFLICT`` instead of patching,
rebuilding, backfilling, or relaxing anything.  Downgrade drops only this
table.

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "f6a7b8c9d0e1"
down_revision = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None

_TABLE = "direct_ingress_dispatches"
_REQUIRED_COLUMNS = (
    "id",
    "session_id",
    "agent_kind",
    "ingress_kind",
    "generation",
    "binding_generation",
    "revision_generation",
    "scheduler_generation",
    "updated_at",
)
_NONNULL_COLUMNS = _REQUIRED_COLUMNS
_STRING_COLUMNS = ("id", "session_id", "agent_kind", "ingress_kind")
_INTEGER_COLUMNS = (
    "generation",
    "binding_generation",
    "revision_generation",
    "scheduler_generation",
)
_DATETIME_COLUMNS = ("updated_at",)
_SESSION_AGENT_INGRESS_UNIQUE = (
    "uq_direct_ingress_dispatches_session_agent_ingress"
)
_DIRECT_CHECK = "ck_direct_ingress_dispatches_direct_ingress"
_NONNEGATIVE_CHECK = "ck_direct_ingress_dispatches_nonnegative"
_EXPECTED_DIRECT_CHECK_SQL = "ingress_kind='direct'"
_EXPECTED_NONNEGATIVE_CHECK_SQL = (
    "0<=scheduler_generationandscheduler_generation<=revision_generation"
    "andrevision_generation<=binding_generationandbinding_generation<=generation"
)


def _has_table(table: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return table in inspector.get_table_names()


def _normalize_check_sql(sqltext: str) -> str:
    normalized = str(sqltext).lower().replace('"', "")
    normalized = "".join(normalized.split())
    while len(normalized) >= 2 and normalized[0] == "(" and normalized[-1] == ")":
        depth = 0
        fully_wrapped = False
        for index, char in enumerate(normalized):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    fully_wrapped = index == len(normalized) - 1
                    break
        if not fully_wrapped:
            break
        normalized = normalized[1:-1]
    return normalized


def _conflict(detail: str) -> RuntimeError:
    return RuntimeError(
        f"DIRECT_INGRESS_DISPATCHES_SCHEMA_CONFLICT: {detail}"
    )


def _assert_compatible_direct_ingress_dispatches_table() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"]: column for column in inspector.get_columns(_TABLE)}

    missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise _conflict("missing columns " + ", ".join(missing))
    extra = set(columns) - set(_REQUIRED_COLUMNS)
    if extra:
        raise _conflict("unexpected columns " + ", ".join(sorted(extra)))

    for name in _STRING_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.String) or isinstance(column_type, sa.Text):
            raise _conflict(f"column {name} must be sa.String, got {column_type!r}")
    for name in _INTEGER_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.Integer):
            raise _conflict(
                f"column {name} must be sa.Integer, got {column_type!r}"
            )
    for name in _DATETIME_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.DateTime):
            raise _conflict(
                f"column {name} must be sa.DateTime, got {column_type!r}"
            )
    for name in _NONNULL_COLUMNS:
        if columns[name]["nullable"]:
            raise _conflict(f"column {name} must be NOT NULL")

    pk = inspector.get_pk_constraint(_TABLE)
    if list(pk.get("constrained_columns") or []) != ["id"]:
        raise _conflict("primary key must be exactly id")

    uniques = {
        unique.get("name"): unique
        for unique in inspector.get_unique_constraints(_TABLE)
    }
    session_unique = uniques.get(_SESSION_AGENT_INGRESS_UNIQUE)
    if session_unique is None:
        raise _conflict(f"missing unique constraint {_SESSION_AGENT_INGRESS_UNIQUE}")
    if list(session_unique.get("column_names") or []) != [
        "session_id",
        "agent_kind",
        "ingress_kind",
    ]:
        raise _conflict(
            f"unique constraint {_SESSION_AGENT_INGRESS_UNIQUE} must cover"
            " exactly (session_id, agent_kind, ingress_kind)"
        )

    checks = {
        check.get("name"): check
        for check in inspector.get_check_constraints(_TABLE)
    }
    direct_check = checks.get(_DIRECT_CHECK)
    if direct_check is None:
        raise _conflict(f"missing check constraint {_DIRECT_CHECK}")
    if _normalize_check_sql(direct_check["sqltext"]) != _EXPECTED_DIRECT_CHECK_SQL:
        raise _conflict(
            f"check constraint {_DIRECT_CHECK} must pin ingress_kind"
            " = 'direct'"
        )
    nonnegative_check = checks.get(_NONNEGATIVE_CHECK)
    if nonnegative_check is None:
        raise _conflict(f"missing check constraint {_NONNEGATIVE_CHECK}")
    if _normalize_check_sql(nonnegative_check["sqltext"]) != (
        _EXPECTED_NONNEGATIVE_CHECK_SQL
    ):
        raise _conflict(
            f"check constraint {_NONNEGATIVE_CHECK} must pin the watermark"
            " order 0 <= scheduler_generation <= revision_generation <="
            " binding_generation <= generation"
        )


def upgrade() -> None:
    if not _has_table(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("agent_kind", sa.String(), nullable=False),
            sa.Column("ingress_kind", sa.String(), nullable=False),
            sa.Column("generation", sa.Integer(), nullable=False),
            sa.Column("binding_generation", sa.Integer(), nullable=False),
            sa.Column("revision_generation", sa.Integer(), nullable=False),
            sa.Column("scheduler_generation", sa.Integer(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint(
                "session_id",
                "agent_kind",
                "ingress_kind",
                name=_SESSION_AGENT_INGRESS_UNIQUE,
            ),
            sa.CheckConstraint(
                "ingress_kind = 'direct'",
                name=_DIRECT_CHECK,
            ),
            sa.CheckConstraint(
                "0 <= scheduler_generation AND scheduler_generation <="
                " revision_generation AND revision_generation <="
                " binding_generation AND binding_generation <= generation",
                name=_NONNEGATIVE_CHECK,
            ),
        )
    else:
        _assert_compatible_direct_ingress_dispatches_table()


def downgrade() -> None:
    if _has_table(_TABLE):
        op.drop_table(_TABLE)
