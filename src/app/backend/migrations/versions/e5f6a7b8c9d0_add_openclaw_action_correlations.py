"""Add the OpenClaw action correlation ledger.

``openclaw_action_correlations`` is the adapter-owned persistence for the
phase 8A authenticated identity attestations: one row per
``(session_id, tool_call_id)`` proof, globally unique per ``tool_call_id``,
unique per ``(trace_id, tool_span_id)`` once bound, state restricted to
``pending``/``bound``/``expired``/``failed`` with per-state column shapes
enforced by CHECK.  Pending rows precede their Session, so the table has no
ForeignKey to ``sessions``.  When a pre-existing table is incompatible the
upgrade fails fast with ``OPENCLAW_ACTION_CORRELATIONS_SCHEMA_CONFLICT``
instead of patching, rebuilding, backfilling, or relaxing anything.

Revision ID: e5f6a7b8c9d0
Revises: d5e6f7a8b9c
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "e5f6a7b8c9d0"
down_revision = "d5e6f7a8b9c"
branch_labels = None
depends_on = None

_TABLE = "openclaw_action_correlations"
_REQUIRED_COLUMNS = (
    "id",
    "session_id",
    "tool_call_id",
    "state",
    "trace_id",
    "tool_span_id",
    "failure_code",
    "registered_at",
    "expires_at",
    "bound_at",
)
_NONNULL_COLUMNS = (
    "id",
    "session_id",
    "tool_call_id",
    "state",
    "registered_at",
    "expires_at",
)
_STRING_COLUMNS = (
    "id",
    "session_id",
    "tool_call_id",
    "state",
    "trace_id",
    "tool_span_id",
    "failure_code",
)
_DATETIME_COLUMNS = ("registered_at", "expires_at", "bound_at")
_TOOL_CALL_UNIQUE = "uq_openclaw_action_correlations_tool_call_id"
_TRACE_SPAN_UNIQUE = "uq_openclaw_action_correlations_trace_tool_span"
_STATE_CHECK = "ck_openclaw_action_correlations_state"
_STATE_SHAPE_CHECK = "ck_openclaw_action_correlations_state_shape"
_EXPECTED_STATE_CHECK_SQL = "statein('pending','bound','expired','failed')"
_EXPECTED_SHAPE_CHECK_SQL = (
    "(state='pending'andtrace_idisnullandtool_span_idisnullandbound_atisnull"
    "andfailure_codeisnull)or(state='bound'andtrace_idisnotnulland"
    "tool_span_idisnotnullandbound_atisnotnullandfailure_codeisnull)or"
    "(statein('expired','failed')andfailure_codeisnotnullandtrace_idisnull"
    "andtool_span_idisnullandbound_atisnull)"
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
        f"OPENCLAW_ACTION_CORRELATIONS_SCHEMA_CONFLICT: {detail}"
    )


def _assert_compatible_openclaw_action_correlations_table() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"]: column for column in inspector.get_columns(_TABLE)}

    missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise _conflict("missing columns " + ", ".join(missing))

    for name in _STRING_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.String) or isinstance(column_type, sa.Text):
            raise _conflict(f"column {name} must be sa.String, got {column_type!r}")
    for name in _DATETIME_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.DateTime):
            raise _conflict(
                f"column {name} must be sa.DateTime, got {column_type!r}"
            )
    for name in _NONNULL_COLUMNS:
        if columns[name]["nullable"]:
            raise _conflict(f"column {name} must be NOT NULL")
    for name in set(_REQUIRED_COLUMNS) - set(_NONNULL_COLUMNS):
        if not columns[name]["nullable"]:
            raise _conflict(f"column {name} must be nullable")

    pk = inspector.get_pk_constraint(_TABLE)
    if list(pk.get("constrained_columns") or []) != ["id"]:
        raise _conflict("primary key must be exactly id")

    uniques = {
        unique.get("name"): unique
        for unique in inspector.get_unique_constraints(_TABLE)
    }
    tool_call_unique = uniques.get(_TOOL_CALL_UNIQUE)
    if tool_call_unique is None:
        raise _conflict(f"missing unique constraint {_TOOL_CALL_UNIQUE}")
    if list(tool_call_unique.get("column_names") or []) != ["tool_call_id"]:
        raise _conflict(
            f"unique constraint {_TOOL_CALL_UNIQUE} must cover exactly"
            " (tool_call_id)"
        )
    trace_span_unique = uniques.get(_TRACE_SPAN_UNIQUE)
    if trace_span_unique is None:
        raise _conflict(f"missing unique constraint {_TRACE_SPAN_UNIQUE}")
    if list(trace_span_unique.get("column_names") or []) != [
        "trace_id",
        "tool_span_id",
    ]:
        raise _conflict(
            f"unique constraint {_TRACE_SPAN_UNIQUE} must cover exactly"
            " (trace_id, tool_span_id)"
        )

    checks = {
        check.get("name"): check
        for check in inspector.get_check_constraints(_TABLE)
    }
    state_check = checks.get(_STATE_CHECK)
    if state_check is None:
        raise _conflict(f"missing check constraint {_STATE_CHECK}")
    if _normalize_check_sql(state_check["sqltext"]) != _EXPECTED_STATE_CHECK_SQL:
        raise _conflict(
            f"check constraint {_STATE_CHECK} must be state IN"
            " ('pending', 'bound', 'expired', 'failed')"
        )
    shape_check = checks.get(_STATE_SHAPE_CHECK)
    if shape_check is None:
        raise _conflict(f"missing check constraint {_STATE_SHAPE_CHECK}")
    if _normalize_check_sql(shape_check["sqltext"]) != _EXPECTED_SHAPE_CHECK_SQL:
        raise _conflict(
            f"check constraint {_STATE_SHAPE_CHECK} must pin the per-state"
            " column shapes"
        )


def upgrade() -> None:
    if not _has_table(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("session_id", sa.String(), nullable=False, index=True),
            sa.Column("tool_call_id", sa.String(), nullable=False, index=True),
            sa.Column("state", sa.String(), nullable=False),
            sa.Column("trace_id", sa.String(), nullable=True),
            sa.Column("tool_span_id", sa.String(), nullable=True),
            sa.Column("failure_code", sa.String(), nullable=True),
            sa.Column("registered_at", sa.DateTime(), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("bound_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint("tool_call_id", name=_TOOL_CALL_UNIQUE),
            sa.UniqueConstraint(
                "trace_id", "tool_span_id", name=_TRACE_SPAN_UNIQUE
            ),
            sa.CheckConstraint(
                "state IN ('pending', 'bound', 'expired', 'failed')",
                name=_STATE_CHECK,
            ),
            sa.CheckConstraint(
                "(state = 'pending' AND trace_id IS NULL AND tool_span_id IS"
                " NULL AND bound_at IS NULL AND failure_code IS NULL)"
                " OR (state = 'bound' AND trace_id IS NOT NULL AND"
                " tool_span_id IS NOT NULL AND bound_at IS NOT NULL AND"
                " failure_code IS NULL)"
                " OR (state IN ('expired', 'failed') AND failure_code IS NOT"
                " NULL AND trace_id IS NULL AND tool_span_id IS NULL AND"
                " bound_at IS NULL)",
                name=_STATE_SHAPE_CHECK,
            ),
        )
    else:
        _assert_compatible_openclaw_action_correlations_table()


def downgrade() -> None:
    if _has_table(_TABLE):
        op.drop_table(_TABLE)
