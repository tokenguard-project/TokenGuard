"""Add structured intervention targets.

``intervention_targets`` is an Agent/host-agnostic persistence schema: one
row per confirmed intervention target, unique per ``(session_id,
action_identity)``, with ``source`` restricted to ``cancel``/``kill``/
``manual``.  The migration never reads or rewrites the legacy
``interventions.result`` JSON — that history stays exactly as it is.  When a
pre-existing ``intervention_targets`` table is incompatible with the required
shape the upgrade fails fast with ``INTERVENTION_TARGETS_SCHEMA_CONFLICT``
instead of patching, rebuilding, or relaxing anything.

Revision ID: d5e6f7a8b9c
Revises: c4d5e6f7a8b
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "d5e6f7a8b9c"
down_revision = "c4d5e6f7a8b"
branch_labels = None
depends_on = None

_REQUIRED_COLUMNS = (
    "id",
    "session_id",
    "action_identity",
    "finding_id",
    "category",
    "source",
    "deny_text",
    "policy_revision",
    "confirmed_at",
)
_SHORT_TEXT_COLUMNS = (
    "id",
    "session_id",
    "action_identity",
    "finding_id",
    "category",
    "source",
    "policy_revision",
)
_UNIQUE_CONSTRAINT_NAME = "uq_intervention_targets_session_action_identity"
_CHECK_CONSTRAINT_NAME = "ck_intervention_targets_source"
_EXPECTED_CHECK_SQL = "sourcein('cancel','kill','manual')"


def _has_table(table: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return table in inspector.get_table_names()


def _column_map(table: str) -> dict[str, dict]:
    inspector = sa.inspect(op.get_bind())
    return {
        column["name"]: column
        for column in inspector.get_columns(table)
    }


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


def _assert_compatible_intervention_targets_table() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = _column_map("intervention_targets")

    missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: missing columns "
            + ", ".join(missing)
        )

    for name in _SHORT_TEXT_COLUMNS:
        column_type = columns[name]["type"]
        if not isinstance(column_type, sa.String) or isinstance(column_type, sa.Text):
            raise RuntimeError(
                "INTERVENTION_TARGETS_SCHEMA_CONFLICT: "
                f"column {name} must be sa.String, got {column_type!r}"
            )
    deny_text_type = columns["deny_text"]["type"]
    if not isinstance(deny_text_type, sa.Text):
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: "
            f"column deny_text must be sa.Text, got {deny_text_type!r}"
        )
    confirmed_at_type = columns["confirmed_at"]["type"]
    if not isinstance(confirmed_at_type, sa.DateTime):
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: "
            f"column confirmed_at must be sa.DateTime, got {confirmed_at_type!r}"
        )

    for name in _REQUIRED_COLUMNS:
        if columns[name]["nullable"]:
            raise RuntimeError(
                "INTERVENTION_TARGETS_SCHEMA_CONFLICT: "
                f"column {name} must be NOT NULL"
            )

    pk = inspector.get_pk_constraint("intervention_targets")
    if list(pk.get("constrained_columns") or []) != ["id"]:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: primary key must be exactly id"
        )

    uniques = inspector.get_unique_constraints("intervention_targets")
    unique = next(
        (
            candidate
            for candidate in uniques
            if candidate.get("name") == _UNIQUE_CONSTRAINT_NAME
        ),
        None,
    )
    if unique is None:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: missing unique constraint "
            + _UNIQUE_CONSTRAINT_NAME
        )
    if list(unique.get("column_names") or []) != ["session_id", "action_identity"]:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: unique constraint "
            + _UNIQUE_CONSTRAINT_NAME
            + " must cover exactly (session_id, action_identity)"
        )

    checks = inspector.get_check_constraints("intervention_targets")
    check = next(
        (
            candidate
            for candidate in checks
            if candidate.get("name") == _CHECK_CONSTRAINT_NAME
        ),
        None,
    )
    if check is None:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: missing check constraint "
            + _CHECK_CONSTRAINT_NAME
        )
    if _normalize_check_sql(check["sqltext"]) != _EXPECTED_CHECK_SQL:
        raise RuntimeError(
            "INTERVENTION_TARGETS_SCHEMA_CONFLICT: check constraint "
            + _CHECK_CONSTRAINT_NAME
            + " must be source IN ('cancel', 'kill', 'manual')"
        )


def upgrade() -> None:
    if not _has_table("intervention_targets"):
        op.create_table(
            "intervention_targets",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("action_identity", sa.String(), nullable=False),
            sa.Column("finding_id", sa.String(), nullable=False),
            sa.Column("category", sa.String(), nullable=False),
            sa.Column("source", sa.String(), nullable=False),
            sa.Column("deny_text", sa.Text(), nullable=False),
            sa.Column("policy_revision", sa.String(), nullable=False),
            sa.Column("confirmed_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint(
                "session_id",
                "action_identity",
                name=_UNIQUE_CONSTRAINT_NAME,
            ),
            sa.CheckConstraint(
                "source IN ('cancel', 'kill', 'manual')",
                name=_CHECK_CONSTRAINT_NAME,
            ),
        )
    else:
        _assert_compatible_intervention_targets_table()


def downgrade() -> None:
    if _has_table("intervention_targets"):
        op.drop_table("intervention_targets")
