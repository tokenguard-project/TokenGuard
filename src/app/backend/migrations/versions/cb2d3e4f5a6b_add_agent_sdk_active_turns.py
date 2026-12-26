"""Add persistent Agent SDK active-turn leases for D2 ownership.

Revision ID: cb2d3e4f5a6b
Revises: ba1c2d3e4f5a
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "cb2d3e4f5a6b"
down_revision: str | Sequence[str] | None = "ba1c2d3e4f5a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "agent_sdk_active_turns"
_EXPECTED_COLUMNS = {
    "active_turn_id": (sa.String, None, False),
    "session_id": (sa.String, None, False),
    "host_turn_id": (sa.String, None, False),
    "action_identity": (sa.String, 64, False),
    "state": (sa.String, None, False),
    "lease_until": (sa.DateTime, None, False),
    "registered_at": (sa.DateTime, None, False),
    "renewed_at": (sa.DateTime, None, False),
    "closed_at": (sa.DateTime, None, True),
}


def _create_table() -> None:
    op.create_table(
        _TABLE,
        sa.Column("active_turn_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("host_turn_id", sa.String(), nullable=False),
        sa.Column("action_identity", sa.String(length=64), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("lease_until", sa.DateTime(), nullable=False),
        sa.Column("registered_at", sa.DateTime(), nullable=False),
        sa.Column("renewed_at", sa.DateTime(), nullable=False),
        sa.Column("closed_at", sa.DateTime(), nullable=True),
        sa.CheckConstraint(
            "state IN ('active', 'closed', 'expired')",
            name="ck_agent_sdk_active_turns_state",
        ),
        sa.CheckConstraint(
            "(state = 'active' AND closed_at IS NULL) OR "
            "(state IN ('closed', 'expired') AND closed_at IS NOT NULL)",
            name="ck_agent_sdk_active_turns_terminal_time",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            name="fk_agent_sdk_active_turns_session_id_sessions",
        ),
        sa.PrimaryKeyConstraint(
            "active_turn_id",
            name="pk_agent_sdk_active_turns",
        ),
        sa.UniqueConstraint(
            "session_id",
            "host_turn_id",
            name="uq_agent_sdk_active_turns_session_host_turn",
        ),
    )
    op.create_index(
        "ix_agent_sdk_active_turns_claim_lookup",
        _TABLE,
        ["session_id", "host_turn_id", "action_identity", "state", "lease_until"],
        unique=False,
    )


def _validate_existing(bind) -> None:
    inspector = sa.inspect(bind)
    columns = {column["name"]: column for column in inspector.get_columns(_TABLE)}
    if set(columns) != set(_EXPECTED_COLUMNS):
        raise RuntimeError(f"{_TABLE} has unexpected columns")
    for name, (type_class, length, nullable) in _EXPECTED_COLUMNS.items():
        actual = columns[name]
        if not isinstance(actual["type"], type_class):
            raise RuntimeError(f"{_TABLE}.{name} has unexpected type")
        if length is not None and getattr(actual["type"], "length", None) != length:
            raise RuntimeError(f"{_TABLE}.{name} has unexpected length")
        if bool(actual["nullable"]) != nullable:
            raise RuntimeError(f"{_TABLE}.{name} has unexpected nullability")

    primary_key = tuple(inspector.get_pk_constraint(_TABLE).get("constrained_columns") or ())
    if primary_key != ("active_turn_id",):
        raise RuntimeError(f"{_TABLE} has unexpected primary key")
    uniques = {
        tuple(item.get("column_names") or ())
        for item in inspector.get_unique_constraints(_TABLE)
    }
    if ("session_id", "host_turn_id") not in uniques:
        raise RuntimeError(f"{_TABLE} is missing session/turn uniqueness")
    foreign_keys = {
        (
            tuple(item.get("constrained_columns") or ()),
            item.get("referred_table"),
            tuple(item.get("referred_columns") or ()),
        )
        for item in inspector.get_foreign_keys(_TABLE)
    }
    if (("session_id",), "sessions", ("id",)) not in foreign_keys:
        raise RuntimeError(f"{_TABLE} is missing session ownership")
    check_names = {
        item.get("name") for item in inspector.get_check_constraints(_TABLE)
    }
    if not {
        "ck_agent_sdk_active_turns_state",
        "ck_agent_sdk_active_turns_terminal_time",
    }.issubset(check_names):
        raise RuntimeError(f"{_TABLE} is missing lifecycle checks")
    indexes = {
        item.get("name"): tuple(item.get("column_names") or ())
        for item in inspector.get_indexes(_TABLE)
    }
    if indexes.get("ix_agent_sdk_active_turns_claim_lookup") != (
        "session_id",
        "host_turn_id",
        "action_identity",
        "state",
        "lease_until",
    ):
        raise RuntimeError(f"{_TABLE} is missing the D2 claim index")


def upgrade() -> None:
    context = op.get_context()
    if context.as_sql:
        _create_table()
        return
    bind = op.get_bind()
    if _TABLE not in sa.inspect(bind).get_table_names():
        _create_table()
    _validate_existing(bind)


def downgrade() -> None:
    op.drop_table(_TABLE)
