"""Add canonical agent identity columns.

Nullable ``agent_kind`` / ``ingress_kind`` on ``sessions`` and
``taowork_diagnostic_events``.  ``NULL`` means "not enough evidence to claim
an identity honestly" — the backfill only touches NULL columns for exactly
persisted historical ``source_kind`` values and never invents an Agent for
unknown history.  No defaults, no indexes, no constraints: legal values are
guaranteed by the write paths, not by the database.

Revision ID: c4d5e6f7a8b
Revises: b7c8d9e0f1a2
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "c4d5e6f7a8b"
down_revision = "b7c8d9e0f1a2"
branch_labels = None
depends_on = None

_IDENTITY_TABLES = ("sessions", "taowork_diagnostic_events")
_IDENTITY_COLUMNS = ("agent_kind", "ingress_kind")


def _has_table(table: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return table in inspector.get_table_names()


def _has_column(table: str, column: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    if table not in inspector.get_table_names():
        return False
    return any(
        column_info["name"] == column
        for column_info in inspector.get_columns(table)
    )


def upgrade() -> None:
    for table in _IDENTITY_TABLES:
        if not _has_table(table):
            continue
        for column in _IDENTITY_COLUMNS:
            if not _has_column(table, column):
                op.add_column(
                    table, sa.Column(column, sa.String(), nullable=True)
                )

    if _has_table("sessions"):
        # §1.2 historical backfill matrix — NULL columns only, exact
        # source_kind matches only, everything else stays honestly NULL.
        op.execute(sa.text(
            "UPDATE sessions SET agent_kind = 'hermes' "
            "WHERE source_kind = 'hermes_diagnostics' AND agent_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET ingress_kind = 'direct' "
            "WHERE source_kind = 'hermes_diagnostics' AND ingress_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET ingress_kind = 'direct' "
            "WHERE source_kind = 'taowork_diagnostics' AND ingress_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET agent_kind = 'claude_code' "
            "WHERE source_kind = 'otel_claude_code' AND agent_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET ingress_kind = 'otel' "
            "WHERE source_kind = 'otel_claude_code' AND ingress_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET agent_kind = 'openclaw' "
            "WHERE source_kind = 'otel_openclaw' AND agent_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET ingress_kind = 'otel' "
            "WHERE source_kind = 'otel_openclaw' AND ingress_kind IS NULL"
        ))
        op.execute(sa.text(
            "UPDATE sessions SET ingress_kind = 'otel' "
            "WHERE source_kind = 'otel_raw' AND ingress_kind IS NULL"
        ))

    if _has_table("taowork_diagnostic_events"):
        # Every row in this table arrived through the direct ingress.
        op.execute(sa.text(
            "UPDATE taowork_diagnostic_events SET ingress_kind = 'direct' "
            "WHERE ingress_kind IS NULL"
        ))
        if _has_table("sessions"):
            op.execute(sa.text(
                "UPDATE taowork_diagnostic_events SET agent_kind = 'hermes' "
                "WHERE agent_kind IS NULL AND session_id IN ("
                "SELECT id FROM sessions WHERE source_kind = 'hermes_diagnostics')"
            ))


def downgrade() -> None:
    for table in ("taowork_diagnostic_events", "sessions"):
        if not _has_table(table):
            continue
        for column in _IDENTITY_COLUMNS:
            if _has_column(table, column):
                op.drop_column(table, column)
