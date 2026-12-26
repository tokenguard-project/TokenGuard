"""Add the two nullable OpenClaw intervention-state JSON columns.

``openclaw_action_correlations.tool_evidence_json`` keeps the verified
before/after tool evidence of one bound OpenClaw call, plus the supervised
execution it started; ``sessions.openclaw_intervention_json`` keeps the
operator's active OpenClaw intervention configuration.  Both are nullable,
unindexed and carry no uniqueness: no table is added, and existing state
values and unique keys are unchanged.

Revision ID: i9d0e1f2a3b4
Revises: g7b8c9d0e1f2
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "i9d0e1f2a3b4"
down_revision = "g7b8c9d0e1f2"
branch_labels = None
depends_on = None

COLUMNS = (
    ("openclaw_action_correlations", "tool_evidence_json"),
    ("sessions", "openclaw_intervention_json"),
)


def _has_column(table: str, column: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    if table not in inspector.get_table_names():
        return False
    return any(info["name"] == column for info in inspector.get_columns(table))


def _has_table(table: str) -> bool:
    return table in sa.inspect(op.get_bind()).get_table_names()


def upgrade() -> None:
    for table, column in COLUMNS:
        if _has_table(table) and not _has_column(table, column):
            op.add_column(table, sa.Column(column, sa.JSON(), nullable=True))


def downgrade() -> None:
    for table, column in COLUMNS:
        if _has_column(table, column):
            with op.batch_alter_table(table) as batch:
                batch.drop_column(column)
