"""Store the relaxed pairing digest beside the strict one.

Revision ID: b7c8d9e0f1a2
Revises: cb2d3e4f5a6b
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "b7c8d9e0f1a2"
down_revision = "cb2d3e4f5a6b"
branch_labels = None
depends_on = None


def _has_core_identity_column() -> bool:
    inspector = sa.inspect(op.get_bind())
    if "supervised_executions" not in inspector.get_table_names():
        return False
    return any(
        column["name"] == "core_action_identity"
        for column in inspector.get_columns("supervised_executions")
    )


def upgrade() -> None:
    if not _has_core_identity_column():
        op.add_column(
            "supervised_executions",
            sa.Column("core_action_identity", sa.String(length=64), nullable=True),
        )


def downgrade() -> None:
    if _has_core_identity_column():
        op.drop_column("supervised_executions", "core_action_identity")
