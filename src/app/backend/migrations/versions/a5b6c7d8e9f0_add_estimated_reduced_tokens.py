"""Store the token estimate associated with a confirmed cleanup outcome.

Revision ID: a5b6c7d8e9f0
Revises: f4a5b6c7d8e9
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "a5b6c7d8e9f0"
down_revision = "f4a5b6c7d8e9"
branch_labels = None
depends_on = None


def _has_estimate_column() -> bool:
    inspector = sa.inspect(op.get_bind())
    if "causal_chain_outcomes" not in inspector.get_table_names():
        return False
    return any(
        column["name"] == "estimated_reduced_tokens"
        for column in inspector.get_columns("causal_chain_outcomes")
    )


def upgrade() -> None:
    if not _has_estimate_column():
        op.add_column(
            "causal_chain_outcomes",
            sa.Column("estimated_reduced_tokens", sa.Integer(), nullable=True),
        )


def downgrade() -> None:
    if _has_estimate_column():
        op.drop_column("causal_chain_outcomes", "estimated_reduced_tokens")
