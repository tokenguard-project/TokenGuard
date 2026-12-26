"""Add the nullable redundancy ``kind`` column.

``kind`` is the versioned small-type identity beside the three-value
category (``src/engine/detection/redundancy/kinds.py``).  It is added,
nullable and unindexed, to the five tables that carry a finding's identity:
findings, finding contributions, the decision cache, causal-chain patterns
and intervention targets.  Existing rows keep ``NULL``: a kind is never
inferred from an old category or rationale.  No wording column is added.

Revision ID: g7b8c9d0e1f2
Revises: f6a7b8c9d0e1
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "g7b8c9d0e1f2"
down_revision = "f6a7b8c9d0e1"
branch_labels = None
depends_on = None

KIND_TABLES = (
    "redundancy_findings",
    "redundancy_finding_contributions",
    "redundancy_decision_cache",
    "causal_chain_patterns",
    "intervention_targets",
)


def _has_column(table: str, column: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    if table not in inspector.get_table_names():
        return False
    return any(info["name"] == column for info in inspector.get_columns(table))


def _has_table(table: str) -> bool:
    return table in sa.inspect(op.get_bind()).get_table_names()


def upgrade() -> None:
    for table in KIND_TABLES:
        if _has_table(table) and not _has_column(table, "kind"):
            op.add_column(table, sa.Column("kind", sa.String(), nullable=True))


def downgrade() -> None:
    for table in KIND_TABLES:
        if _has_column(table, "kind"):
            op.drop_column(table, "kind")
