"""add durable redundancy client analysis state

Revision ID: e0f1a2b3c4d5
Revises: d0e1f2a3b4c5
Create Date: 2026-07-15 00:00:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "e0f1a2b3c4d5"
down_revision: Union[str, Sequence[str], None] = "d0e1f2a3b4c5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "redundancy_analysis_runs",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column(
            "status",
            sa.String(),
            nullable=False,
            server_default=sa.text("'not_started'"),
        ),
        sa.Column("provider_available", sa.Boolean(), nullable=True),
        sa.Column("graph_node_count", sa.Integer(), server_default=sa.text("0")),
        sa.Column("graph_edge_count", sa.Integer(), server_default=sa.text("0")),
        sa.Column("candidate_count", sa.Integer(), server_default=sa.text("0")),
        sa.Column("finding_count", sa.Integer(), server_default=sa.text("0")),
        sa.Column("undecidable_count", sa.Integer(), server_default=sa.text("0")),
        sa.Column("error_code", sa.String(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("last_success_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_redundancy_analysis_runs_session_id",
        "redundancy_analysis_runs",
        ["session_id"],
        unique=True,
    )
    op.add_column(
        "causal_chain_outcomes",
        sa.Column("operation_id", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_causal_chain_outcomes_operation_id",
        "causal_chain_outcomes",
        ["operation_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_causal_chain_outcomes_operation_id",
        table_name="causal_chain_outcomes",
    )
    op.drop_column("causal_chain_outcomes", "operation_id")
    op.drop_index(
        "ix_redundancy_analysis_runs_session_id",
        table_name="redundancy_analysis_runs",
    )
    op.drop_table("redundancy_analysis_runs")
