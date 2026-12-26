"""add redundancy input revision, run fields and semantic cache tables

Revision ID: e1f2a3b4c5d6
Revises: e0f1a2b3c4d5
Create Date: 2026-07-16 00:00:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "e1f2a3b4c5d6"
down_revision: Union[str, Sequence[str], None] = "e0f1a2b3c4d5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 6.1  sessions.analysis_input_revision
    op.add_column(
        "sessions",
        sa.Column(
            "analysis_input_revision",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )

    # 6.2  redundancy_analysis_runs: revision tracking and metrics
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column(
            "source_revision",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column(
            "last_success_source_revision",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column(
            "graph_revision",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column(
            "located_revision",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column("algorithm_version", sa.String(), nullable=True),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column("provider_key", sa.String(), nullable=True),
    )
    op.add_column(
        "redundancy_analysis_runs",
        sa.Column("analysis_metrics_json", sa.JSON(), nullable=True),
    )

    # 6.3  redundancy_decision_cache
    op.create_table(
        "redundancy_decision_cache",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("node_id", sa.String(), nullable=False),
        sa.Column("decision_fingerprint", sa.String(), nullable=False),
        sa.Column("verdict", sa.String(), nullable=False),
        sa.Column("redundant_node_ids_json", sa.JSON(), nullable=True),
        sa.Column("category", sa.String(), nullable=True),
        sa.Column("decided_by", sa.String(), nullable=True),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("provider_key", sa.String(), nullable=True),
        sa.Column("policy_version", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "node_id"),
    )
    op.create_index(
        "ix_redundancy_decision_cache_decision_fingerprint",
        "redundancy_decision_cache",
        ["decision_fingerprint"],
    )
    op.create_index(
        "ix_redundancy_decision_cache_session_id",
        "redundancy_decision_cache",
        ["session_id"],
    )

    # 6.4  redundancy_intent_checklists
    op.create_table(
        "redundancy_intent_checklists",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("intent_prefix_hash", sa.String(), nullable=False),
        sa.Column("checklist_json", sa.JSON(), nullable=True),
        sa.Column("provider_key", sa.String(), nullable=False, server_default=sa.text("''")),
        sa.Column("prompt_version", sa.String(), nullable=False, server_default=sa.text("''")),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "session_id", "intent_prefix_hash", "provider_key", "prompt_version"
        ),
    )
    op.create_index(
        "ix_redundancy_intent_checklists_session_id",
        "redundancy_intent_checklists",
        ["session_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_redundancy_intent_checklists_session_id",
        table_name="redundancy_intent_checklists",
    )
    op.drop_table("redundancy_intent_checklists")

    op.drop_index(
        "ix_redundancy_decision_cache_session_id",
        table_name="redundancy_decision_cache",
    )
    op.drop_index(
        "ix_redundancy_decision_cache_decision_fingerprint",
        table_name="redundancy_decision_cache",
    )
    op.drop_table("redundancy_decision_cache")

    op.drop_column("redundancy_analysis_runs", "analysis_metrics_json")
    op.drop_column("redundancy_analysis_runs", "provider_key")
    op.drop_column("redundancy_analysis_runs", "algorithm_version")
    op.drop_column("redundancy_analysis_runs", "located_revision")
    op.drop_column("redundancy_analysis_runs", "graph_revision")
    op.drop_column("redundancy_analysis_runs", "last_success_source_revision")
    op.drop_column("redundancy_analysis_runs", "source_revision")

    op.drop_column("sessions", "analysis_input_revision")
