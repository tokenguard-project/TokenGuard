"""add_causal_graph_tables

Revision ID: d1e2f3a4b5c6
Revises: c3cde0ce1518
Create Date: 2026-06-23 16:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d1e2f3a4b5c6"
down_revision: Union[str, Sequence[str], None] = "c3cde0ce1518"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # -- behavior_nodes table --
    op.create_table(
        "behavior_nodes",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("node_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("node_mode", sa.String(), nullable=False),
        sa.Column("what", sa.Text(), nullable=True),
        sa.Column("entity_keys", sa.JSON(), nullable=True),
        sa.Column("source_refs", sa.JSON(), nullable=True),
        sa.Column("primary_span_id", sa.String(), nullable=True),
        sa.Column("trace_ids", sa.JSON(), nullable=True),
        sa.Column("when_start", sa.Float(), nullable=False),
        sa.Column("when_end", sa.Float(), nullable=False),
        sa.Column("resource_usage", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(), nullable=True, server_default="unknown"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_behavior_nodes_node_id", "behavior_nodes", ["node_id"])
    op.create_index("ix_behavior_nodes_session_id", "behavior_nodes", ["session_id"])
    op.create_index("ix_behavior_nodes_primary_span_id", "behavior_nodes", ["primary_span_id"])

    # -- causal_edges table --
    op.create_table(
        "causal_edges",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("edge_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("source_node_id", sa.String(), nullable=False),
        sa.Column("target_node_id", sa.String(), nullable=False),
        sa.Column("edge_type", sa.String(), nullable=False),
        sa.Column("source_confidence", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("direction_reason", sa.Text(), nullable=True),
        sa.Column("evidence_keys", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_causal_edges_edge_id", "causal_edges", ["edge_id"])
    op.create_index("ix_causal_edges_session_id", "causal_edges", ["session_id"])
    op.create_index("ix_causal_edges_source_node_id", "causal_edges", ["source_node_id"])
    op.create_index("ix_causal_edges_target_node_id", "causal_edges", ["target_node_id"])


def downgrade() -> None:
    op.drop_index("ix_causal_edges_target_node_id", table_name="causal_edges")
    op.drop_index("ix_causal_edges_source_node_id", table_name="causal_edges")
    op.drop_index("ix_causal_edges_session_id", table_name="causal_edges")
    op.drop_index("ix_causal_edges_edge_id", table_name="causal_edges")
    op.drop_table("causal_edges")

    op.drop_index("ix_behavior_nodes_primary_span_id", table_name="behavior_nodes")
    op.drop_index("ix_behavior_nodes_session_id", table_name="behavior_nodes")
    op.drop_index("ix_behavior_nodes_node_id", table_name="behavior_nodes")
    op.drop_table("behavior_nodes")
