"""add_multi_resource_foundation

Revision ID: c3cde0ce1518
Revises: b2c3d4e5f6a7
Create Date: 2026-06-23 15:45:01.181659

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c3cde0ce1518"
down_revision: Union[str, Sequence[str], None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # -- resource_samples table --
    op.create_table(
        "resource_samples",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("span_id", sa.String(), nullable=False),
        sa.Column("span_type", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("ts", sa.Float(), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=False),
        sa.Column("cpu_percent", sa.Float(), nullable=True),
        sa.Column("rss_bytes", sa.Integer(), nullable=True),
        sa.Column("thread_count", sa.Integer(), nullable=True),
        sa.Column("liveness", sa.String(), nullable=True),
        sa.Column("read_bytes", sa.Integer(), nullable=True),
        sa.Column("write_bytes", sa.Integer(), nullable=True),
        sa.Column("rx_packets", sa.Integer(), nullable=True),
        sa.Column("tx_packets", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_resource_samples_span_id", "resource_samples", ["span_id"])
    op.create_index("ix_resource_samples_session_id", "resource_samples", ["session_id"])
    op.create_index("ix_resource_samples_span_id_ts", "resource_samples", ["span_id", "ts"])

    # -- resource JSON columns on execution tree tables --
    for table in ("segments", "api_calls", "agent_actions"):
        op.add_column(table, sa.Column("resource_usage", sa.JSON(), nullable=True))
        op.add_column(table, sa.Column("process_binding", sa.JSON(), nullable=True))


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table in ("agent_actions", "api_calls", "segments"):
        existing = {column["name"] for column in inspector.get_columns(table)}
        for column in ("process_binding", "resource_usage"):
            if column in existing:
                op.drop_column(table, column)

    op.drop_index("ix_resource_samples_span_id_ts", table_name="resource_samples")
    op.drop_index("ix_resource_samples_session_id", table_name="resource_samples")
    op.drop_index("ix_resource_samples_span_id", table_name="resource_samples")
    op.drop_table("resource_samples")
