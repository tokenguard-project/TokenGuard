"""add taowork diagnostic events

Revision ID: a1b2c3d4e5f6
Revises: f6g7h8i9j0k1
Create Date: 2026-06-18 15:10:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "f6g7h8i9j0k1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "taowork_diagnostic_events",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("event_id", sa.String(), nullable=False),
        sa.Column("schema_version", sa.String(), nullable=False),
        sa.Column("event_type", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("run_id", sa.String(), nullable=True),
        sa.Column("turn_id", sa.String(), nullable=True),
        sa.Column("parent_event_id", sa.String(), nullable=True),
        sa.Column("root_event_id", sa.String(), nullable=True),
        sa.Column("agent_id", sa.String(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("ended_at", sa.DateTime(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="unknown"),
        sa.Column("source", sa.String(), nullable=True),
        sa.Column("data_json", sa.JSON(), nullable=True),
        sa.Column("raw_json", sa.JSON(), nullable=False),
        sa.Column("identity_hash", sa.String(), nullable=False),
        sa.Column("received_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.UniqueConstraint("event_id", name="uq_taowork_diagnostic_events_event_id"),
    )
    op.create_index(
        "ix_taowork_diagnostic_events_event_id",
        "taowork_diagnostic_events",
        ["event_id"],
    )
    op.create_index(
        "ix_taowork_diagnostic_events_event_type",
        "taowork_diagnostic_events",
        ["event_type"],
    )
    op.create_index(
        "ix_taowork_diagnostic_events_session_id",
        "taowork_diagnostic_events",
        ["session_id"],
    )
    op.create_index(
        "ix_taowork_diagnostic_events_run_id",
        "taowork_diagnostic_events",
        ["run_id"],
    )
    op.create_index(
        "ix_taowork_diagnostic_events_turn_id",
        "taowork_diagnostic_events",
        ["turn_id"],
    )
    op.create_index(
        "ix_taowork_diagnostic_events_identity_hash",
        "taowork_diagnostic_events",
        ["identity_hash"],
    )


def downgrade() -> None:
    op.drop_index("ix_taowork_diagnostic_events_identity_hash", table_name="taowork_diagnostic_events")
    op.drop_index("ix_taowork_diagnostic_events_turn_id", table_name="taowork_diagnostic_events")
    op.drop_index("ix_taowork_diagnostic_events_run_id", table_name="taowork_diagnostic_events")
    op.drop_index("ix_taowork_diagnostic_events_session_id", table_name="taowork_diagnostic_events")
    op.drop_index("ix_taowork_diagnostic_events_event_type", table_name="taowork_diagnostic_events")
    op.drop_index("ix_taowork_diagnostic_events_event_id", table_name="taowork_diagnostic_events")
    op.drop_table("taowork_diagnostic_events")
