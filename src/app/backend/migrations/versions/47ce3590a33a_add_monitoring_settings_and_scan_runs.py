"""add monitoring settings and scan runs

Revision ID: 47ce3590a33a
Revises: d615a666e47c
Create Date: 2026-05-19 23:20:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "47ce3590a33a"
down_revision: Union[str, Sequence[str], None] = "d615a666e47c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "monitoring_settings",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("sessions_dir", sa.String(), nullable=True),
        sa.Column("auto_import_on_startup", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("redact_sensitive", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "monitoring_scan_runs",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("trigger", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False, server_default="running"),
        sa.Column("root_path", sa.String(), nullable=False),
        sa.Column("discovered_file_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("candidate_file_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completed_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("replaced_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("skipped_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("ignored_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("error_message", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("monitoring_scan_runs")
    op.drop_table("monitoring_settings")