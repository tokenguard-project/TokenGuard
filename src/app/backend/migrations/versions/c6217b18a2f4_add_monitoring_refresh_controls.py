"""add monitoring refresh controls

Revision ID: c6217b18a2f4
Revises: 8a7f5ddc6d57
Create Date: 2026-05-19 23:59:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c6217b18a2f4"
down_revision: Union[str, Sequence[str], None] = "8a7f5ddc6d57"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "monitoring_settings",
        sa.Column(
            "refresh_interval_seconds",
            sa.Integer(),
            nullable=False,
            server_default="300",
        ),
    )
    op.add_column(
        "monitoring_settings",
        sa.Column(
            "enable_background_monitoring",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
    )
    op.add_column(
        "monitoring_settings",
        sa.Column(
            "enable_file_watcher",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("monitoring_settings", "enable_file_watcher")
    op.drop_column("monitoring_settings", "enable_background_monitoring")
    op.drop_column("monitoring_settings", "refresh_interval_seconds")