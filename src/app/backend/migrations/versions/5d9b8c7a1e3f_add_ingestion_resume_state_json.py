"""add ingestion resume state json

Revision ID: 5d9b8c7a1e3f
Revises: c6217b18a2f4
Create Date: 2026-05-20 00:40:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "5d9b8c7a1e3f"
down_revision: Union[str, Sequence[str], None] = "c6217b18a2f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "ingestion_checkpoints",
        sa.Column("resume_state_json", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("ingestion_checkpoints", "resume_state_json")