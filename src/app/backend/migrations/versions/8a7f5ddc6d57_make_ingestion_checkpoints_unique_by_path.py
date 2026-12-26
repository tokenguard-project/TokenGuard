"""make ingestion checkpoints unique by path

Revision ID: 8a7f5ddc6d57
Revises: 47ce3590a33a
Create Date: 2026-05-19 23:55:00.000000

"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "8a7f5ddc6d57"
down_revision: Union[str, Sequence[str], None] = "47ce3590a33a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("ingestion_checkpoints", recreate="always") as batch_op:
        batch_op.drop_index(
            "uq_ingestion_checkpoints_fingerprint_normalizer",
        )
        batch_op.create_index(
            "uq_ingestion_checkpoints_path_normalizer",
            ["source_path", "normalizer_name", "normalizer_version"],
            unique=True,
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("ingestion_checkpoints", recreate="always") as batch_op:
        batch_op.drop_index(
            "uq_ingestion_checkpoints_path_normalizer",
        )
        batch_op.create_index(
            "uq_ingestion_checkpoints_fingerprint_normalizer",
            ["source_fingerprint", "normalizer_name", "normalizer_version"],
            unique=True,
        )