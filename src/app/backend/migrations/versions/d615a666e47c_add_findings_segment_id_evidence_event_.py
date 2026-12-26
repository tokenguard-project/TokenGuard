"""add findings segment_id evidence_event_ids sequence_label

Revision ID: d615a666e47c
Revises: da423a6d1b68
Create Date: 2026-05-18 22:35:43.761770

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd615a666e47c'
down_revision: Union[str, Sequence[str], None] = 'da423a6d1b68'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('findings', sa.Column('segment_id', sa.String(), nullable=True))
    op.add_column('findings', sa.Column('evidence_event_ids', sa.JSON(), nullable=True))
    op.add_column('findings', sa.Column('sequence_label', sa.String(), nullable=True))
    op.create_index(op.f('ix_findings_segment_id'), 'findings', ['segment_id'], unique=False)
    # FK skipped: SQLite does not support ALTER ADD CONSTRAINT
    # segment_id references segments.id logically but is not enforced at DB level


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_findings_segment_id'), table_name='findings')
    op.drop_column('findings', 'sequence_label')
    op.drop_column('findings', 'evidence_event_ids')
    op.drop_column('findings', 'segment_id')
