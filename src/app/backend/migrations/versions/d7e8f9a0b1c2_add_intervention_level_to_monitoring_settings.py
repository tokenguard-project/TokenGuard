"""add_intervention_level_to_monitoring_settings

Revision ID: d7e8f9a0b1c2
Revises: 6146dbaa715a
Create Date: 2026-06-24 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd7e8f9a0b1c2'
down_revision: Union[str, Sequence[str], None] = '6146dbaa715a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add intervention_level column to monitoring_settings."""
    op.add_column(
        'monitoring_settings',
        sa.Column('intervention_level', sa.String(), nullable=True,
                  server_default='L1'),
    )
    # Set existing rows to L1
    op.execute(
        "UPDATE monitoring_settings SET intervention_level = 'L1' "
        "WHERE intervention_level IS NULL"
    )


def downgrade() -> None:
    """Remove intervention_level column from monitoring_settings."""
    columns = sa.inspect(op.get_bind()).get_columns('monitoring_settings')
    if any(column['name'] == 'intervention_level' for column in columns):
        op.drop_column('monitoring_settings', 'intervention_level')
