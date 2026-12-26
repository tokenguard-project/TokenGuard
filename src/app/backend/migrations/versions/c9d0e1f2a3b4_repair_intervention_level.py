"""repair intervention_level on monitoring_settings

Revision ID: c9d0e1f2a3b4
Revises: b8c9d0e1f2a3
Create Date: 2026-07-13 20:20:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "c9d0e1f2a3b4"
down_revision: Union[str, Sequence[str], None] = "b8c9d0e1f2a3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_intervention_level() -> bool:
    columns = sa.inspect(op.get_bind()).get_columns("monitoring_settings")
    return any(column["name"] == "intervention_level" for column in columns)


def upgrade() -> None:
    if not _has_intervention_level():
        op.add_column(
            "monitoring_settings",
            sa.Column(
                "intervention_level",
                sa.String(),
                nullable=True,
                server_default="L1",
            ),
        )
    op.execute(
        "UPDATE monitoring_settings SET intervention_level = 'L1' "
        "WHERE intervention_level IS NULL"
    )


def downgrade() -> None:
    if _has_intervention_level():
        op.drop_column("monitoring_settings", "intervention_level")
