"""repair resource binding columns on execution tables

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-07-11 12:30:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "b8c9d0e1f2a3"
down_revision: Union[str, Sequence[str], None] = "a7b8c9d0e1f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("segments", "api_calls", "agent_actions")
_COLUMNS = ("resource_usage", "process_binding")


def _column_names(table: str) -> set[str]:
    return {
        column["name"]
        for column in sa.inspect(op.get_bind()).get_columns(table)
    }


def upgrade() -> None:
    for table in _TABLES:
        existing = _column_names(table)
        for column in _COLUMNS:
            if column not in existing:
                op.add_column(table, sa.Column(column, sa.JSON(), nullable=True))


def downgrade() -> None:
    for table in reversed(_TABLES):
        existing = _column_names(table)
        for column in reversed(_COLUMNS):
            if column in existing:
                op.drop_column(table, column)
