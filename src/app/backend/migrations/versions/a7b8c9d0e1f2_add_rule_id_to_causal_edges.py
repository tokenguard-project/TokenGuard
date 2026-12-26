"""add rule_id to causal_edges

Revision ID: a7b8c9d0e1f2
Revises: f6g7h8i9j0k1
Create Date: 2026-07-11 12:00:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "a7b8c9d0e1f2"
down_revision: Union[str, Sequence[str], None] = "f6g7h8i9j0k1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_rule_id() -> bool:
    columns = sa.inspect(op.get_bind()).get_columns("causal_edges")
    return any(column["name"] == "rule_id" for column in columns)


def upgrade() -> None:
    if not _has_rule_id():
        op.add_column("causal_edges", sa.Column("rule_id", sa.String(), nullable=True))


def downgrade() -> None:
    if _has_rule_id():
        op.drop_column("causal_edges", "rule_id")
