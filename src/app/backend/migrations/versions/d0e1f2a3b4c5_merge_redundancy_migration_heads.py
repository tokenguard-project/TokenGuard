"""merge the approved redundancy migration branches

Revision ID: d0e1f2a3b4c5
Revises: c9d0e1f2a3b4, d7e8f9a0b1c2
Create Date: 2026-07-15 00:00:00.000000
"""

from typing import Sequence, Union


revision: str = "d0e1f2a3b4c5"
down_revision: Union[str, Sequence[str], None] = (
    "c9d0e1f2a3b4",
    "d7e8f9a0b1c2",
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Merge the two existing migration branches without schema changes."""


def downgrade() -> None:
    """Return to the two pre-merge heads."""
