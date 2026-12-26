"""Add exact B1 and D2 ownership lookup indexes for cleanup targets.

Revision ID: ba1c2d3e4f5a
Revises: b9c0d1e2f3a4
"""

from __future__ import annotations

from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "ba1c2d3e4f5a"
down_revision: Union[str, Sequence[str], None] = "b9c0d1e2f3a4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_LOOKUP_INDEXES = (
    (
        "ix_cleanup_targets_b1_lookup",
        ("source_tool_use_id", "action_identity", "request_id"),
    ),
    (
        "ix_cleanup_targets_d2_lookup",
        ("host_turn_id", "action_identity", "request_id"),
    ),
)


def _create_lookup_indexes(*, if_not_exists: bool = False) -> None:
    for name, columns in _LOOKUP_INDEXES:
        op.create_index(
            name,
            "cleanup_targets",
            list(columns),
            unique=False,
            if_not_exists=if_not_exists,
        )


def _validate_sqlite_lookup_indexes(bind: Any) -> None:
    indexes = {
        index.get("name"): index
        for index in sa.inspect(bind).get_indexes("cleanup_targets")
    }
    problems = []
    for name, columns in _LOOKUP_INDEXES:
        index = indexes.get(name)
        if index is None:
            problems.append(f"missing index {name}")
            continue
        if tuple(index.get("column_names") or ()) != columns:
            problems.append(f"index {name} has unexpected columns")
        if bool(index.get("unique", False)):
            problems.append(f"index {name} has unexpected unique mode")
    if problems:
        raise RuntimeError(
            "Existing cleanup target lookup indexes are incompatible with the "
            f"ba1 schema: {'; '.join(problems)}"
        )


def upgrade() -> None:
    if op.get_context().as_sql:
        _create_lookup_indexes()
        return

    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        _create_lookup_indexes(if_not_exists=True)
        _validate_sqlite_lookup_indexes(bind)
        return

    _create_lookup_indexes()


def downgrade() -> None:
    for name, _columns in reversed(_LOOKUP_INDEXES):
        op.drop_index(name, table_name="cleanup_targets")
