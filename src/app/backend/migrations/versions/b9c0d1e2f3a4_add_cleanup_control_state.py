"""Persist cleanup request ownership and supervised execution state.

Mixed ORM/Alembic recovery is intentionally limited to online SQLite. The
product creates its local SQLite schema through ORM metadata before Alembic
can recover it; other dialects must use normal Alembic creation instead.
Offline mode emits fresh-schema DDL only and cannot validate a precreated
schema.

Revision ID: b9c0d1e2f3a4
Revises: a5b6c7d8e9f0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import sqlite

revision: str = "b9c0d1e2f3a4"
down_revision: Union[str, Sequence[str], None] = "a5b6c7d8e9f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


class _IndexContract(NamedTuple):
    name: str
    columns: tuple[str, ...]
    unique: bool = False


class _ForeignKeyContract(NamedTuple):
    constrained_columns: tuple[str, ...]
    referred_table: str
    referred_columns: tuple[str, ...]
    options: tuple[tuple[str, str], ...] = ()


class _ColumnContract(NamedTuple):
    name: str
    type_: Any
    nullable: bool


class _TableContract(NamedTuple):
    name: str
    columns: tuple[_ColumnContract, ...]
    primary_key: tuple[str, ...]
    unique_constraints: tuple[tuple[str, tuple[str, ...]], ...]
    check_constraints: tuple[tuple[str, str], ...]
    foreign_keys: tuple[_ForeignKeyContract, ...]
    indexes: tuple[_IndexContract, ...]


_CLEANUP_REQUESTS = _TableContract(
    name="cleanup_requests",
    columns=(
        _ColumnContract("request_id", sa.String(), False),
        _ColumnContract("session_id", sa.String(), False),
        _ColumnContract("preview_id", sa.String(), False),
        _ColumnContract("state", sa.String(), False),
        _ColumnContract("expires_at", sa.DateTime(), False),
        _ColumnContract("created_at", sa.DateTime(), False),
        _ColumnContract("settled_at", sa.DateTime(), True),
    ),
    primary_key=("request_id",),
    unique_constraints=(("uq_cleanup_requests_preview_id", ("preview_id",)),),
    check_constraints=(
        (
            "ck_cleanup_requests_state",
            "state IN ('requested', 'active', 'settled')",
        ),
    ),
    foreign_keys=(
        _ForeignKeyContract(("session_id",), "sessions", ("id",)),
    ),
    indexes=(_IndexContract("ix_cleanup_requests_session_id", ("session_id",)),),
)

_SUPERVISED_EXECUTIONS = _TableContract(
    name="supervised_executions",
    columns=(
        _ColumnContract("execution_id", sa.String(), False),
        _ColumnContract("session_id", sa.String(), False),
        _ColumnContract("action_identity", sa.String(length=64), False),
        _ColumnContract("pid", sa.Integer(), True),
        _ColumnContract("process_create_time", sa.Float(), True),
        _ColumnContract("state", sa.String(), False),
        _ColumnContract("heartbeat_at", sa.DateTime(), True),
        _ColumnContract("completed_at", sa.DateTime(), True),
    ),
    primary_key=("execution_id",),
    unique_constraints=(),
    check_constraints=(
        (
            "ck_supervised_executions_state",
            "state IN ('running', 'completed', 'cancelled', 'failed')",
        ),
    ),
    foreign_keys=(
        _ForeignKeyContract(("session_id",), "sessions", ("id",)),
    ),
    indexes=(
        _IndexContract(
            "ix_supervised_executions_session_action_identity",
            ("session_id", "action_identity"),
        ),
    ),
)

_CLEANUP_TARGETS = _TableContract(
    name="cleanup_targets",
    columns=(
        _ColumnContract("target_id", sa.String(), False),
        _ColumnContract("request_id", sa.String(), False),
        _ColumnContract("finding_id", sa.String(), False),
        _ColumnContract("target_kind", sa.String(), False),
        _ColumnContract("source_tool_use_id", sa.String(), True),
        _ColumnContract("action_identity", sa.String(length=64), False),
        _ColumnContract("supervised_execution_id", sa.String(), True),
        _ColumnContract("host_turn_id", sa.String(), True),
        _ColumnContract("observed_lifecycle", sa.String(), True),
        _ColumnContract("state", sa.String(), False),
        _ColumnContract("claimed_by", sa.String(), True),
        _ColumnContract("claim_token", sa.String(), True),
        _ColumnContract("lease_until", sa.DateTime(), True),
        _ColumnContract("completion_id", sa.String(), True),
        _ColumnContract("outcome", sa.String(), True),
        _ColumnContract("failure_reason", sa.Text(), True),
    ),
    primary_key=("target_id",),
    unique_constraints=(
        ("uq_cleanup_targets_request_finding", ("request_id", "finding_id")),
        ("uq_cleanup_targets_completion_id", ("completion_id",)),
    ),
    check_constraints=(
        (
            "ck_cleanup_targets_target_kind",
            "target_kind IN ('tool_execution', 'generation')",
        ),
        (
            "ck_cleanup_targets_state",
            "state IN ('pending', 'claimed', 'completed', 'expired', 'failed')",
        ),
        (
            "ck_cleanup_targets_claimed_by",
            "claimed_by IN ('B1', 'B2', 'D2')",
        ),
    ),
    foreign_keys=(
        _ForeignKeyContract(
            ("request_id",), "cleanup_requests", ("request_id",)
        ),
        _ForeignKeyContract(
            ("supervised_execution_id",),
            "supervised_executions",
            ("execution_id",),
        ),
    ),
    indexes=(
        _IndexContract("ix_cleanup_targets_request_id", ("request_id",)),
        _IndexContract("ix_cleanup_targets_finding_id", ("finding_id",)),
        _IndexContract(
            "ix_cleanup_targets_supervised_execution_id",
            ("supervised_execution_id",),
        ),
    ),
)


def _normalise_check_constraint(sqltext: str | None) -> str:
    return "".join((sqltext or "").lower().split())


def _sqlite_type_sql(type_: Any) -> str:
    return type_.compile(dialect=sqlite.dialect()).upper()


def _normalise_foreign_key_options(
    options: dict[str, Any] | None,
) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (str(name), str(value).upper())
            for name, value in (options or {}).items()
            if value is not None
        )
    )


def _index_problem(
    index: dict[str, Any] | None,
    expected: _IndexContract,
) -> str | None:
    if index is None:
        return f"missing index {expected.name}"
    if tuple(index.get("column_names") or ()) != expected.columns:
        return f"index {expected.name} has unexpected columns"
    if bool(index.get("unique", False)) != expected.unique:
        return f"index {expected.name} has unexpected unique mode"
    return None


def _validate_existing_table(inspector: Any, contract: _TableContract) -> None:
    problems: list[str] = []
    columns = {
        column["name"]: column for column in inspector.get_columns(contract.name)
    }
    expected_column_names = {column.name for column in contract.columns}
    missing_columns = sorted(expected_column_names - set(columns))
    if missing_columns:
        problems.append(f"missing columns {missing_columns}")
    for expected in contract.columns:
        actual = columns.get(expected.name)
        if actual is None:
            continue
        if _sqlite_type_sql(actual["type"]) != _sqlite_type_sql(expected.type_):
            problems.append(
                f"column {expected.name} has unexpected SQLite type "
                f"{_sqlite_type_sql(actual['type'])}, expected "
                f"{_sqlite_type_sql(expected.type_)}"
            )
        if actual.get("nullable") != expected.nullable:
            problems.append(f"column {expected.name} has unexpected nullability")

    primary_key = tuple(
        inspector.get_pk_constraint(contract.name).get("constrained_columns") or ()
    )
    if primary_key != contract.primary_key:
        problems.append(f"primary key is {primary_key}, expected {contract.primary_key}")

    expected_unique_constraints = set(contract.unique_constraints)
    unique_constraints = {
        (constraint.get("name"), tuple(constraint.get("column_names") or ()))
        for constraint in inspector.get_unique_constraints(contract.name)
    }
    missing_unique_constraints = expected_unique_constraints - unique_constraints
    unexpected_unique_constraints = unique_constraints - expected_unique_constraints
    if missing_unique_constraints:
        problems.append(
            "missing unique constraints "
            f"{sorted(missing_unique_constraints, key=repr)}"
        )
    if unexpected_unique_constraints:
        problems.append(
            "unexpected unique constraints "
            f"{sorted(unexpected_unique_constraints, key=repr)}"
        )

    expected_check_constraints = {
        (name, _normalise_check_constraint(sqltext))
        for name, sqltext in contract.check_constraints
    }
    check_constraints = {
        (constraint.get("name"), _normalise_check_constraint(constraint.get("sqltext")))
        for constraint in inspector.get_check_constraints(contract.name)
    }
    missing_check_constraints = expected_check_constraints - check_constraints
    unexpected_check_constraints = check_constraints - expected_check_constraints
    if missing_check_constraints:
        problems.append(
            "missing check constraints "
            f"{sorted(missing_check_constraints, key=repr)}"
        )
    if unexpected_check_constraints:
        problems.append(
            "unexpected check constraints "
            f"{sorted(unexpected_check_constraints, key=repr)}"
        )

    expected_foreign_keys = {
        (
            expected.constrained_columns,
            expected.referred_table,
            expected.referred_columns,
            expected.options,
        )
        for expected in contract.foreign_keys
    }
    foreign_keys = {
        (
            tuple(foreign_key.get("constrained_columns") or ()),
            foreign_key.get("referred_table"),
            tuple(foreign_key.get("referred_columns") or ()),
            _normalise_foreign_key_options(foreign_key.get("options")),
        )
        for foreign_key in inspector.get_foreign_keys(contract.name)
    }
    missing_foreign_keys = expected_foreign_keys - foreign_keys
    unexpected_foreign_keys = foreign_keys - expected_foreign_keys
    if missing_foreign_keys:
        problems.append(
            f"missing foreign keys {sorted(missing_foreign_keys, key=repr)}"
        )
    if unexpected_foreign_keys:
        problems.append(
            f"unexpected foreign keys {sorted(unexpected_foreign_keys, key=repr)}"
        )

    indexes = {
        index.get("name"): index for index in inspector.get_indexes(contract.name)
    }
    for expected in contract.indexes:
        problem = _index_problem(indexes.get(expected.name), expected)
        if problem:
            problems.append(problem)

    expected_index_names = {expected.name for expected in contract.indexes}
    unexpected_unique_indexes = sorted(
        name
        for name, index in indexes.items()
        if name not in expected_index_names and bool(index.get("unique", False))
    )
    if unexpected_unique_indexes:
        problems.append(f"unexpected unique indexes {unexpected_unique_indexes}")

    if problems:
        raise RuntimeError(
            f"Existing table {contract.name} is incompatible with the b9 "
            f"cleanup control schema: {'; '.join(problems)}"
        )


def _create_indexes(contract: _TableContract, *, if_not_exists: bool = False) -> None:
    for index in contract.indexes:
        op.create_index(
            index.name,
            contract.name,
            list(index.columns),
            unique=index.unique,
            if_not_exists=if_not_exists,
        )


def _upgrade_table(
    contract: _TableContract,
    create_table: Callable[..., None],
) -> None:
    if op.get_context().as_sql:
        create_table()
        _create_indexes(contract)
        return

    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if contract.name in inspector.get_table_names():
        if bind.dialect.name != "sqlite":
            raise RuntimeError(
                "Hybrid precreated cleanup schema recovery is SQLite-only; "
                f"existing b9 table {contract.name} cannot be verified on "
                f"{bind.dialect.name}"
            )
        _validate_existing_table(inspector, contract)
        return

    if bind.dialect.name == "sqlite":
        create_table(if_not_exists=True)
        _create_indexes(contract, if_not_exists=True)
        _validate_existing_table(sa.inspect(bind), contract)
        return

    create_table()
    _create_indexes(contract)


def _create_cleanup_requests(*, if_not_exists: bool = False) -> None:
    op.create_table(
        "cleanup_requests",
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("preview_id", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("settled_at", sa.DateTime(), nullable=True),
        sa.CheckConstraint(
            "state IN ('requested', 'active', 'settled')",
            name="ck_cleanup_requests_state",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            name="fk_cleanup_requests_session_id",
        ),
        sa.PrimaryKeyConstraint("request_id", name="pk_cleanup_requests"),
        sa.UniqueConstraint("preview_id", name="uq_cleanup_requests_preview_id"),
        if_not_exists=if_not_exists,
    )


def _create_supervised_executions(*, if_not_exists: bool = False) -> None:
    op.create_table(
        "supervised_executions",
        sa.Column("execution_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("action_identity", sa.String(length=64), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=True),
        sa.Column("process_create_time", sa.Float(), nullable=True),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.CheckConstraint(
            "state IN ('running', 'completed', 'cancelled', 'failed')",
            name="ck_supervised_executions_state",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            name="fk_supervised_executions_session_id",
        ),
        sa.PrimaryKeyConstraint(
            "execution_id",
            name="pk_supervised_executions",
        ),
        if_not_exists=if_not_exists,
    )


def _create_cleanup_targets(*, if_not_exists: bool = False) -> None:
    op.create_table(
        "cleanup_targets",
        sa.Column("target_id", sa.String(), nullable=False),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("finding_id", sa.String(), nullable=False),
        sa.Column("target_kind", sa.String(), nullable=False),
        sa.Column("source_tool_use_id", sa.String(), nullable=True),
        sa.Column("action_identity", sa.String(length=64), nullable=False),
        sa.Column("supervised_execution_id", sa.String(), nullable=True),
        sa.Column("host_turn_id", sa.String(), nullable=True),
        sa.Column("observed_lifecycle", sa.String(), nullable=True),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("claimed_by", sa.String(), nullable=True),
        sa.Column("claim_token", sa.String(), nullable=True),
        sa.Column("lease_until", sa.DateTime(), nullable=True),
        sa.Column("completion_id", sa.String(), nullable=True),
        sa.Column("outcome", sa.String(), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "target_kind IN ('tool_execution', 'generation')",
            name="ck_cleanup_targets_target_kind",
        ),
        sa.CheckConstraint(
            "state IN ('pending', 'claimed', 'completed', 'expired', 'failed')",
            name="ck_cleanup_targets_state",
        ),
        sa.CheckConstraint(
            "claimed_by IN ('B1', 'B2', 'D2')",
            name="ck_cleanup_targets_claimed_by",
        ),
        sa.ForeignKeyConstraint(
            ["request_id"],
            ["cleanup_requests.request_id"],
            name="fk_cleanup_targets_request_id",
        ),
        # Finding ownership is verified by the cleanup service against the
        # request session; redundancy_findings is outside this Alembic chain.
        sa.ForeignKeyConstraint(
            ["supervised_execution_id"],
            ["supervised_executions.execution_id"],
            name="fk_cleanup_targets_supervised_execution_id",
        ),
        sa.PrimaryKeyConstraint("target_id", name="pk_cleanup_targets"),
        sa.UniqueConstraint(
            "request_id",
            "finding_id",
            name="uq_cleanup_targets_request_finding",
        ),
        sa.UniqueConstraint(
            "completion_id",
            name="uq_cleanup_targets_completion_id",
        ),
        if_not_exists=if_not_exists,
    )


def upgrade() -> None:
    _upgrade_table(_CLEANUP_REQUESTS, _create_cleanup_requests)
    _upgrade_table(_SUPERVISED_EXECUTIONS, _create_supervised_executions)
    _upgrade_table(_CLEANUP_TARGETS, _create_cleanup_targets)


def downgrade() -> None:
    """Destructively remove b9 storage when returning to the a5 schema."""
    op.drop_index(
        "ix_cleanup_targets_supervised_execution_id",
        table_name="cleanup_targets",
    )
    op.drop_index("ix_cleanup_targets_finding_id", table_name="cleanup_targets")
    op.drop_index("ix_cleanup_targets_request_id", table_name="cleanup_targets")
    op.drop_table("cleanup_targets")

    op.drop_index(
        "ix_supervised_executions_session_action_identity",
        table_name="supervised_executions",
    )
    op.drop_table("supervised_executions")

    op.drop_index("ix_cleanup_requests_session_id", table_name="cleanup_requests")
    op.drop_table("cleanup_requests")
