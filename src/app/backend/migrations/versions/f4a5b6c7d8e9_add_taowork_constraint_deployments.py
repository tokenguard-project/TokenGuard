"""Add the reversible TaoWork constraint deployment ledger.

Revision ID: f4a5b6c7d8e9
Revises: e3f4a5b6c7d8
Create Date: 2026-07-25 00:00:00.000000
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "f4a5b6c7d8e9"
down_revision: Union[str, Sequence[str], None] = "e3f4a5b6c7d8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "taowork_constraint_deployments",
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("source_session_id", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("target_cwd", sa.Text(), nullable=False),
        sa.Column("replaces_deployment_id", sa.String(), nullable=True),
        sa.Column("cwd_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("evidence_source", sa.String(), nullable=False),
        sa.Column("isolation", sa.String(), nullable=False),
        sa.Column("anchor_evidence_json", sa.JSON(), nullable=False),
        sa.Column("anchor_count", sa.Integer(), nullable=False),
        sa.Column("observed_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("removed_at", sa.DateTime(), nullable=True),
        sa.Column("failure_code", sa.String(), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'active', 'removed', 'failed')",
            name="ck_taowork_constraint_deployments_status",
        ),
        sa.CheckConstraint(
            "evidence_source = 'active_taowork_powershell'",
            name="ck_taowork_constraint_deployments_evidence_source",
        ),
        sa.ForeignKeyConstraint(
            ["replaces_deployment_id"],
            ["taowork_constraint_deployments.deployment_id"],
            name="fk_taowork_constraint_deployments_replaces_deployment_id",
        ),
        sa.ForeignKeyConstraint(
            ["source_session_id"],
            ["sessions.id"],
            name="fk_taowork_constraint_deployments_source_session_id",
        ),
        sa.PrimaryKeyConstraint(
            "deployment_id",
            name="pk_taowork_constraint_deployments",
        ),
        if_not_exists=True,
    )
    op.create_index(
        "ix_taowork_constraint_deployments_source_session_id",
        "taowork_constraint_deployments",
        ["source_session_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_taowork_constraint_deployments_replaces_deployment_id",
        "taowork_constraint_deployments",
        ["replaces_deployment_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "uq_taowork_constraint_deployments_active_session",
        "taowork_constraint_deployments",
        ["source_session_id"],
        unique=True,
        if_not_exists=True,
        sqlite_where=sa.text("status = 'active'"),
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_index(
        "uq_taowork_constraint_deployments_pending_session",
        "taowork_constraint_deployments",
        ["source_session_id"],
        unique=True,
        if_not_exists=True,
        sqlite_where=sa.text("status = 'pending'"),
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_taowork_constraint_deployments_pending_session",
        table_name="taowork_constraint_deployments",
    )
    op.drop_index(
        "uq_taowork_constraint_deployments_active_session",
        table_name="taowork_constraint_deployments",
    )
    op.drop_index(
        "ix_taowork_constraint_deployments_replaces_deployment_id",
        table_name="taowork_constraint_deployments",
    )
    op.drop_index(
        "ix_taowork_constraint_deployments_source_session_id",
        table_name="taowork_constraint_deployments",
    )
    op.drop_table("taowork_constraint_deployments")
