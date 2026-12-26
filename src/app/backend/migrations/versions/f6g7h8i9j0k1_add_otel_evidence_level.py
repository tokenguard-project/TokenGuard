"""add otel_evidence_level column to monitoring_settings

Revision ID: f6g7h8i9j0k1
Revises: e4b2c3d1a5f6
Create Date: 2026-06-03 12:00:00.000000
"""

from typing import Sequence, Union

from alembic import op


revision: str = "f6g7h8i9j0k1"
down_revision: Union[str, Sequence[str], None] = "e4b2c3d1a5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE monitoring_settings ADD COLUMN otel_evidence_level VARCHAR DEFAULT 'higher'"
    )


def downgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS monitoring_settings_dg (
            id VARCHAR PRIMARY KEY DEFAULT 'default',
            sessions_dir VARCHAR,
            auto_import_on_startup BOOLEAN DEFAULT 1,
            redact_sensitive BOOLEAN DEFAULT 1,
            refresh_interval_seconds INTEGER DEFAULT 300,
            enable_background_monitoring BOOLEAN DEFAULT 1,
            enable_file_watcher BOOLEAN DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    op.execute("""
        INSERT INTO monitoring_settings_dg
        SELECT id, sessions_dir, auto_import_on_startup, redact_sensitive,
               refresh_interval_seconds, enable_background_monitoring,
               enable_file_watcher, created_at, updated_at
        FROM monitoring_settings
    """)
    op.execute("DROP TABLE monitoring_settings")
    op.execute("ALTER TABLE monitoring_settings_dg RENAME TO monitoring_settings")
