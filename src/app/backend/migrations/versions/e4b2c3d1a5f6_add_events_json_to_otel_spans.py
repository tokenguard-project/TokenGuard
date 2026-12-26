"""add events_json column to otel_spans

Revision ID: e4b2c3d1a5f6
Revises: 7a7eebf65ff7
Create Date: 2026-06-02 21:00:00.000000

OTEL_LOG_TOOL_CONTENT=1 causes Claude Code to emit span events (e.g. tool.output)
containing tool input/output content. This column stores those events as JSON.
"""

from typing import Sequence, Union

from alembic import op


revision: str = "e4b2c3d1a5f6"
down_revision: Union[str, Sequence[str], None] = "7a7eebf65ff7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE otel_spans ADD COLUMN events_json JSON")


def downgrade() -> None:
    # SQLite does not support DROP COLUMN; recreate table without events_json.
    op.execute("""
        CREATE TABLE IF NOT EXISTS otel_spans_dg (
            id VARCHAR PRIMARY KEY,
            trace_id VARCHAR NOT NULL,
            span_id VARCHAR NOT NULL,
            parent_span_id VARCHAR,
            span_name VARCHAR NOT NULL,
            span_kind VARCHAR,
            start_time_unix_nano INTEGER,
            end_time_unix_nano INTEGER,
            status_code VARCHAR,
            status_message VARCHAR,
            attributes_json JSON,
            resource_attributes_json JSON,
            dropped_attributes_count INTEGER DEFAULT 0,
            session_id VARCHAR,
            turn_id VARCHAR,
            mapped_entity_type VARCHAR,
            mapped_entity_id VARCHAR,
            mapper_version VARCHAR,
            received_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(trace_id, span_id)
        )
    """)
    op.execute("""
        INSERT INTO otel_spans_dg
        SELECT id, trace_id, span_id, parent_span_id, span_name, span_kind,
               start_time_unix_nano, end_time_unix_nano, status_code, status_message,
               attributes_json, resource_attributes_json, dropped_attributes_count,
               session_id, turn_id, mapped_entity_type, mapped_entity_id,
               mapper_version, received_at, created_at
        FROM otel_spans
    """)
    op.execute("DROP TABLE otel_spans")
    op.execute("ALTER TABLE otel_spans_dg RENAME TO otel_spans")
    op.create_index("ix_otel_spans_trace_id", "otel_spans", ["trace_id"])
    op.create_index("ix_otel_spans_span_id", "otel_spans", ["span_id"])
    op.create_index("ix_otel_spans_session_id", "otel_spans", ["session_id"])
    op.create_index("ix_otel_spans_turn_id", "otel_spans", ["turn_id"])
