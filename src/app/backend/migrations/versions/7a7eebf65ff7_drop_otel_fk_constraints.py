"""drop FK constraints on otel_spans.session_id and otel_metrics.session_id

Revision ID: 7a7eebf65ff7
Revises: 5bb670caab2c
Create Date: 2026-05-30 18:30:00.000000

Raw telemetry arrives before sessions are created. FK constraints on
otel_spans.session_id / otel_metrics.session_id prevent spans from
being persisted when the referenced session does not exist yet.
"""

from typing import Sequence, Union

from alembic import op


revision: str = "7a7eebf65ff7"
down_revision: Union[str, Sequence[str], None] = "5bb670caab2c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # SQLite doesn't support DROP CONSTRAINT; recreate tables without FK.

    # otel_spans: recreate without FK on session_id / turn_id
    op.execute("""
        CREATE TABLE IF NOT EXISTS otel_spans_new (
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
    op.execute("INSERT INTO otel_spans_new SELECT * FROM otel_spans")
    op.execute("DROP TABLE otel_spans")
    op.execute("ALTER TABLE otel_spans_new RENAME TO otel_spans")
    op.create_index("ix_otel_spans_trace_id", "otel_spans", ["trace_id"])
    op.create_index("ix_otel_spans_span_id", "otel_spans", ["span_id"])
    op.create_index("ix_otel_spans_session_id", "otel_spans", ["session_id"])
    op.create_index("ix_otel_spans_turn_id", "otel_spans", ["turn_id"])

    # otel_metrics: recreate session_id without FK
    op.execute("""
        CREATE TABLE IF NOT EXISTS otel_metrics_new (
            id VARCHAR PRIMARY KEY,
            metric_name VARCHAR NOT NULL,
            metric_description VARCHAR,
            metric_unit VARCHAR,
            data_type VARCHAR NOT NULL,
            attributes_json JSON,
            resource_attributes_json JSON,
            value_json JSON,
            time_unix_nano INTEGER,
            start_time_unix_nano INTEGER,
            session_id VARCHAR,
            identity_hash VARCHAR NOT NULL,
            received_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(identity_hash)
        )
    """)
    op.execute("INSERT INTO otel_metrics_new SELECT * FROM otel_metrics")
    op.execute("DROP TABLE otel_metrics")
    op.execute("ALTER TABLE otel_metrics_new RENAME TO otel_metrics")
    op.create_index("ix_otel_metrics_metric_name", "otel_metrics", ["metric_name"])
    op.create_index("ix_otel_metrics_session_id", "otel_metrics", ["session_id"])
    op.create_index("ix_otel_metrics_identity_hash", "otel_metrics", ["identity_hash"])


def downgrade() -> None:
    # Restore tables with FK placeholders (SQLite won't enforce them
    # unless PRAGMA foreign_keys=ON, but we keep the same schema shape).
    op.execute("""
        CREATE TABLE IF NOT EXISTS otel_spans_old (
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
            session_id VARCHAR REFERENCES sessions(id),
            turn_id VARCHAR REFERENCES turns(id),
            mapped_entity_type VARCHAR,
            mapped_entity_id VARCHAR,
            mapper_version VARCHAR,
            received_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(trace_id, span_id)
        )
    """)
    op.execute("INSERT INTO otel_spans_old SELECT * FROM otel_spans")
    op.execute("DROP TABLE otel_spans")
    op.execute("ALTER TABLE otel_spans_old RENAME TO otel_spans")
    op.create_index("ix_otel_spans_trace_id", "otel_spans", ["trace_id"])
    op.create_index("ix_otel_spans_span_id", "otel_spans", ["span_id"])
    op.create_index("ix_otel_spans_session_id", "otel_spans", ["session_id"])
    op.create_index("ix_otel_spans_turn_id", "otel_spans", ["turn_id"])

    op.execute("""
        CREATE TABLE IF NOT EXISTS otel_metrics_old (
            id VARCHAR PRIMARY KEY,
            metric_name VARCHAR NOT NULL,
            metric_description VARCHAR,
            metric_unit VARCHAR,
            data_type VARCHAR NOT NULL,
            attributes_json JSON,
            resource_attributes_json JSON,
            value_json JSON,
            time_unix_nano INTEGER,
            start_time_unix_nano INTEGER,
            session_id VARCHAR REFERENCES sessions(id),
            identity_hash VARCHAR NOT NULL,
            received_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(identity_hash)
        )
    """)
    op.execute("INSERT INTO otel_metrics_old SELECT * FROM otel_metrics")
    op.execute("DROP TABLE otel_metrics")
    op.execute("ALTER TABLE otel_metrics_old RENAME TO otel_metrics")
    op.create_index("ix_otel_metrics_metric_name", "otel_metrics", ["metric_name"])
    op.create_index("ix_otel_metrics_session_id", "otel_metrics", ["session_id"])
    op.create_index("ix_otel_metrics_identity_hash", "otel_metrics", ["identity_hash"])
