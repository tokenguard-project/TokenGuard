"""add otel raw telemetry tables and trace fields

Revision ID: 5bb670caab2c
Revises: c6217b18a2f4
Create Date: 2026-05-30 10:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "5bb670caab2c"
down_revision: Union[str, Sequence[str], None] = "5d9b8c7a1e3f"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── add source_kind to sessions ──
    op.add_column("sessions", sa.Column("source_kind", sa.String(), nullable=False, server_default="jsonl_legacy"))
    op.create_index("ix_sessions_source_kind", "sessions", ["source_kind"])

    # ── add trace fields to core execution-tree tables ──
    for table in ("sessions", "turns", "agent_runs", "segments", "api_calls", "agent_actions"):
        op.add_column(table, sa.Column("trace_id", sa.String(), nullable=True))
        op.add_column(table, sa.Column("span_id", sa.String(), nullable=True))
        op.add_column(table, sa.Column("parent_span_id", sa.String(), nullable=True))
        op.add_column(table, sa.Column("source_event_id", sa.String(), nullable=True))

    op.create_index("ix_sessions_trace_id", "sessions", ["trace_id"])

    # ── otel_spans ──
    op.create_table(
        "otel_spans",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("trace_id", sa.String(), nullable=False),
        sa.Column("span_id", sa.String(), nullable=False),
        sa.Column("parent_span_id", sa.String(), nullable=True),
        sa.Column("span_name", sa.String(), nullable=False),
        sa.Column("span_kind", sa.String(), nullable=True),
        sa.Column("start_time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("end_time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("status_code", sa.String(), nullable=True),
        sa.Column("status_message", sa.String(), nullable=True),
        sa.Column("attributes_json", sa.JSON(), nullable=True),
        sa.Column("resource_attributes_json", sa.JSON(), nullable=True),
        sa.Column("dropped_attributes_count", sa.Integer(), server_default="0"),
        sa.Column("session_id", sa.String(), sa.ForeignKey("sessions.id"), nullable=True),
        sa.Column("turn_id", sa.String(), sa.ForeignKey("turns.id"), nullable=True),
        sa.Column("mapped_entity_type", sa.String(), nullable=True),
        sa.Column("mapped_entity_id", sa.String(), nullable=True),
        sa.Column("mapper_version", sa.String(), nullable=True),
        sa.Column("received_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.UniqueConstraint("trace_id", "span_id", name="uq_otel_spans_trace_span"),
    )
    op.create_index("ix_otel_spans_trace_id", "otel_spans", ["trace_id"])
    op.create_index("ix_otel_spans_span_id", "otel_spans", ["span_id"])
    op.create_index("ix_otel_spans_session_id", "otel_spans", ["session_id"])
    op.create_index("ix_otel_spans_turn_id", "otel_spans", ["turn_id"])

    # ── otel_logs ──
    op.create_table(
        "otel_logs",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("trace_id", sa.String(), nullable=True),
        sa.Column("span_id", sa.String(), nullable=True),
        sa.Column("event_id", sa.String(), nullable=True),
        sa.Column("event_sequence", sa.Integer(), nullable=True),
        sa.Column("session_id", sa.String(), nullable=True),
        sa.Column("log_body_json", sa.JSON(), nullable=True),
        sa.Column("severity_text", sa.String(), nullable=True),
        sa.Column("severity_number", sa.Integer(), nullable=True),
        sa.Column("attributes_json", sa.JSON(), nullable=True),
        sa.Column("resource_attributes_json", sa.JSON(), nullable=True),
        sa.Column("time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("observed_time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("mapped_entity_type", sa.String(), nullable=True),
        sa.Column("mapped_entity_id", sa.String(), nullable=True),
        sa.Column("mapper_version", sa.String(), nullable=True),
        sa.Column("identity_hash", sa.String(), nullable=False),
        sa.Column("received_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.UniqueConstraint("identity_hash", name="uq_otel_logs_identity_hash"),
    )
    op.create_index("ix_otel_logs_trace_id", "otel_logs", ["trace_id"])
    op.create_index("ix_otel_logs_span_id", "otel_logs", ["span_id"])
    op.create_index("ix_otel_logs_session_id", "otel_logs", ["session_id"])
    op.create_index("ix_otel_logs_identity_hash", "otel_logs", ["identity_hash"])

    # ── otel_metrics ──
    op.create_table(
        "otel_metrics",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("metric_name", sa.String(), nullable=False),
        sa.Column("metric_description", sa.String(), nullable=True),
        sa.Column("metric_unit", sa.String(), nullable=True),
        sa.Column("data_type", sa.String(), nullable=False),
        sa.Column("attributes_json", sa.JSON(), nullable=True),
        sa.Column("resource_attributes_json", sa.JSON(), nullable=True),
        sa.Column("value_json", sa.JSON(), nullable=True),
        sa.Column("time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("start_time_unix_nano", sa.Integer(), nullable=True),
        sa.Column("session_id", sa.String(), sa.ForeignKey("sessions.id"), nullable=True),
        sa.Column("identity_hash", sa.String(), nullable=False),
        sa.Column("received_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.UniqueConstraint("identity_hash", name="uq_otel_metrics_identity_hash"),
    )
    op.create_index("ix_otel_metrics_metric_name", "otel_metrics", ["metric_name"])
    op.create_index("ix_otel_metrics_session_id", "otel_metrics", ["session_id"])
    op.create_index("ix_otel_metrics_identity_hash", "otel_metrics", ["identity_hash"])

    # ── otel_ingestion_checkpoints ──
    op.create_table(
        "otel_ingestion_checkpoints",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("signal_type", sa.String(), nullable=False),
        sa.Column("last_received_at", sa.DateTime(), nullable=True),
        sa.Column("last_processed_raw_id", sa.String(), nullable=True),
        sa.Column("mapper_version", sa.String(), nullable=True),
        sa.Column("processed_count", sa.Integer(), server_default="0"),
        sa.Column("dropped_count", sa.Integer(), server_default="0"),
        sa.Column("decode_error_count", sa.Integer(), server_default="0"),
        sa.Column("status", sa.String(), server_default="idle"),
        sa.Column("error_message", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now()),
        sa.UniqueConstraint("signal_type", name="uq_otel_checkpoints_signal_type"),
    )


def downgrade() -> None:
    op.drop_table("otel_ingestion_checkpoints")
    op.drop_table("otel_metrics")
    op.drop_table("otel_logs")
    op.drop_table("otel_spans")

    op.drop_index("ix_sessions_trace_id", "sessions")

    for table in ("agent_actions", "api_calls", "segments", "agent_runs", "turns", "sessions"):
        op.drop_column(table, "source_event_id")
        op.drop_column(table, "parent_span_id")
        op.drop_column(table, "span_id")
        op.drop_column(table, "trace_id")

    op.drop_index("ix_sessions_source_kind", "sessions")
    op.drop_column("sessions", "source_kind")
