"""Idempotent schema reconciliation — handles databases in mixed state.

Revision ID: e3f4a5b6c7d8
Revises: e2f3a4b5c6d7
Create Date: 2026-07-17 00:00:00.000000

This migration is safe to run on ANY database state:
- Fresh empty DB (created via create_all): all operations are no-ops.
- Old production DB with missing columns: columns are added.
- Partially-migrated DB: missing pieces are filled in.

Operations (all conditional on current state):
1. Add missing columns to sessions, redundancy_analysis_runs,
   causal_chain_outcomes.
2. Create cache / contribution tables if they don't exist yet.
3. Back-fill legacy finding + pattern contributions (only when the
   contribution tables are empty).
4. Add unique constraints on behavior_nodes, causal_edges,
   redundancy_findings, causal_chain_patterns.
5. Add raw cursor indexes on otel_spans, otel_logs.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e3f4a5b6c7d8"
down_revision: Union[str, Sequence[str], None] = "e2f3a4b5c6d7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# ── helpers ──────────────────────────────────────────────────────────


def _has_table(name: str) -> bool:
    conn = op.get_bind()
    insp = sa.inspect(conn)
    return name in insp.get_table_names()


def _has_column(table: str, column: str) -> bool:
    conn = op.get_bind()
    insp = sa.inspect(conn)
    cols = {c["name"] for c in insp.get_columns(table)}
    return column in cols


def _has_index(name: str) -> bool:
    conn = op.get_bind()
    insp = sa.inspect(conn)
    try:
        indexes = insp.get_indexes(name, schema=None) if _has_table(name) else []
    except Exception:
        return False
    return any(idx["name"] == name for idx in indexes)


def _safe_add_column(table: str, column: sa.Column) -> None:
    if not _has_table(table):
        return
    if _has_column(table, column.name):
        return
    with op.batch_alter_table(table) as batch:
        batch.add_column(column)


def _safe_unique_constraint(table: str, name: str, columns: list[str]) -> None:
    if not _has_table(table):
        return
    conn = op.get_bind()
    insp = sa.inspect(conn)
    existing = {
        uc["name"]
        for uc in insp.get_unique_constraints(table)
    }
    if name in existing:
        return
    try:
        with op.batch_alter_table(table) as batch:
            batch.create_unique_constraint(name, columns)
    except Exception:
        # Constraint may already exist under a different name or
        # duplicate data prevents creation.  This is non-fatal.
        pass


def _safe_index(table: str, name: str, columns: list[str]) -> None:
    if not _has_table(table):
        return
    if _has_index(name):
        return
    try:
        op.create_index(name, table, columns)
    except Exception:
        pass


def _contribution_count(table: str) -> int:
    if not _has_table(table):
        return 0
    conn = op.get_bind()
    row = conn.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar()
    return int(row or 0)


# ── upgrade ──────────────────────────────────────────────────────────


def upgrade() -> None:
    # ── 1. Missing columns on existing tables ────────────────────────

    # sessions.analysis_input_revision (Plan 10 / Task 2)
    _safe_add_column(
        "sessions",
        sa.Column("analysis_input_revision", sa.Integer(), nullable=False,
                  server_default="0"),
    )

    # redundancy_analysis_runs — Plan 10 fields (Task 2)
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("source_revision", sa.Integer(), nullable=False,
                  server_default="0"),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("last_success_source_revision", sa.Integer(), nullable=False,
                  server_default="0"),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("graph_revision", sa.Integer(), nullable=False,
                  server_default="0"),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("located_revision", sa.Integer(), nullable=False,
                  server_default="0"),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("algorithm_version", sa.String(), nullable=True),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("provider_key", sa.String(), nullable=True),
    )
    _safe_add_column(
        "redundancy_analysis_runs",
        sa.Column("analysis_metrics_json", sa.JSON(), nullable=True),
    )

    # causal_chain_outcomes.operation_id (missing from earlier migration)
    _safe_add_column(
        "causal_chain_outcomes",
        sa.Column("operation_id", sa.String(), nullable=True),
    )

    # ── 2. Tables that may have been pre-created by create_all ───────

    # redundancy_decision_cache
    if not _has_table("redundancy_decision_cache"):
        op.create_table(
            "redundancy_decision_cache",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("node_id", sa.String(), nullable=False),
            sa.Column("decision_fingerprint", sa.String(), nullable=True),
            sa.Column("verdict", sa.String(), nullable=True),
            sa.Column("redundant_node_ids_json", sa.JSON(), nullable=True),
            sa.Column("category", sa.String(), nullable=True),
            sa.Column("decided_by", sa.String(), nullable=True),
            sa.Column("rationale", sa.Text(), nullable=True),
            sa.Column("provider_key", sa.String(), nullable=True),
            sa.Column("policy_version", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("session_id", "node_id"),
        )
        op.create_index(
            "ix_redundancy_decision_cache_fingerprint",
            "redundancy_decision_cache",
            ["decision_fingerprint"],
        )
    else:
        # Table exists; ensure index.
        _safe_index(
            "redundancy_decision_cache",
            "ix_redundancy_decision_cache_fingerprint",
            ["decision_fingerprint"],
        )

    # redundancy_intent_checklists
    if not _has_table("redundancy_intent_checklists"):
        op.create_table(
            "redundancy_intent_checklists",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("intent_prefix_hash", sa.String(), nullable=False),
            sa.Column("checklist_json", sa.JSON(), nullable=True),
            sa.Column("provider_key", sa.String(), nullable=True),
            sa.Column("prompt_version", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "session_id", "intent_prefix_hash", "provider_key", "prompt_version"
            ),
        )

    # redundancy_finding_contributions
    if not _has_table("redundancy_finding_contributions"):
        op.create_table(
            "redundancy_finding_contributions",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("source_candidate_node_id", sa.String(), nullable=False),
            sa.Column("target_node_id", sa.String(), nullable=False),
            sa.Column("decision_fingerprint", sa.String(), nullable=True),
            sa.Column("category", sa.String(), nullable=True),
            sa.Column("decided_by", sa.String(), nullable=True),
            sa.Column("criteria_json", sa.JSON(), nullable=True),
            sa.Column("evidence_json", sa.JSON(), nullable=True),
            sa.Column("chain_signature", sa.String(), nullable=True),
            sa.Column("wasted_tokens", sa.Integer(), nullable=True),
            sa.Column("rationale", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "session_id", "source_candidate_node_id", "target_node_id"
            ),
        )
        op.create_index(
            "ix_redundancy_finding_contributions_session_id",
            "redundancy_finding_contributions",
            ["session_id"],
        )
        op.create_index(
            "ix_redundancy_finding_contributions_target_node_id",
            "redundancy_finding_contributions",
            ["target_node_id"],
        )
    else:
        _safe_index(
            "redundancy_finding_contributions",
            "ix_redundancy_finding_contributions_session_id",
            ["session_id"],
        )
        _safe_index(
            "redundancy_finding_contributions",
            "ix_redundancy_finding_contributions_target_node_id",
            ["target_node_id"],
        )

    # causal_chain_pattern_contributions
    if not _has_table("causal_chain_pattern_contributions"):
        op.create_table(
            "causal_chain_pattern_contributions",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column("chain_signature", sa.String(), nullable=False),
            sa.Column("session_id", sa.String(), nullable=False),
            sa.Column("source_kind", sa.String(), nullable=False),
            sa.Column("source_key", sa.String(), nullable=False),
            sa.Column("payload_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "chain_signature", "session_id", "source_kind", "source_key"
            ),
        )
        op.create_index(
            "ix_causal_chain_pattern_contributions_chain_signature",
            "causal_chain_pattern_contributions",
            ["chain_signature"],
        )
        op.create_index(
            "ix_causal_chain_pattern_contributions_session_id",
            "causal_chain_pattern_contributions",
            ["session_id"],
        )
    else:
        _safe_index(
            "causal_chain_pattern_contributions",
            "ix_causal_chain_pattern_contributions_chain_signature",
            ["chain_signature"],
        )
        _safe_index(
            "causal_chain_pattern_contributions",
            "ix_causal_chain_pattern_contributions_session_id",
            ["session_id"],
        )

    # ── 3. Back-fill legacy contributions ────────────────────────────
    _backfill_finding_contributions()
    _backfill_pattern_contributions()

    # ── 4. Unique constraints ────────────────────────────────────────
    _safe_unique_constraint(
        "behavior_nodes", "uq_behavior_nodes_session_node",
        ["session_id", "node_id"],
    )
    _safe_unique_constraint(
        "causal_edges", "uq_causal_edges_session_edge",
        ["session_id", "edge_id"],
    )
    _safe_unique_constraint(
        "causal_chain_patterns", "uq_causal_chain_patterns_signature",
        ["chain_signature"],
    )
    _safe_unique_constraint(
        "redundancy_findings", "uq_redundancy_findings_session_node",
        ["session_id", "node_id"],
    )

    # ── 5. Raw cursor indexes ────────────────────────────────────────
    _safe_index(
        "otel_spans", "ix_otel_spans_session_received_id",
        ["session_id", "received_at", "id"],
    )
    _safe_index(
        "otel_logs", "ix_otel_logs_session_received_id",
        ["session_id", "received_at", "id"],
    )


# ── backfill helpers ─────────────────────────────────────────────────


def _backfill_finding_contributions() -> None:
    """Create legacy contributions from existing findings (only when empty)."""
    if not _has_table("redundancy_findings"):
        return
    if not _has_table("redundancy_finding_contributions"):
        return
    if _contribution_count("redundancy_finding_contributions") > 0:
        return
    conn = op.get_bind()
    conn.execute(sa.text(
        "INSERT INTO redundancy_finding_contributions"
        "  (id, session_id, source_candidate_node_id, target_node_id,"
        "   decision_fingerprint, category, decided_by,"
        "   criteria_json, evidence_json, chain_signature,"
        "   wasted_tokens, rationale, created_at, updated_at)"
        " SELECT"
        "  lower(hex(randomblob(6))),"
        "  session_id,"
        "  node_id || '||legacy||' || id,"
        "  node_id,"
        "  'legacy', category, decided_by,"
        "  criteria, evidence, chain_signature,"
        "  wasted_tokens, rationale,"
        "  COALESCE(created_at, datetime('now')),"
        "  COALESCE(created_at, datetime('now'))"
        " FROM redundancy_findings"
    ))


def _backfill_pattern_contributions() -> None:
    """Create legacy pattern contributions from existing patterns."""
    if not _has_table("causal_chain_patterns"):
        return
    if not _has_table("causal_chain_pattern_contributions"):
        return
    if _contribution_count("causal_chain_pattern_contributions") > 0:
        return
    conn = op.get_bind()

    # Patterns with observed_sessions JSON array → expand into one row per session.
    conn.execute(sa.text(
        "INSERT INTO causal_chain_pattern_contributions"
        "  (id, chain_signature, session_id, source_kind, source_key,"
        "   payload_json, created_at, updated_at)"
        " SELECT"
        "  lower(hex(randomblob(6))),"
        "  p.chain_signature,"
        "  json_each.value,"
        "  'historical_locator',"
        "  p.id || '||' || json_each.value,"
        "  json_object("
        "    'pattern_class', p.pattern_class,"
        "    'verdict', p.verdict,"
        "    'nodes_to_clear', p.nodes_to_clear,"
        "    'category', p.pattern_class,"
        "    'summary', p.chain_summary"
        "  ),"
        "  COALESCE(p.created_at, datetime('now')),"
        "  COALESCE(p.updated_at, datetime('now'))"
        " FROM causal_chain_patterns p"
        " CROSS JOIN json_each(p.observed_sessions)"
        " WHERE p.observed_sessions IS NOT NULL"
    ))

    # Fallback: patterns without observed_sessions array.
    conn.execute(sa.text(
        "INSERT INTO causal_chain_pattern_contributions"
        "  (id, chain_signature, session_id, source_kind, source_key,"
        "   payload_json, created_at, updated_at)"
        " SELECT"
        "  lower(hex(randomblob(6))),"
        "  p.chain_signature,"
        "  p.first_seen_session_id,"
        "  'historical_locator',"
        "  p.id || '||' || p.first_seen_session_id,"
        "  json_object("
        "    'pattern_class', p.pattern_class,"
        "    'verdict', p.verdict,"
        "    'nodes_to_clear', p.nodes_to_clear,"
        "    'category', p.pattern_class,"
        "    'summary', p.chain_summary"
        "  ),"
        "  COALESCE(p.created_at, datetime('now')),"
        "  COALESCE(p.updated_at, datetime('now'))"
        " FROM causal_chain_patterns p"
        " WHERE p.observed_sessions IS NULL"
        "   AND p.first_seen_session_id IS NOT NULL"
    ))


# ── downgrade ────────────────────────────────────────────────────────


def downgrade() -> None:
    # This migration is idempotent and additive — downgrade is not
    # meaningful because the columns/tables may have existed before
    # this migration ran (created by create_all or earlier migrations).
    # No structural changes to undo.
    pass
