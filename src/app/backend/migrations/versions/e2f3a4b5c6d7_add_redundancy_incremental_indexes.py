"""canonicalize duplicate graph rows and enforce uniqueness

Revision ID: e2f3a4b5c6d7
Revises: e1f2a3b4c5d6
Create Date: 2026-07-16 00:00:00.000000

Order:
  1. Create contribution tables.
  2. Back-fill legacy contributions from every row (including duplicates).
  3. Canonicalize duplicates (data already preserved in contributions).
  4. Add unique constraints.
  5. Add raw cursor indexes.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "e2f3a4b5c6d7"
down_revision: Union[str, Sequence[str], None] = "e1f2a3b4c5d6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_table(name: str) -> bool:
    conn = op.get_bind()
    insp = sa.inspect(conn)
    return name in insp.get_table_names()


def _safe_dedup(table: str, columns: list[str]) -> None:
    """Delete duplicates, keeping the row with latest (created_at, id)."""
    if not _has_table(table):
        return
    col_list = ", ".join(columns)
    op.execute(
        f"DELETE FROM {table} WHERE id NOT IN ("
        f"  SELECT id FROM ("
        f"    SELECT id, ROW_NUMBER() OVER ("
        f"      PARTITION BY {col_list} ORDER BY created_at DESC, id DESC"
        f"    ) AS rn FROM {table}"
        f"  ) WHERE rn = 1"
        f")"
    )


def _safe_unique_constraint(table: str, name: str, columns: list[str]) -> None:
    if not _has_table(table):
        return
    with op.batch_alter_table(table) as batch:
        batch.create_unique_constraint(name, columns)


def _safe_drop_unique_constraint(table: str, name: str) -> None:
    if not _has_table(table):
        return
    with op.batch_alter_table(table) as batch:
        batch.drop_constraint(name, type_="unique")


def upgrade() -> None:
    # ── 1. Create contribution tables ──────────────────────────────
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

    # ── 2. Back-fill legacy contributions BEFORE deletion ──────────
    # Finding contributions: one row per (session_id, node_id), preserving
    # each row's criteria, evidence, and metadata.  Duplicate rows each get
    # their own contribution (with the original finding id baked into the
    # source candidate key) so no data is silently dropped.
    if _has_table("redundancy_findings"):
        op.execute(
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
        )

    # Pattern contributions: one row per observed session.  When
    # observed_sessions is a valid JSON array we expand it; otherwise
    # we fall back to first_seen_session_id.  Duplicate keys are avoided
    # by using the pattern row id as part of the source_key.
    if _has_table("causal_chain_patterns"):
        # Patterns with observed_sessions JSON → one contribution per session.
        op.execute(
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
        )
        # Fallback: patterns without observed_sessions.
        op.execute(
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
        )

    # ── 3. Canonicalize duplicates ─────────────────────────────────
    # Contributions were back-filled above, so every row's data is
    # preserved.  We can now safely delete duplicates.
    _safe_dedup("behavior_nodes", ["session_id", "node_id"])
    _safe_dedup("causal_edges", ["session_id", "edge_id"])
    _safe_dedup("redundancy_findings", ["session_id", "node_id"])

    # Patterns: reparent outcomes before deleting duplicate patterns.
    if _has_table("causal_chain_patterns") and _has_table("causal_chain_outcomes"):
        _merge_pattern_duplicates()

    # ── 4. Add unique constraints ──────────────────────────────────
    _safe_unique_constraint("behavior_nodes", "uq_behavior_nodes_session_node", ["session_id", "node_id"])
    _safe_unique_constraint("causal_edges", "uq_causal_edges_session_edge", ["session_id", "edge_id"])
    _safe_unique_constraint("causal_chain_patterns", "uq_causal_chain_patterns_signature", ["chain_signature"])
    _safe_unique_constraint("redundancy_findings", "uq_redundancy_findings_session_node", ["session_id", "node_id"])

    # ── 5. Raw cursor indexes ─────────────────────────────────────
    if _has_table("otel_spans"):
        op.create_index(
            "ix_otel_spans_session_received_id",
            "otel_spans",
            ["session_id", "received_at", "id"],
        )
    if _has_table("otel_logs"):
        op.create_index(
            "ix_otel_logs_session_received_id",
            "otel_logs",
            ["session_id", "received_at", "id"],
        )


def _merge_pattern_duplicates() -> None:
    """Merge duplicate pattern rows and reparent outcomes.

    Creates a temporary mapping table, merges false_positive_count across
    ALL rows (including the canonical one), propagates enabled=true from
    any duplicate to the canonical, reparents outcomes, then deletes
    non-canonical rows.
    """
    op.execute(
        "CREATE TEMPORARY TABLE _pattern_canonical_map ("
        "  old_id TEXT PRIMARY KEY,"
        "  canonical_id TEXT NOT NULL"
        ")"
    )
    # Map every duplicate to the canonical row for that chain_signature.
    op.execute(
        "INSERT INTO _pattern_canonical_map (old_id, canonical_id)"
        " SELECT p.id, ("
        "  SELECT p2.id FROM causal_chain_patterns p2"
        "  WHERE p2.chain_signature = p.chain_signature"
        "  ORDER BY p2.created_at DESC, p2.id DESC LIMIT 1"
        " )"
        " FROM causal_chain_patterns p"
        " WHERE p.id != ("
        "  SELECT p3.id FROM causal_chain_patterns p3"
        "  WHERE p3.chain_signature = p.chain_signature"
        "  ORDER BY p3.created_at DESC, p3.id DESC LIMIT 1"
        " )"
    )
    # Merge false_positive_count: sum over ALL rows (canonical + duplicates).
    op.execute(
        "UPDATE causal_chain_patterns SET false_positive_count = ("
        "  SELECT COALESCE(SUM(p_all.false_positive_count), 0)"
        "  FROM causal_chain_patterns p_all"
        "  WHERE p_all.chain_signature = causal_chain_patterns.chain_signature"
        "  AND p_all.false_positive_count IS NOT NULL"
        ")"
        " WHERE id IN (SELECT canonical_id FROM _pattern_canonical_map)"
    )
    # enabled: true if any row in the group is enabled.
    op.execute(
        "UPDATE causal_chain_patterns SET enabled = 1 WHERE id IN ("
        "  SELECT DISTINCT m.canonical_id FROM _pattern_canonical_map m"
        "  INNER JOIN causal_chain_patterns p ON p.id = m.old_id"
        "  WHERE p.enabled = 1"
        ")"
    )
    # Reparent outcomes before deleting duplicates.
    op.execute(
        "UPDATE causal_chain_outcomes SET pattern_id = ("
        "  SELECT m.canonical_id FROM _pattern_canonical_map m"
        "  WHERE m.old_id = causal_chain_outcomes.pattern_id"
        ") WHERE EXISTS ("
        "  SELECT 1 FROM _pattern_canonical_map m"
        "  WHERE m.old_id = causal_chain_outcomes.pattern_id"
        ")"
    )
    # Delete the duplicates.
    op.execute(
        "DELETE FROM causal_chain_patterns WHERE id IN ("
        "  SELECT old_id FROM _pattern_canonical_map"
        ")"
    )
    op.execute("DROP TABLE IF EXISTS _pattern_canonical_map")


def downgrade() -> None:
    # 5. Drop cursor indexes
    if _has_table("otel_logs"):
        op.drop_index(
            "ix_otel_logs_session_received_id", table_name="otel_logs"
        )
    if _has_table("otel_spans"):
        op.drop_index(
            "ix_otel_spans_session_received_id", table_name="otel_spans"
        )

    # 4. Drop unique constraints using batch mode (SQLite-safe).
    _safe_drop_unique_constraint("redundancy_findings", "uq_redundancy_findings_session_node")
    _safe_drop_unique_constraint("causal_chain_patterns", "uq_causal_chain_patterns_signature")
    _safe_drop_unique_constraint("causal_edges", "uq_causal_edges_session_edge")
    _safe_drop_unique_constraint("behavior_nodes", "uq_behavior_nodes_session_node")

    # 1. Drop contribution tables
    op.drop_table("causal_chain_pattern_contributions")
    op.drop_table("redundancy_finding_contributions")
