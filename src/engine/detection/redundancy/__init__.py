"""Redundant-behavior node location on a causal behavior graph.

Four-stage, future-free, threshold-free pipeline:
  1. Recall (``recall.py``) — purely resource-driven (cost > 0, desc).
  2. Upstream-only context (``chain.py``) + session-level IntentModel
     (``intent.py``) — both zero-downstream.
  3. Verdict ladder (``judge.py``): StructuralJudge (past-provable facts
     from ``structural_facts.py``) -> IntentJudge (LLM checklist mapping)
     -> AgenticEscalation (only on CANNOT_DECIDE).
  4. Persist (``storage.py``): categorical, ``decided_by`` recorded, no
     confidence.

Orchestrated by ``pipeline.py``. This is history-mode mining feeding a
future kill step (not in scope here) — but built future-free so the same
judges serve real-time monitoring, where a suspicious node has no
downstream yet.
"""

from __future__ import annotations

from src.engine.detection.redundancy.chain import (
    ChainEdgeSummary,
    ChainNode,
    ChainSummary,
    extract_chain,
)
from src.engine.detection.redundancy.intent import IntentModel, build_intent_model
from src.engine.detection.redundancy.judge import (
    AgenticEscalation,
    IntentJudge,
    RedundancyJudge,
    RedundancyVerdict,
    StructuralJudge,
)
from src.engine.detection.redundancy.pipeline import locate_from_db, locate_redundant_nodes
from src.engine.detection.redundancy.recall import Candidate, recall_candidates
from src.engine.detection.redundancy.storage import (
    RedundancyFinding,
    build_chain_signature,
    persist_findings,
    upsert_chain_pattern,
)
from src.engine.detection.redundancy.structural_facts import compute_structural_facts

__all__ = [
    "Candidate",
    "recall_candidates",
    "ChainNode",
    "ChainEdgeSummary",
    "ChainSummary",
    "extract_chain",
    "compute_structural_facts",
    "IntentModel",
    "build_intent_model",
    "RedundancyVerdict",
    "RedundancyJudge",
    "StructuralJudge",
    "IntentJudge",
    "AgenticEscalation",
    "RedundancyFinding",
    "persist_findings",
    "upsert_chain_pattern",
    "build_chain_signature",
    "locate_redundant_nodes",
    "locate_from_db",
]
