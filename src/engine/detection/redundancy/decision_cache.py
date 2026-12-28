from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.platform.storage.models import (
    RedundancyDecisionCacheRecord,
    RedundancyIntentChecklistRecord,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _cached_entry_numbers(
    payload: dict, field: str, count: int
) -> tuple[int, ...]:
    """Read parallel 1-based entry numbers, or ``()`` for older/malformed rows."""
    values = payload.get(field)
    if (
        not isinstance(values, list)
        or len(values) != count
        or not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 1
            for value in values
        )
    ):
        return ()
    return tuple(values)


@dataclass(frozen=True)
class DecisionFingerprintInput:
    node: dict
    upstream: list[dict]
    intent_prefix: str
    checklist: tuple[str, ...]
    provider_key: str
    policy_version: str


def compute_decision_fingerprint(value: DecisionFingerprintInput) -> str:
    payload = {
        "node": value.node,
        "upstream": value.upstream,
        "intent_prefix": value.intent_prefix,
        "checklist": list(value.checklist),
        "provider_key": value.provider_key,
        "policy_version": value.policy_version,
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fingerprint_judge_case(case, *, provider_key: str, policy_version: str) -> str:
    from .intent import (  # noqa: PLC0415
        INTENT_CONFIRM_PROMPT_VERSION,
        INTENT_MAPPING_PROMPT_VERSION,
        INTENT_RECORDS_PROMPT_VERSION,
        record_payload,
        trigger_judge_prompt_version,
    )

    chain = case.chain
    if getattr(case, "trigger", ""):
        node = {
            "node_id": case.candidate.node_id,
            "resource_cost": case.candidate.resource_cost,
            "category": case.candidate.category,
            "evidence": case.candidate.evidence,
            "action_summary": case.action_summary,
            "trigger": case.trigger,
            "checks": list(case.checks),
            "user_entries": list(case.user_entries),
            "records": [record_payload(record) for record in case.records],
            "action": case.action,
            "steps_before": list(case.steps_before),
            "records_prompt_version": INTENT_RECORDS_PROMPT_VERSION,
            "trigger_prompt_version": trigger_judge_prompt_version(),
        }
        if isinstance(case.request, dict):
            for key in ("unit", "same_resource_steps", "turn_changes", "events"):
                if key in case.request:
                    node[key] = case.request[key]
        kind = getattr(case.candidate, "kind", None)
        if kind is not None:
            node["kind"] = kind
        return compute_decision_fingerprint(
            DecisionFingerprintInput(
                node=node,
                upstream=[
                    {
                        "node_id": node.node_id,
                        "kind": node.kind,
                        "what": node.what,
                        "status": node.status,
                        "entity_keys": node.entity_keys,
                    }
                    for node in chain.upstream
                ]
                + [
                    {
                        "edge": {
                            "source": edge.source,
                            "target": edge.target,
                            "edge_type": edge.edge_type,
                            "rule_id": edge.rule_id,
                        }
                    }
                    for edge in chain.edges
                ]
                + [{"root_prompt_summary": chain.root_prompt_summary}],
                intent_prefix=case.intent_prefix_hash,
                checklist=(),
                provider_key=provider_key,
                policy_version=policy_version,
            )
        )
    node = {
        "node_id": case.candidate.node_id,
        "resource_cost": case.candidate.resource_cost,
        "category": case.candidate.category,
        "evidence": case.candidate.evidence,
        "action_summary": case.action_summary,
        "mapping_prompt_version": INTENT_MAPPING_PROMPT_VERSION,
        "confirm_prompt_version": INTENT_CONFIRM_PROMPT_VERSION,
        "constraints": list(case.constraints),
    }
    if case.later_user_entries:
        node["later_user_entries"] = {
            text: list(entries) for text, entries in case.later_user_entries.items()
        }
    # A kind-less candidate keeps its pre-kind fingerprint; a kinded one never
    # shares a cache entry with another kind.
    kind = getattr(case.candidate, "kind", None)
    if kind is not None:
        node["kind"] = kind
    return compute_decision_fingerprint(
        DecisionFingerprintInput(
            node=node,
            upstream=[
                {
                    "node_id": node.node_id,
                    "kind": node.kind,
                    "what": node.what,
                    "status": node.status,
                    "entity_keys": node.entity_keys,
                }
                for node in chain.upstream
            ]
            + [
                {
                    "edge": {
                        "source": edge.source,
                        "target": edge.target,
                        "edge_type": edge.edge_type,
                        "rule_id": edge.rule_id,
                    }
                }
                for edge in chain.edges
            ]
            + [{"root_prompt_summary": chain.root_prompt_summary}],
            intent_prefix=case.intent_prefix_hash,
            checklist=case.checklist,
            provider_key=provider_key,
            policy_version=policy_version,
        )
    )


def fingerprint_premise_rework(candidate, *, provider_key: str, policy_version: str) -> str:
    """Fingerprint an E-r2 decision on the candidate's own evidence.

    The first trip's prefix, failure, observed redo and evidence time plus the
    three-question protocol version: a new redo, a changed prefix or a new
    protocol never reuses an older decision.
    """
    from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
        premise_rework_protocol_version,
    )

    return compute_decision_fingerprint(
        DecisionFingerprintInput(
            node={
                "node_id": candidate.node_id,
                "kind": candidate.kind,
                "category": candidate.category,
                "premise_rework": candidate.evidence.get("premise_rework"),
                "protocol_version": premise_rework_protocol_version(),
            },
            upstream=[],
            intent_prefix="",
            checklist=(),
            provider_key=provider_key,
            policy_version=policy_version,
        )
    )


def fingerprint_repeat_error(candidate, *, provider_key: str, policy_version: str) -> str:
    """Fingerprint a repeat-error decision on the candidate's own evidence.

    The earlier call and error, the steps between, the later request plus the
    one-question protocol version: any changed piece never reuses an older
    decision.
    """
    from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
        REPEAT_ERROR_PROTOCOL_VERSION,
    )

    return compute_decision_fingerprint(
        DecisionFingerprintInput(
            node={
                "node_id": candidate.node_id,
                "kind": candidate.kind,
                "category": candidate.category,
                "repeat_error": candidate.evidence.get("repeat_error"),
                "protocol_version": REPEAT_ERROR_PROTOCOL_VERSION,
            },
            upstream=[],
            intent_prefix="",
            checklist=(),
            provider_key=provider_key,
            policy_version=policy_version,
        )
    )


def fingerprint_low_yield(candidate, *, provider_key: str, policy_version: str) -> str:
    """Fingerprint a low-yield decision on the candidate's own evidence.

    The earlier calls and the start of their results, the later request, the
    user message plus the one-question protocol version: any changed piece
    never reuses an older decision.
    """
    from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
        low_yield_protocol_version,
    )

    return compute_decision_fingerprint(
        DecisionFingerprintInput(
            node={
                "node_id": candidate.node_id,
                "kind": candidate.kind,
                "category": candidate.category,
                "low_yield": candidate.evidence.get("low_yield"),
                "protocol_version": low_yield_protocol_version(),
            },
            upstream=[],
            intent_prefix="",
            checklist=(),
            provider_key=provider_key,
            policy_version=policy_version,
        )
    )


@dataclass(frozen=True)
class CachedDecision:
    session_id: str
    node_id: str
    fingerprint: str
    verdict: RedundancyVerdict
    decided_by: str
    provider_key: str
    policy_version: str


@dataclass(frozen=True)
class ChecklistCacheKey:
    session_id: str
    intent_prefix_hash: str
    provider_key: str
    prompt_version: str


@dataclass(frozen=True)
class CachedChecklist:
    key: ChecklistCacheKey
    checklist: tuple[str, ...]
    open_authorization: bool = False
    constraints: tuple[str, ...] = ()
    cancelled_refusal_labels: tuple[str, ...] = ()
    item_entry_numbers: tuple[int, ...] = ()
    constraint_entry_numbers: tuple[int, ...] = ()
    records: tuple = ()
    request_count: int = 0
    limit_count: int = 0
    records_protocol: bool = False


class DecisionCacheRepository:
    """Stateless ORM adapter; all values crossing its boundary are dataclasses."""

    def list_decisions(self, db: Session, session_id: str) -> list[CachedDecision]:
        rows = (
            db.query(RedundancyDecisionCacheRecord)
            .filter_by(session_id=session_id)
            .all()
        )
        return [
            decision
            for row in rows
            if (decision := self._decision_from_row(row)) is not None
        ]

    def put_decision(self, db: Session, value: CachedDecision) -> bool:
        if value.verdict.verdict not in {"REDUNDANT", "NOT_REDUNDANT"}:
            return False
        row = (
            db.query(RedundancyDecisionCacheRecord)
            .filter_by(session_id=value.session_id, node_id=value.node_id)
            .one_or_none()
        )
        if row is None:
            row = RedundancyDecisionCacheRecord(
                session_id=value.session_id, node_id=value.node_id
            )
            db.add(row)
        row.decision_fingerprint = value.fingerprint
        row.verdict = value.verdict.verdict
        row.redundant_node_ids_json = list(value.verdict.redundant_node_ids)
        row.category = value.verdict.category
        row.kind = value.verdict.kind
        row.decided_by = value.decided_by
        row.rationale = value.verdict.rationale
        row.provider_key = value.provider_key
        row.policy_version = value.policy_version
        row.updated_at = _utcnow()
        db.flush()
        return True

    def list_checklists(
        self,
        db: Session,
        *,
        session_id: str,
        provider_key: str,
        prompt_version: str,
    ) -> list[CachedChecklist]:
        rows = (
            db.query(RedundancyIntentChecklistRecord)
            .filter_by(
                session_id=session_id,
                provider_key=provider_key,
                prompt_version=prompt_version,
            )
            .all()
        )
        values = []
        for row in rows:
            key = ChecklistCacheKey(
                session_id, row.intent_prefix_hash, provider_key, prompt_version
            )
            payload = row.checklist_json
            if not isinstance(payload, dict) or not isinstance(payload.get("open_authorization"), bool):
                continue
            checklist = payload.get("checklist")
            constraints = payload.get("constraints", [])
            cancelled_labels = payload.get("cancelled_refusal_labels", [])
            raw_records = payload.get("records", [])
            from .intent import record_from_payload  # noqa: PLC0415

            records = (
                tuple(
                    record for record in (
                        record_from_payload(item) for item in raw_records
                    ) if record is not None
                )
                if isinstance(raw_records, list) else None
            )
            if (
                isinstance(checklist, list)
                and all(isinstance(item, str) and item.strip() for item in checklist)
                and isinstance(constraints, list)
                and all(
                    isinstance(constraint, str) and constraint.strip()
                    for constraint in constraints
                )
                and isinstance(cancelled_labels, list)
                and all(
                    isinstance(label, str) and label.strip()
                    for label in cancelled_labels
                )
                and records is not None
                and len(records) == len(raw_records)
            ):
                values.append(CachedChecklist(
                    key, tuple(checklist), payload["open_authorization"],
                    tuple(constraints), tuple(cancelled_labels),
                    _cached_entry_numbers(payload, "item_entry_numbers", len(checklist)),
                    _cached_entry_numbers(
                        payload, "constraint_entry_numbers", len(constraints)
                    ),
                    records,
                    int(payload.get("request_count", 0) or 0),
                    int(payload.get("limit_count", 0) or 0),
                    bool(payload.get("records_protocol", False)) or bool(records),
                ))
        return values

    def put_checklist(self, db: Session, value: CachedChecklist) -> bool:
        if not isinstance(value.checklist, (list, tuple)) or not all(
            isinstance(item, str) and item.strip() for item in value.checklist
        ):
            return False
        if not isinstance(value.open_authorization, bool):
            return False
        if not isinstance(value.constraints, (list, tuple)) or not all(
            isinstance(constraint, str) and constraint.strip()
            for constraint in value.constraints
        ):
            return False
        if not isinstance(value.cancelled_refusal_labels, (list, tuple)) or not all(
            isinstance(label, str) and label.strip()
            for label in value.cancelled_refusal_labels
        ):
            return False
        from .intent import record_from_payload, record_payload  # noqa: PLC0415

        if not isinstance(value.records, (list, tuple)) or not all(
            record_from_payload(record_payload(record)) is not None
            for record in value.records
        ):
            return False
        key = value.key
        row = (
            db.query(RedundancyIntentChecklistRecord)
            .filter_by(
                session_id=key.session_id,
                intent_prefix_hash=key.intent_prefix_hash,
                provider_key=key.provider_key,
                prompt_version=key.prompt_version,
            )
            .one_or_none()
        )
        if row is None:
            row = RedundancyIntentChecklistRecord(
                session_id=key.session_id,
                intent_prefix_hash=key.intent_prefix_hash,
                provider_key=key.provider_key,
                prompt_version=key.prompt_version,
            )
            db.add(row)
        row.checklist_json = {"checklist": list(value.checklist),
                              "open_authorization": value.open_authorization,
                              "constraints": list(value.constraints),
                              "cancelled_refusal_labels": list(
                                  value.cancelled_refusal_labels
                              ),
                              "item_entry_numbers": list(value.item_entry_numbers),
                              "constraint_entry_numbers": list(
                                  value.constraint_entry_numbers
                              ),
                              "records": [
                                  record_payload(record) for record in value.records
                              ],
                              "request_count": value.request_count,
                              "limit_count": value.limit_count,
                              "records_protocol": value.records_protocol}
        row.updated_at = _utcnow()
        db.flush()
        return True

    @staticmethod
    def _decision_from_row(row) -> CachedDecision | None:
        if row is None or row.verdict not in {"REDUNDANT", "NOT_REDUNDANT"}:
            return None
        ids = row.redundant_node_ids_json or []
        if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            return None
        return CachedDecision(
            session_id=row.session_id,
            node_id=row.node_id,
            fingerprint=row.decision_fingerprint,
            verdict=RedundancyVerdict(
                verdict=row.verdict,
                redundant_node_ids=list(ids),
                category=row.category or "",
                rationale=row.rationale or "",
                kind=row.kind or None,
            ),
            decided_by=row.decided_by or "llm",
            provider_key=row.provider_key or "",
            policy_version=row.policy_version or "",
        )
