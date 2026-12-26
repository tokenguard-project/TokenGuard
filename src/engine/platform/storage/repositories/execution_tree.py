"""Execution Tree Repository — persist NormalizedSessionBundle to ORM 7 core tables."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any, TypeVar

from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.engine.modeling.normalizer.schemas import NormalizedSessionBundle
from src.engine.platform.schemas.ingestion import ExecutionTreeCounts, ExecutionTreePersistResult
from src.engine.platform.storage.models import (
    AgentAction,
    AgentRun,
    APICall,
    Response,
    Segment,
    Turn,
)
from src.engine.platform.storage.models import (
    Session as SessionModel,
)

ModelT = TypeVar("ModelT")

_SESSION_FIELDS = (
    "id",
    "source_path",
    "started_at",
    "ended_at",
    "status",
    "total_input_tokens",
    "total_output_tokens",
    "total_cache_read_tokens",
    "total_cache_write_tokens",
    "total_tokens",
    "estimated_cost",
)
_TURN_FIELDS = (
    "id",
    "session_id",
    "user_message_id",
    "index",
    "prompt_summary",
    "started_at",
    "ended_at",
    "status",
    "total_input_tokens",
    "total_output_tokens",
    "total_cache_read_tokens",
    "total_cache_write_tokens",
    "total_tokens",
)
_RUN_FIELDS = (
    "id",
    "session_id",
    "turn_id",
    "started_at",
    "ended_at",
    "status",
    "api_call_count",
    "action_count",
    "intermediate_response_count",
    "final_response_id",
    "total_tokens",
)
_SEGMENT_FIELDS = (
    "id",
    "session_id",
    "turn_id",
    "run_id",
    "parent_segment_id",
    "index",
    "segment_type",
    "title",
    "summary",
    "started_at",
    "ended_at",
    "confidence",
    "boundary_source",
    "total_input_tokens",
    "total_output_tokens",
    "total_cache_read_tokens",
    "total_cache_write_tokens",
    "total_tokens",
    "estimated_waste_tokens",
    "resource_usage",
    "process_binding",
)
_API_CALL_FIELDS = (
    "id",
    "session_id",
    "turn_id",
    "run_id",
    "segment_id",
    "message_id",
    "parent_message_id",
    "provider",
    "model",
    "stop_reason",
    "started_at",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "total_tokens",
    "thinking_summary",
    "text_summary",
    "resource_usage",
    "process_binding",
)
_ACTION_FIELDS = (
    "id",
    "session_id",
    "turn_id",
    "run_id",
    "segment_id",
    "api_call_id",
    "parent_action_id",
    "tool_call_id",
    "result_message_id",
    "action_type",
    "name",
    "target",
    "arguments_json",
    "result_summary",
    "started_at",
    "ended_at",
    "status",
    "error_message",
    "estimated_result_tokens",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "total_tokens",
    "resource_usage",
    "process_binding",
)
_RESPONSE_FIELDS = (
    "id",
    "session_id",
    "turn_id",
    "run_id",
    "segment_id",
    "api_call_id",
    "response_type",
    "content_summary",
    "output_tokens",
    "is_user_visible",
)


def _model_from_normalized(
    model_cls: type[ModelT],
    node: Any,
    fields: Iterable[str],
) -> ModelT:
    """Build an ORM model from a normalized node using an explicit field allowlist.

    Pydantic model fields (e.g. ResourceVector, ProcessBinding) are dumped to
    plain dicts so that SQLAlchemy JSON columns can serialise them.
    """
    kwargs: dict[str, Any] = {}
    for field in fields:
        value = getattr(node, field)
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        kwargs[field] = value
    return model_cls(**kwargs)


def _bundle_counts(bundle: NormalizedSessionBundle) -> ExecutionTreeCounts:
    return ExecutionTreeCounts(
        sessions=1,
        turns=len(bundle.turns),
        agent_runs=len(bundle.runs),
        segments=len(bundle.segments),
        api_calls=len(bundle.api_calls),
        actions=len(bundle.actions),
        responses=len(bundle.responses),
    )


def persist_execution_tree_bundle(
    db: Session,
    bundle: NormalizedSessionBundle,
    *,
    replace_existing: bool = False,
) -> ExecutionTreePersistResult:
    """Write a NormalizedSessionBundle to the 7 core Execution Tree tables."""
    session_id = bundle.session.id

    if replace_existing:
        delete_execution_tree_session(db, session_id)

    db.add(_model_from_normalized(SessionModel, bundle.session, _SESSION_FIELDS))

    for node in bundle.turns:
        db.add(_model_from_normalized(Turn, node, _TURN_FIELDS))
    for node in bundle.runs:
        db.add(_model_from_normalized(AgentRun, node, _RUN_FIELDS))
    for node in bundle.segments:
        db.add(_model_from_normalized(Segment, node, _SEGMENT_FIELDS))
    for node in bundle.api_calls:
        db.add(_model_from_normalized(APICall, node, _API_CALL_FIELDS))
    for node in bundle.actions:
        db.add(_model_from_normalized(AgentAction, node, _ACTION_FIELDS))
    for node in bundle.responses:
        db.add(_model_from_normalized(Response, node, _RESPONSE_FIELDS))

    return ExecutionTreePersistResult(
        session_id=session_id,
        inserted=_bundle_counts(bundle),
        replaced=replace_existing,
    )


def append_execution_tree_bundle(
    db: Session,
    bundle: NormalizedSessionBundle,
) -> ExecutionTreePersistResult:
    """Append new normalized nodes to an existing session and patch late tool results."""
    session = db.query(SessionModel).filter(SessionModel.id == bundle.session.id).one_or_none()
    if session is None:
        raise ValueError(f"Session {bundle.session.id} does not exist for append-only ingestion")

    for node in bundle.turns:
        db.add(_model_from_normalized(Turn, node, _TURN_FIELDS))
    for node in bundle.runs:
        db.add(_model_from_normalized(AgentRun, node, _RUN_FIELDS))
    for node in bundle.segments:
        db.add(_model_from_normalized(Segment, node, _SEGMENT_FIELDS))
    for node in bundle.api_calls:
        db.add(_model_from_normalized(APICall, node, _API_CALL_FIELDS))
    for node in bundle.actions:
        db.add(_model_from_normalized(AgentAction, node, _ACTION_FIELDS))
    for node in bundle.responses:
        db.add(_model_from_normalized(Response, node, _RESPONSE_FIELDS))

    for patch in bundle.action_patches:
        _apply_action_patch(db, bundle.session.id, patch)

    db.flush()
    _refresh_session_rollups(db, session, bundle)

    return ExecutionTreePersistResult(
        session_id=bundle.session.id,
        inserted=_bundle_counts(bundle),
        replaced=False,
    )


def _apply_action_patch(db: Session, session_id: str, patch) -> None:
    action = (
        db.query(AgentAction)
        .filter(
            AgentAction.session_id == session_id,
            AgentAction.tool_call_id == patch.tool_call_id,
        )
        .one_or_none()
    )
    if action is None:
        raise ValueError(f"Missing existing action for tool_call_id={patch.tool_call_id}")

    action.result_message_id = patch.result_message_id
    action.result_summary = patch.result_summary
    action.status = patch.status
    action.error_message = patch.error_message
    action.estimated_result_tokens = patch.estimated_result_tokens


def _refresh_session_rollups(
    db: Session,
    session: SessionModel,
    bundle: NormalizedSessionBundle,
) -> None:
    session.source_path = bundle.session.source_path or session.source_path
    session.status = bundle.session.status or session.status
    session.ended_at = _later_datetime(session.ended_at, bundle.session.ended_at)

    turn_ids = {node.id for node in bundle.turns}
    turn_ids.update(node.turn_id for node in bundle.api_calls)
    turn_ids.update(node.turn_id for node in bundle.actions if node.turn_id is not None)
    turn_ids.update(node.turn_id for node in bundle.responses)

    run_ids = {node.id for node in bundle.runs}
    run_ids.update(node.run_id for node in bundle.api_calls)
    run_ids.update(node.run_id for node in bundle.actions if node.run_id is not None)
    run_ids.update(node.run_id for node in bundle.responses)

    segment_ids = {node.id for node in bundle.segments}
    segment_ids.update(node.segment_id for node in bundle.api_calls if node.segment_id is not None)
    segment_ids.update(node.segment_id for node in bundle.actions if node.segment_id is not None)
    segment_ids.update(node.segment_id for node in bundle.responses if node.segment_id is not None)

    for turn_id in turn_ids:
        _refresh_turn(db, turn_id)
    for run_id in run_ids:
        _refresh_run(db, run_id)
    for segment_id in segment_ids:
        _refresh_segment(db, segment_id)

    _refresh_session(db, session)


def _refresh_session(db: Session, session: SessionModel) -> None:
    totals = _query_api_totals(db, session_id=session.id)
    session.total_input_tokens = totals[0]
    session.total_output_tokens = totals[1]
    session.total_cache_read_tokens = totals[2]
    session.total_cache_write_tokens = totals[3]
    session.total_tokens = totals[4]
    session.ended_at = _later_datetime(session.ended_at, totals[5])


def _refresh_turn(db: Session, turn_id: str) -> None:
    turn = db.query(Turn).filter(Turn.id == turn_id).one()
    totals = _query_api_totals(db, turn_id=turn_id)
    turn.total_input_tokens = totals[0]
    turn.total_output_tokens = totals[1]
    turn.total_cache_read_tokens = totals[2]
    turn.total_cache_write_tokens = totals[3]
    turn.total_tokens = totals[4]
    turn.ended_at = _later_datetime(turn.ended_at, totals[5])


def _refresh_run(db: Session, run_id: str) -> None:
    run = db.query(AgentRun).filter(AgentRun.id == run_id).one()
    totals = _query_api_totals(db, run_id=run_id)
    run.total_tokens = totals[4]
    run.ended_at = _later_datetime(run.ended_at, totals[5])
    run.api_call_count = db.query(APICall).filter(APICall.run_id == run_id).count()
    run.action_count = db.query(AgentAction).filter(AgentAction.run_id == run_id).count()
    total_responses = db.query(Response).filter(Response.run_id == run_id).count()
    final_response = (
        db.query(Response)
        .filter(Response.run_id == run_id, Response.is_user_visible.is_(True))
        .order_by(Response.created_at.desc())
        .first()
    )
    run.final_response_id = final_response.id if final_response is not None else None
    run.intermediate_response_count = total_responses - (1 if final_response is not None else 0)


def _refresh_segment(db: Session, segment_id: str) -> None:
    segment = db.query(Segment).filter(Segment.id == segment_id).one()
    totals = _query_api_totals(db, segment_id=segment_id)
    segment.total_input_tokens = totals[0]
    segment.total_output_tokens = totals[1]
    segment.total_cache_read_tokens = totals[2]
    segment.total_cache_write_tokens = totals[3]
    segment.total_tokens = totals[4]
    segment.ended_at = _later_datetime(segment.ended_at, totals[5])
    segment.api_call_count = db.query(APICall).filter(APICall.segment_id == segment_id).count()
    segment.action_count = (
        db.query(AgentAction).filter(AgentAction.segment_id == segment_id).count()
    )


def _query_api_totals(
    db: Session,
    *,
    session_id: str | None = None,
    turn_id: str | None = None,
    run_id: str | None = None,
    segment_id: str | None = None,
) -> tuple[int, int, int, int, int, datetime | None]:
    query = db.query(
        func.coalesce(func.sum(APICall.input_tokens), 0),
        func.coalesce(func.sum(APICall.output_tokens), 0),
        func.coalesce(func.sum(APICall.cache_read_tokens), 0),
        func.coalesce(func.sum(APICall.cache_write_tokens), 0),
        func.coalesce(func.sum(APICall.total_tokens), 0),
        func.max(APICall.started_at),
    )
    if session_id is not None:
        query = query.filter(APICall.session_id == session_id)
    if turn_id is not None:
        query = query.filter(APICall.turn_id == turn_id)
    if run_id is not None:
        query = query.filter(APICall.run_id == run_id)
    if segment_id is not None:
        query = query.filter(APICall.segment_id == segment_id)
    return query.one()


def _later_datetime(
    left: datetime | None,
    right: datetime | None,
) -> datetime | None:
    left = _normalize_datetime(left)
    right = _normalize_datetime(right)
    if left is None:
        return right
    if right is None:
        return left
    return right if right > left else left


def _normalize_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def get_execution_tree_counts(db: Session, session_id: str) -> ExecutionTreeCounts:
    """Return row counts for the 7 core tables for a given session."""
    return ExecutionTreeCounts(
        sessions=db.query(SessionModel).filter(SessionModel.id == session_id).count(),
        turns=db.query(Turn).filter(Turn.session_id == session_id).count(),
        agent_runs=db.query(AgentRun).filter(AgentRun.session_id == session_id).count(),
        segments=db.query(Segment).filter(Segment.session_id == session_id).count(),
        api_calls=db.query(APICall).filter(APICall.session_id == session_id).count(),
        actions=db.query(AgentAction).filter(AgentAction.session_id == session_id).count(),
        responses=db.query(Response).filter(Response.session_id == session_id).count(),
    )


def delete_execution_tree_session(db: Session, session_id: str) -> None:
    """Delete all rows in the 7 core Execution Tree tables for a session.

    Deletion order is reverse of FK dependency:
    responses, agent_actions, api_calls, segments, agent_runs, turns, sessions.
    """
    # FK chain: Response → APICall → Segment → AgentRun → Turn → Session
    # AgentAction touches APICall / Segment / AgentRun / Turn
    db.query(Response).filter(Response.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(AgentAction).filter(AgentAction.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(APICall).filter(APICall.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(Segment).filter(Segment.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(AgentRun).filter(AgentRun.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(Turn).filter(Turn.session_id == session_id).delete(
        synchronize_session=False
    )
    db.query(SessionModel).filter(SessionModel.id == session_id).delete(
        synchronize_session=False
    )
