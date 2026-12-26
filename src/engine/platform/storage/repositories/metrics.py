"""Metrics Repository — DB queries for the aggregator layer.

Encapsulates SQLAlchemy details; only queries and sorts, no business logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import func
from sqlalchemy.orm import Session as DBSession

from src.engine.platform.storage.models import (
    AgentAction,
    AgentRun,
    APICall,
    Response,
    Segment,
    Session,
    Turn,
)

# ── Lightweight query-result containers ──


@dataclass
class SessionWithCounts:
    session: Session
    turn_count: int = 0
    agent_run_count: int = 0
    segment_count: int = 0
    api_call_count: int = 0
    action_count: int = 0
    response_count: int = 0


@dataclass
class ExecutionTreeRows:
    session: Session
    turns: list[Turn] = field(default_factory=list)
    agent_runs: list[AgentRun] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    api_calls: list[APICall] = field(default_factory=list)
    actions: list[AgentAction] = field(default_factory=list)
    responses: list[Response] = field(default_factory=list)


@dataclass
class LiveMetricsRows:
    session_count: int = 0
    running_session_count: int = 0
    total_tokens: int = 0
    latest_session_id: str | None = None


# ── Repository functions ──


def get_session_by_id(db: DBSession, session_id: str) -> Session | None:
    return (
        db.query(Session)
        .filter(Session.id == session_id, Session.deleted_at.is_(None))
        .one_or_none()
    )


def list_sessions_with_counts(
    db: DBSession,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[SessionWithCounts], int]:
    """Return sessions with child-row counts, excluding soft-deleted sessions."""
    base = db.query(Session).filter(Session.deleted_at.is_(None))
    total = base.count()

    sessions = (
        base.order_by(Session.started_at.desc(), Session.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    results: list[SessionWithCounts] = []
    for s in sessions:
        results.append(
            SessionWithCounts(
                session=s,
                turn_count=db.query(Turn).filter(Turn.session_id == s.id).count(),
                agent_run_count=db.query(AgentRun).filter(AgentRun.session_id == s.id).count(),
                segment_count=db.query(Segment).filter(Segment.session_id == s.id).count(),
                api_call_count=db.query(APICall).filter(APICall.session_id == s.id).count(),
                action_count=db.query(AgentAction).filter(AgentAction.session_id == s.id).count(),
                response_count=db.query(Response).filter(Response.session_id == s.id).count(),
            )
        )
    return results, total


def get_execution_tree_rows(
    db: DBSession,
    session_id: str,
) -> ExecutionTreeRows | None:
    session = get_session_by_id(db, session_id)
    if session is None:
        return None
    return ExecutionTreeRows(
        session=session,
        turns=(
            db.query(Turn)
            .filter(Turn.session_id == session_id)
            .order_by(Turn.index.asc())
            .all()
        ),
        agent_runs=(
            db.query(AgentRun)
            .filter(AgentRun.session_id == session_id)
            .order_by(AgentRun.id.asc())
            .all()
        ),
        segments=(
            db.query(Segment)
            .filter(Segment.session_id == session_id)
            .order_by(Segment.index.asc(), Segment.id.asc())
            .all()
        ),
        api_calls=(
            db.query(APICall)
            .filter(APICall.session_id == session_id)
            .order_by(APICall.started_at.asc(), APICall.id.asc())
            .all()
        ),
        actions=(
            db.query(AgentAction)
            .filter(AgentAction.session_id == session_id)
            .order_by(AgentAction.started_at.asc(), AgentAction.id.asc())
            .all()
        ),
        responses=(
            db.query(Response)
            .filter(Response.session_id == session_id)
            .order_by(Response.created_at.asc(), Response.id.asc())
            .all()
        ),
    )


def get_top_api_calls(
    db: DBSession,
    session_id: str,
    limit: int = 10,
) -> list[APICall]:
    return (
        db.query(APICall)
        .filter(APICall.session_id == session_id)
        .order_by(APICall.total_tokens.desc(), APICall.id.asc())
        .limit(limit)
        .all()
    )


def get_top_actions(
    db: DBSession,
    session_id: str,
    limit: int = 10,
) -> list[AgentAction]:
    return (
        db.query(AgentAction)
        .filter(AgentAction.session_id == session_id)
        .order_by(AgentAction.total_tokens.desc(), AgentAction.id.asc())
        .limit(limit)
        .all()
    )


def get_live_metrics_rows(db: DBSession) -> LiveMetricsRows:
    base = db.query(Session).filter(Session.deleted_at.is_(None))
    count = base.count()
    total_tokens = db.query(func.coalesce(func.sum(Session.total_tokens), 0)).filter(
        Session.deleted_at.is_(None)
    ).scalar() or 0
    running = base.filter(Session.status == "running").count()
    latest = (
        base.order_by(Session.started_at.desc(), Session.created_at.desc()).first()
    )
    return LiveMetricsRows(
        session_count=count,
        running_session_count=running,
        total_tokens=int(total_tokens),
        latest_session_id=latest.id if latest else None,
    )
