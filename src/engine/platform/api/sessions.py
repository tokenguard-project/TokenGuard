from fastapi import APIRouter, Query

from src.engine.mining.analyzer.candidate_window_generator import generate_candidate_windows
from src.engine.modeling.metrics.context_composition import compute_context_composition
from src.engine.modeling.metrics.service import (
    build_session_tree,
    get_session_detail,
    list_session_summaries,
)
from src.engine.modeling.metrics.taskflow_service import generate_task_flow
from src.engine.modeling.metrics.tool_profile import compute_tool_profiles
from src.engine.platform.api.deps import DbSession
from src.engine.platform.schemas.context_composition import ContextComposition
from src.engine.platform.schemas.no_progress_candidate import NoProgressCandidate
from src.engine.platform.schemas.session import (
    SessionDetail,
    SessionSummaryPage,
    TaskFlow,
    TreeNode,
)
from src.engine.platform.schemas.tool_profile import ToolProfile

router = APIRouter()


@router.get("", response_model=SessionSummaryPage)
async def list_sessions(
    db: DbSession,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return list_session_summaries(db, limit=limit, offset=offset)


@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str, db: DbSession):
    return get_session_detail(db, session_id)


@router.get("/{session_id}/tree", response_model=TreeNode)
async def get_session_tree(session_id: str, db: DbSession):
    return build_session_tree(db, session_id)


@router.get("/{session_id}/taskflow", response_model=TaskFlow)
async def get_session_taskflow(session_id: str, db: DbSession):
    return generate_task_flow(db, session_id)


@router.get("/{session_id}/tools", response_model=list[ToolProfile])
async def get_session_tools(session_id: str, db: DbSession):
    return compute_tool_profiles(db, session_id)


@router.get("/{session_id}/context", response_model=ContextComposition)
async def get_session_context(session_id: str, db: DbSession):
    return compute_context_composition(db, session_id)


@router.get("/{session_id}/candidates", response_model=list[NoProgressCandidate])
async def get_session_candidates(session_id: str, db: DbSession):
    return generate_candidate_windows(db, session_id)
