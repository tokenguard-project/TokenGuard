"""engine.diagnosis — pipeline stage package.

Current-state Harness: problem list, bridge, interventions, policies, suggestions.
"""

from src.engine.diagnosis.bridge import build_running_candidates, diagnose_current_session
from src.engine.diagnosis.problems import (
    CandidateRisk,
    SessionProblem,
    SessionProblemList,
    build_problem_list,
)

__all__ = [
    "build_problem_list",
    "build_running_candidates",
    "CandidateRisk",
    "diagnose_current_session",
    "SessionProblem",
    "SessionProblemList",
]
