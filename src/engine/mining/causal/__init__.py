"""engine.mining.causal — causal chain knowledge base and history-state mining."""

from src.engine.mining.causal.extractor import CausalSubchain, extract_causal_subchain
from src.engine.mining.causal.history_analyzer import (
    AnalysisResult,
    FakeRedundancyJudge,
    HighResourceCandidate,
    RedundancyJudge,
    RedundancyJudgement,
    analyze_causal_graph,
    select_high_pressure_nodes,
)
from src.engine.mining.causal.history_findings import (
    HistoryFinding,
    build_history_findings,
    save_history_findings,
)
from src.engine.mining.causal.matching import match_running_spans
from src.engine.mining.causal.query_service import (
    FakeSemanticPatternMatcher,
    SemanticPatternMatcher,
    query_chain_pattern_service,
)
from src.engine.mining.causal.schemas import (
    CausalChainOutcomeCreate,
    CausalChainPatternCreate,
    ChainPatternMatch,
    MatchRunningSpansInput,
    MatchRunningSpansOutput,
    RunningChainCandidate,
    SpanMatchDetail,
)
from src.engine.mining.causal.signature import build_chain_signature

__all__ = [
    "AnalysisResult",
    "CausalChainOutcomeCreate",
    "CausalChainPatternCreate",
    "CausalSubchain",
    "ChainPatternMatch",
    "FakeRedundancyJudge",
    "FakeSemanticPatternMatcher",
    "HighResourceCandidate",
    "HistoryFinding",
    "MatchRunningSpansInput",
    "MatchRunningSpansOutput",
    "RedundancyJudge",
    "RunningChainCandidate",
    "RedundancyJudgement",
    "SemanticPatternMatcher",
    "SpanMatchDetail",
    "analyze_causal_graph",
    "build_chain_signature",
    "build_history_findings",
    "extract_causal_subchain",
    "match_running_spans",
    "query_chain_pattern_service",
    "save_history_findings",
    "select_high_pressure_nodes",
]
