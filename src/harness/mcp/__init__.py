"""harness.mcp — MCP query boundary for redundant risk diagnosis.

Provides schemas and the query service for interacting with the
causal-chain KB through a stable query contract.
"""

from src.harness.mcp.query import query_redundant_risk
from src.harness.mcp.schemas import (
    RedundantRiskQueryRequest,
    RedundantRiskQueryResponse,
    RiskNode,
)
__all__ = [
    "RedundantRiskQueryRequest",
    "RedundantRiskQueryResponse",
    "RiskNode",
    "query_redundant_risk",
]
