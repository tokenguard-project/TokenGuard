"""Legacy import shim for the Hermes context contract.

Phase 7 Task 8 moved every Hermes context decision into
:mod:`src.engine.agent_adapters.hermes`: the context prompt is now the joined
deny text of the plans the shared
:class:`~src.engine.agent_adapters.intervention_planner.InterventionPlanner`
produced for the session's located findings, and the gate reads only
structured Store rows.  This module keeps the two public names importable for
callers that have not migrated yet; it deliberately retains no service, no
profile renderer and no database logic of its own.
"""

from src.engine.agent_adapters.hermes import HermesContextResult, HermesContextStatus

__all__ = ["HermesContextResult", "HermesContextStatus"]
