"""Offline call adaptation and naming for recorded traces."""

from __future__ import annotations

import re

from src.engine.modeling.graph.direct_agent import DirectGraphContext, DirectGraphDialect
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import TraceBundle


def _result_fingerprint_text(content: str) -> str:
    """Drop Codex transport metadata, retaining literal lines in Output."""
    lines = content.splitlines(keepends=True)
    header = re.compile(r"^\s*(?:Chunk ID:|Wall time:|Original token count:)")
    if not lines or not header.match(lines[0]):
        return content
    cleaned = []
    in_output = False
    for line in lines:
        if line.strip() in {"Output:", "Final output:"}:
            in_output = True
        if not in_output and header.match(line):
            continue
        cleaned.append(line)
    return "".join(cleaned)


def offline_graph_context(trace: TraceBundle) -> DirectGraphContext:
    def project_tool(*args, **kwargs):
        raise NotImplementedError("offline graphs adapt calls directly")

    return DirectGraphContext(
        dialect=DirectGraphDialect(
            node_prefix="", source_ref_type="jsonl", tool_call_ref_type="jsonl", edge_prefix="rq1",
        ),
        project_tool=project_tool,
        scoped_action_key=lambda session_id, run_id, agent_id, call_id: f"{session_id}:{call_id}",
        adapt_call=lambda call, request_event: adapt_call(
            call, trace, cwd=request_event.cwd if request_event is not None else None,
        ),
        result_fingerprint=_result_fingerprint_text if "codex" in trace.dialect.casefold() else lambda text: text,
    )
