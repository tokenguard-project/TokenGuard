"""Span → live PID tree resolver for cleanup execution (CUR-RESOLVE).

Bridges the gap between KB-recommended span cleanup actions and OS process
control.  For each ``(session_id, span_id)`` pair the resolver:

1. Loads the ``OtelSpan`` ORM row.
2. Re-runs ``bind_otel_span_resources`` with a live monitor to get a fresh
   ``ProcessBinding`` — it never trusts the stale binding that may have
   been written earlier by ``otel_aggregator.py`` without a monitor.
3. Accepts only ``command_match`` bindings with ``medium`` or ``high``
   confidence.
4. Re-validates the PID is still alive, its cmdline still matches the
   span tool, and the PID is not the agent root PID.
5. Builds a ``pid_tree`` from the resolved PID plus its live children.

Design authority: span→PID terminate-cleanup design (CUR-RESOLVE).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session as DBSession

from src.engine.collection.monitoring.process_sampler import OSAdapter
from src.engine.modeling.metrics.otel_resource_binding import (
    bind_otel_span_resources,
    cmdline_matches_otel_tool,
    extract_otel_tool_name,
)
from src.engine.modeling.tool_action_identity import (
    extract_tool_action,
    process_matches_action,
)
from src.engine.platform.storage.models import OtelSpan

if TYPE_CHECKING:
    from src.engine.collection.monitoring.session_resource_monitor import SessionResourceMonitor

_logger = logging.getLogger(__name__)


@dataclass
class SpanPidResolution:
    """Result of resolving a span_id to a live PID tree.

    Attributes:
        span_id: The span that was resolved.
        executable: True if the PID tree can be passed to ``ProcessController``.
        pid_tree: Ordered list of PIDs (root first) to terminate — empty when
            not executable.
        reason: Human-readable explanation (success or failure reason).
        binding_method: The ``ProcessBinding.binding_method`` that produced the PID.
        binding_confidence: The ``ProcessBinding.confidence``.
    """

    span_id: str
    executable: bool
    pid_tree: list[int] = field(default_factory=list)
    reason: str = ""
    binding_method: str = ""
    binding_confidence: str = "low"


class SpanPidResolver:
    """Resolve cleanup span targets to live OS PID trees.

    Parameters:
        db: SQLAlchemy session for querying ``OtelSpan`` and running
            ``bind_otel_span_resources``.
        os_adapter: An :class:`OSAdapter` for live process re-validation
            (``sample_pid``, ``cmdline``, ``children``).
        monitor: Optional live :class:`SessionResourceMonitor`; passed through
            to ``bind_otel_span_resources`` so cmdline matching has access to the
            in-memory cmdline cache.  If absent (or the cache is cold),
            cmdline-based matching may fall back to ``parent_child_scan/low``
            and the resolution will be ``not_executable``.
        root_pid: The agent root PID — matched PIDs equal to this are rejected
            to prevent killing the agent's own main process.
    """

    def __init__(
        self,
        *,
        db: DBSession,
        os_adapter: OSAdapter,
        monitor: SessionResourceMonitor | None = None,
        cmdline_map: dict[int, list[str]] | None = None,
        root_pid: int | None = None,
    ) -> None:
        self._db = db
        self._os_adapter = os_adapter
        self._monitor = monitor
        self._cmdline_map = cmdline_map
        self._root_pid = root_pid

    # -- Public API ---------------------------------------------------------

    def resolve(self, session_id: str, span_id: str) -> SpanPidResolution:
        """Resolve *span_id* in *session_id* to a live PID tree.

        Returns a :class:`SpanPidResolution` — only resolutions with
        ``executable=True`` are safe to pass to :class:`ProcessController`.
        """
        # ── 1. Load the OtelSpan ──────────────────────────────────────────
        span = (
            self._db.query(OtelSpan)
            .filter(
                OtelSpan.session_id == session_id,
                OtelSpan.span_id == span_id,
            )
            .first()
        )
        if span is None:
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=f"Span {span_id} not found in session {session_id}",
            )

        # ── 2. Re-run bind_otel_span_resources with live monitor/cmdline_map ─
        # Never trust the otel_aggregator writeback — always re-bind at execution time.
        _rv, process_binding = bind_otel_span_resources(
            self._db,
            span,
            monitor=self._monitor,
            cmdline_map=self._cmdline_map,
        )

        # ── 3. Require a PID ─────────────────────────────────────────────
        pid = process_binding.pid
        if pid is None:
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=f"No PID bound to span {span_id} "
                f"(method={process_binding.binding_method}, "
                f"confidence={process_binding.confidence})",
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 4. Require command_match ─────────────────────────────────────
        if process_binding.binding_method != "command_match":
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=(
                    f"Binding method is {process_binding.binding_method}, "
                    f"not command_match — cannot safely identify the span's "
                    f"own subprocess for termination."
                ),
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 5. Require medium or high confidence ─────────────────────────
        if process_binding.confidence not in ("medium", "high"):
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=(
                    f"Binding confidence is {process_binding.confidence} — "
                    f"too low to safely terminate."
                ),
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 6. Reject agent root PID ─────────────────────────────────────
        if self._root_pid is not None and pid == self._root_pid:
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=(
                    f"Resolved PID {pid} is the agent root PID — "
                    f"refusing to terminate the agent's own main process."
                ),
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 7. Re-validate PID is alive ──────────────────────────────────
        snap = self._os_adapter.sample_pid(pid)
        if snap is None:
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=f"Resolved PID {pid} is no longer alive.",
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 8. Re-validate cmdline still matches ─────────────────────────
        span_attributes = span.attributes_json or {}
        tool_name = extract_otel_tool_name(span_attributes)
        current_cmdline = self._os_adapter.cmdline(pid)
        if tool_name.casefold() in ("bash", "workspacebash"):
            matched = process_matches_action(
                current_cmdline,
                extract_tool_action(span_attributes),
            )
        else:
            matched, _ = cmdline_matches_otel_tool(tool_name, current_cmdline)
        if not matched:
            return SpanPidResolution(
                span_id=span_id,
                executable=False,
                reason=(
                    f"Current cmdline for PID {pid} ({current_cmdline!r}) "
                    f"no longer matches span tool {tool_name!r} — "
                    f"PID may have been reused."
                ),
                binding_method=process_binding.binding_method,
                binding_confidence=process_binding.confidence,
            )

        # ── 9. Build live pid_tree ───────────────────────────────────────
        children = self._os_adapter.children(pid)
        pid_tree = [pid] + children

        _logger.info(
            "SpanPidResolver: resolved span=%s → pid_tree=%s "
            "(method=%s, confidence=%s)",
            span_id,
            pid_tree,
            process_binding.binding_method,
            process_binding.confidence,
        )

        return SpanPidResolution(
            span_id=span_id,
            executable=True,
            pid_tree=pid_tree,
            reason=(
                f"Resolved span {span_id} → PID {pid} with "
                f"{len(children)} child process(es)."
            ),
            binding_method=process_binding.binding_method,
            binding_confidence=process_binding.confidence,
        )
