# See: OpenClaw OTel telemetry conventions.
# See: docs/specs/08-redundancy-locator-architecture.md
#
# WasteAnalyzer: consumes agent_actions + api_calls from DB,
# runs 5 behaviour detectors, and produces WasteFindingCreate records.
#
# Token attribution: agent_actions rows have output_tokens=0 (tokens are stored
# on api_calls).  This module joins api_calls to get real token data, splitting
# an API call's output_tokens evenly across its actions.

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.analyzer.sequence_patterns import detect_blind_retry, detect_verification_gap
from src.engine.platform.schemas.findings import WasteFindingCreate
from src.engine.platform.storage.models import AgentAction, APICall

# Threshold for "large" output tokens (determines severity for some detectors)
_LARGE_OUTPUT_THRESHOLD = 5000


def _build_token_map(
    actions: list[AgentAction], api_calls: list[APICall],
) -> dict[str, dict[str, int]]:
    """Build a lookup: action_id -> token breakdown.

    API call output_tokens are split evenly among the actions in that call.
    """
    # Count actions per API call
    actions_per_call: dict[str, int] = defaultdict(int)
    for a in actions:
        if a.api_call_id:
            actions_per_call[a.api_call_id] += 1

    # Build API call token lookup
    call_tokens: dict[str, dict[str, int]] = {}
    for ac in api_calls:
        call_tokens[ac.id] = {
            "input_tokens": ac.input_tokens or 0,
            "output_tokens": ac.output_tokens or 0,
            "cache_read_tokens": ac.cache_read_tokens or 0,
            "cache_write_tokens": ac.cache_write_tokens or 0,
            "total_tokens": ac.total_tokens or 0,
        }

    # Attribute tokens to each action
    action_tokens: dict[str, dict[str, int]] = {}
    for a in actions:
        if a.api_call_id and a.api_call_id in call_tokens:
            ct = call_tokens[a.api_call_id]
            n = max(actions_per_call[a.api_call_id], 1)
            action_tokens[a.id] = {
                "input_tokens": ct["input_tokens"] // n,
                "output_tokens": ct["output_tokens"] // n,
                "cache_read_tokens": ct["cache_read_tokens"] // n,
                "cache_write_tokens": ct["cache_write_tokens"] // n,
                "total_tokens": ct["total_tokens"] // n,
            }
        else:
            action_tokens[a.id] = {
                "input_tokens": a.input_tokens or 0,
                "output_tokens": a.output_tokens or 0,
                "cache_read_tokens": a.cache_read_tokens or 0,
                "cache_write_tokens": a.cache_write_tokens or 0,
                "total_tokens": a.total_tokens or 0,
            }

    return action_tokens


def _actions_to_events(
    actions: list[AgentAction],
    action_tokens: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    """Convert ORM AgentAction rows to lightweight event dicts for sequence detectors."""
    events: list[dict[str, Any]] = []
    for idx, a in enumerate(actions):
        tokens = action_tokens.get(a.id, {})
        events.append({
            "id": a.id,
            "index": idx,
            "action_type": a.action_type or "",
            "name": a.name or "",
            "target": a.target,
            "status": a.status or "completed",
            "error_message": a.error_message,
            "result_summary": a.result_summary,
            "output_tokens": tokens.get("output_tokens", 0),
            "total_tokens": tokens.get("total_tokens", 0),
        })
    return events


class WasteAnalyzer:
    """Detect 5 categories of wasteful behaviour in a session's agent_actions.

    Usage:
        analyzer = WasteAnalyzer()
        findings = analyzer.analyze_session(db, session_id)
    """

    def analyze_session(
        self, db: DBSession, session_id: str,
    ) -> list[WasteFindingCreate]:
        actions = (
            db.query(AgentAction)
            .filter(AgentAction.session_id == session_id)
            .order_by(AgentAction.started_at.asc(), AgentAction.id.asc())
            .all()
        )

        if not actions:
            return []

        api_calls = (
            db.query(APICall)
            .filter(APICall.session_id == session_id)
            .all()
        )

        self._tokens = _build_token_map(actions, api_calls)

        findings: list[WasteFindingCreate] = []
        findings.extend(self._detect_repetition_read(actions))
        findings.extend(self._detect_shell_loop(actions))
        findings.extend(self._detect_blind_retry(actions))
        findings.extend(self._detect_verification_gap(actions))
        findings.extend(self._detect_deadend_call(actions))
        return findings

    def _action_output(self, a: AgentAction) -> int:
        return self._tokens.get(a.id, {}).get("output_tokens", a.output_tokens or 0)

    # ── Detector 1: RepetitionRead ──────────────────────────────────────────

    def _detect_repetition_read(
        self, actions: list[AgentAction],
    ) -> list[WasteFindingCreate]:
        """Same file read >= 2 times within a session, no intermediate write."""
        reads_by_target: dict[str, list[AgentAction]] = {}
        for a in actions:
            if not _is_read_action(a):
                continue
            target = (a.target or "").strip()
            if not target:
                continue
            reads_by_target.setdefault(target, []).append(a)

        findings: list[WasteFindingCreate] = []
        for target, read_actions in reads_by_target.items():
            if len(read_actions) < 2:
                continue

            repeat_actions = read_actions[1:]
            wasted = sum(self._action_output(a) for a in repeat_actions)
            max_output = max(self._action_output(a) for a in read_actions)
            severity = "high" if max_output > _LARGE_OUTPUT_THRESHOLD else "medium"

            evidence_ids = [a.id for a in read_actions]
            findings.append(WasteFindingCreate(
                session_id=read_actions[0].session_id,
                segment_id=read_actions[0].segment_id,
                finding_type="repetition_read",
                severity=severity,
                evidence_event_ids=evidence_ids,
                wasted_tokens_estimate=wasted,
                description=(
                    f"File '{target}' read {len(read_actions)} times "
                    f"in this session without intermediate modification. "
                    f"First read may be necessary; {len(repeat_actions)} subsequent "
                    f"reads wasted approximately {wasted} output tokens."
                ),
                sequence_label=(
                    f"read({target}) → "
                    + f"[{len(read_actions) - 1} more reads] "
                    + f"→ read({target})"
                ),
            ))

        return findings

    # ── Detector 2: ShellLoop ───────────────────────────────────────────────

    def _detect_shell_loop(
        self, actions: list[AgentAction],
    ) -> list[WasteFindingCreate]:
        """Shell command fails (error in output) → same/similar command retried.

        reactive pattern; window=5.
        """
        findings: list[WasteFindingCreate] = []
        window = 5

        for i, a in enumerate(actions):
            if not _is_shell_action(a):
                continue
            if a.status != "failed" and not a.error_message:
                continue

            end = min(i + window, len(actions))
            retry_actions: list[AgentAction] = []
            for j in range(i + 1, end):
                later = actions[j]
                if _is_shell_action(later) and _similar_command(a, later):
                    retry_actions.append(later)

            if not retry_actions:
                continue

            wasted = sum(self._action_output(r) for r in retry_actions)
            evidence_ids = [a.id] + [r.id for r in retry_actions]

            cmd = (a.target or a.name or "shell")[:80]
            findings.append(WasteFindingCreate(
                session_id=a.session_id,
                segment_id=a.segment_id,
                finding_type="shell_loop",
                severity="medium",
                evidence_event_ids=evidence_ids,
                wasted_tokens_estimate=wasted,
                description=(
                    f"Shell command '{cmd}' failed (error: "
                    f"{_short(a.error_message or a.result_summary or 'unknown')}) "
                    f"and was retried {len(retry_actions)} time(s) within "
                    f"{window} events."
                ),
                sequence_label=(
                    f"shell({cmd}) failed → "
                    + " → ".join(f"shell({r.target or cmd})" for r in retry_actions)
                ),
            ))

        return findings

    # ── Detector 3: BlindRetry (delegates to sequence_patterns) ────────────

    def _detect_blind_retry(
        self, actions: list[AgentAction],
    ) -> list[WasteFindingCreate]:
        """toolResult.isError=True → no analyze/read → similar tool call."""
        events = _actions_to_events(actions, self._tokens)
        matches = detect_blind_retry(events, window=5)
        return _sequence_matches_to_findings(self, actions, matches, "blind_retry", "medium")

    # ── Detector 4: VerificationGap (delegates to sequence_patterns) ────────

    def _detect_verification_gap(
        self, actions: list[AgentAction],
    ) -> list[WasteFindingCreate]:
        """write(X) → [no read(X)] → write(X) — file written twice without verify."""
        events = _actions_to_events(actions, self._tokens)
        matches = detect_verification_gap(events, window=50)
        return _sequence_matches_to_findings(self, actions, matches, "verification_gap", "low")

    # ── Detector 5: DeadendCall ─────────────────────────────────────────────

    def _detect_deadend_call(
        self, actions: list[AgentAction],
    ) -> list[WasteFindingCreate]:
        """Tool call whose output has no downstream impact within window.

        v1: Only flags failed actions that are never retried within window,
        or actions with very large output (>threshold) with no downstream reference.
        This avoids false positives on successful enabler actions (e.g. npm install).
        """
        findings: list[WasteFindingCreate] = []
        window = 20

        for i, a in enumerate(actions):
            output = self._action_output(a)
            if output == 0:
                continue
            # Skip successful reads (handled by repetition_read), but
            # flag failed reads (e.g. file not found) as dead ends.
            if _is_read_action(a) and not (
                a.status == "failed"
                or bool(a.error_message)
                or _result_indicates_error(a.result_summary)
            ):
                continue

            # Check if retried within window (if so, not a dead end)
            end = min(i + window, len(actions))
            retried = False
            for j in range(i + 1, end):
                later = actions[j]
                if later.name == a.name and _same_target(a, later):
                    retried = True
                    break

            if retried:
                continue

            # Dead end criteria: must be a failed action, OR have very large output
            is_failed = (
                a.status == "failed"
                or bool(a.error_message)
                or _result_indicates_error(a.result_summary)
            )
            is_large = output > _LARGE_OUTPUT_THRESHOLD

            if not (is_failed or is_large):
                continue

            # For successful large-output actions, check downstream reference
            if not is_failed:
                target = (a.target or "").strip()
                name = (a.name or "").strip()
                referenced = False
                for j in range(i + 1, end):
                    later = actions[j]
                    later_target = (later.target or "").strip()
                    later_name = (later.name or "").strip()
                    if target and later_target and target in later_target:
                        referenced = True
                        break
                    if name and later_name == name:
                        referenced = True
                        break
                    if _references_output(later, a):
                        referenced = True
                        break
                if referenced:
                    continue

            severity = "high" if output > _LARGE_OUTPUT_THRESHOLD else "medium"
            label = (a.target or a.name or "unknown")[:80]
            reason = "failed and not retried" if is_failed else "no downstream reference found"
            findings.append(WasteFindingCreate(
                session_id=a.session_id,
                segment_id=a.segment_id,
                finding_type="deadend_call",
                severity=severity,
                evidence_event_ids=[a.id],
                wasted_tokens_estimate=output,
                description=(
                    f"Tool call '{a.name or 'unknown'}' "
                    f"({label}) produced ~{output} output tokens, "
                    f"{reason} within {window} events."
                ),
                sequence_label=(
                    f"{a.name or 'unknown'}({label}) → "
                    f"[{reason} within {window} events]"
                ),
            ))

        return findings


# ── Helpers ───────────────────────────────────────────────────────────────────


def _is_read_action(a: AgentAction) -> bool:
    at = (a.action_type or "").lower()
    nm = (a.name or "").lower()
    return at == "file_read" or "read" in nm


def _is_shell_action(a: AgentAction) -> bool:
    at = (a.action_type or "").lower()
    nm = (a.name or "").lower()
    return at == "shell_command" or any(kw in nm for kw in ("bash", "shell", "exec", "cmd"))


def _similar_command(a: AgentAction, b: AgentAction) -> bool:
    cmd_a = (a.target or a.name or "").strip()
    cmd_b = (b.target or b.name or "").strip()
    if not cmd_a or not cmd_b:
        return False
    if cmd_a == cmd_b:
        return True
    base_a = cmd_a.split()[0] if cmd_a else ""
    base_b = cmd_b.split()[0] if cmd_b else ""
    return base_a == base_b and len(base_a) > 0


def _references_output(later: AgentAction, earlier: AgentAction) -> bool:
    if _same_target(earlier, later):
        return True
    earlier_name = (earlier.name or "").lower()
    later_name = (later.name or "").lower()
    if earlier_name in ("search", "web_search", "grep") and later_name in ("read", "read_file"):
        return True
    return False


def _same_target(a: AgentAction, b: AgentAction) -> bool:
    t_a = (a.target or "").strip()
    t_b = (b.target or "").strip()
    return bool(t_a and t_b and t_a == t_b)


def _result_indicates_error(result_summary: str | None) -> bool:
    """Check if a result_summary string contains error indicators."""
    if not result_summary:
        return False
    lower = result_summary.lower()
    return any(kw in lower for kw in ("error", "failed", "exception", "traceback"))


def _short(text: str, max_len: int = 80) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _sequence_matches_to_findings(
    analyzer: WasteAnalyzer,
    actions: list[AgentAction],
    matches: list[dict[str, Any]],
    finding_type: str,
    severity: str,
) -> list[WasteFindingCreate]:
    """Convert sequence_patterns match dicts into WasteFindingCreate records."""
    findings: list[WasteFindingCreate] = []
    for m in matches:
        indices = m.get("evidence_indices", [])
        evidence_ids = [actions[idx].id for idx in indices if idx < len(actions)]

        wasted = 0
        if finding_type == "blind_retry":
            if len(indices) >= 2 and indices[1] < len(actions):
                wasted = analyzer._action_output(actions[indices[1]])
        elif finding_type == "verification_gap":
            if len(indices) >= 2 and indices[1] < len(actions):
                wasted = analyzer._action_output(actions[indices[1]])

        if not evidence_ids:
            continue

        first_action = actions[indices[0]] if indices else None
        findings.append(WasteFindingCreate(
            session_id=first_action.session_id if first_action else "",
            segment_id=first_action.segment_id if first_action else None,
            finding_type=finding_type,
            severity=severity,
            evidence_event_ids=evidence_ids,
            wasted_tokens_estimate=wasted,
            description=m.get("description", ""),
            sequence_label=m.get("description", ""),
        ))

    return findings
