"""Provider call recording shared by evaluation and detection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.mining.causal.analysis_provider import (
    _low_yield_row,
    _refusal_lift_row,
    _repeat_error_row,
    _validate_low_yield_row,
    _validate_refusal_lift_row,
    _validate_repeat_error_row,
    premise_rework_questions,
)


_INCOMPLETE_PROVIDER_ERRORS = frozenset(
    {
        "provider_unavailable",
        "provider_closed",
        "rate_limited",
        "server_error",
        "connection_error",
        "unexpected_error",
        "http_error",
        "authentication_error",
        "configuration_error",
        "model_not_found",
    }
)
_ERROR_DETAIL_MAX_LENGTH = 64
_ERROR_DETAIL_EXTRA_CHARS = frozenset("_.:-")


def _safe_error_detail(value: object) -> str | None:
    """Keep only a short provider error code, never model or private text."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _ERROR_DETAIL_MAX_LENGTH:
        return None
    if not text[0].isascii() or not text[0].isalnum():
        return None
    if any(
        not (
            char.isascii()
            and (char.isalnum() or char in _ERROR_DETAIL_EXTRA_CHARS)
        )
        for char in text
    ):
        return None
    return text


class ProviderUnavailableError(RuntimeError):
    """Full RQ1 mode cannot start without a configured provider."""


@dataclass(frozen=True)
class ProviderErrorRecord:
    call_id: str
    stage: str
    error_kind: str
    intent_prefix_id: str | None = None
    candidate_id: str | None = None
    http_status: int | None = None
    error_detail: str | None = None


@dataclass(frozen=True)
class DetectorPrediction:
    call_id: str
    verdict: Literal["REDUNDANT", "NOT_REDUNDANT", "CANNOT_DECIDE"]
    decided_by: Literal["rule1", "structural", "llm", "agent", "none"]
    predicted: bool | None
    category: str
    detector_type: str
    rationale: str
    evidence_refs: tuple[str, ...] = ()
    error_reason: str | None = None
    provider_errors: tuple[ProviderErrorRecord, ...] = ()
    incomplete: bool = False
    kind: str | None = None
    # B4c: optional structured authorization/constraint metadata carried by
    # semantic/structural constraint detectors without overloading the
    # redundancy ``evidence_refs`` column.
    constraint_source_event_id: str | None = None
    constraint_clause: str | None = None
    constraint_targets: tuple[str, ...] = ()
    authorization_epoch: int | None = None


class _RecordingProvider:
    """Pass provider requests and responses through while retaining failures."""

    def __init__(self, provider: Any, call_id: str) -> None:
        self._provider = provider
        self._call_id = call_id
        self.supports_records = (
            callable(getattr(provider, "derive_intent_records", None))
            and callable(getattr(provider, "judge_triggered_action", None))
        )
        self.errors: list[ProviderErrorRecord] = []
        self.requests_by_stage = dict.fromkeys(("derive_intent_checklists", "map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error", "judge_low_yield"), 0)
        self.format_retry_count_by_stage = dict.fromkeys(self.requests_by_stage, 0)
        self.format_retry_recovered_by_stage = dict.fromkeys(self.requests_by_stage, 0)

    def _add_stage(self, stage: str, count: int = 1) -> None:
        self.requests_by_stage[stage] = self.requests_by_stage.get(stage, 0) + count
        self.format_retry_count_by_stage.setdefault(stage, 0)
        self.format_retry_recovered_by_stage.setdefault(stage, 0)

    @property
    def is_available(self) -> bool:
        return bool(getattr(self._provider, "is_available", False))

    def _record(
        self,
        *,
        stage: str,
        error_kind: str,
        intent_prefix_id: str | None = None,
        candidate_id: str | None = None,
        http_status: int | None = None,
        error_detail: str | None = None,
    ) -> None:
        self.errors.append(
            ProviderErrorRecord(
                call_id=self._call_id,
                stage=stage,
                error_kind=error_kind,
                intent_prefix_id=intent_prefix_id,
                candidate_id=candidate_id,
                http_status=http_status,
                error_detail=_safe_error_detail(error_detail),
            )
        )

    def _inspect_result(
        self,
        *,
        stage: str,
        result: Any,
        requested_ids: tuple[str, ...],
        id_field: str,
        intent_ids: dict[str, str] | None = None,
        row_field: str | None,
    ) -> None:
        retries = getattr(result, "format_retry_count", 0)
        self.requests_by_stage[stage] += getattr(result, "initial_request_count", 1) - 1 + retries
        self.format_retry_count_by_stage[stage] += retries
        self.format_retry_recovered_by_stage[stage] += getattr(result, "format_retry_recovered", 0)
        content = getattr(result, "content", None)
        error_kind = getattr(result, "error_kind", None)
        http_status = getattr(result, "http_status", None)
        error_detail = getattr(result, "error_detail", None)
        if error_kind:
            for requested_id in requested_ids:
                self._record(
                    stage=stage,
                    error_kind=str(error_kind),
                    intent_prefix_id=(intent_ids or {}).get(requested_id),
                    candidate_id=requested_id if id_field == "candidate_id" else None,
                    http_status=http_status,
                    error_detail=error_detail,
                )
            return
        if not isinstance(content, str) or not content:
            for requested_id in requested_ids:
                self._record(
                    stage=stage,
                    error_kind="empty_response",
                    intent_prefix_id=(intent_ids or {}).get(requested_id),
                    candidate_id=requested_id if id_field == "candidate_id" else None,
                    error_detail=error_detail,
                )
            return
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            payload = None
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            for requested_id in requested_ids:
                self._record(
                    stage=stage,
                    error_kind="invalid_response",
                    intent_prefix_id=(intent_ids or {}).get(requested_id),
                    candidate_id=requested_id if id_field == "candidate_id" else None,
                    error_detail=error_detail,
                )
            return

        rows_by_id = {
            str(row.get(id_field)): row
            for row in rows
            if isinstance(row, dict) and row.get(id_field) is not None
        }
        for requested_id in requested_ids:
            row = rows_by_id.get(requested_id)
            if row is None:
                error_kind = "invalid_response"
            elif row.get("error_kind"):
                error_kind = str(row["error_kind"])
            elif stage == "judge_premise_rework" and any(
                not isinstance(row.get(question), dict)
                or row[question].get("answer") not in ("yes", "no", "unknown")
                for question in premise_rework_questions()
            ):
                error_kind = "invalid_response"
            elif (
                id_field == "candidate_id" and row_field is not None
                and not isinstance(row.get(row_field), bool)
                or id_field == "intent_prefix_id"
                and not isinstance(row.get(row_field), list)
            ):
                error_kind = "invalid_response"
            else:
                continue
            self._record(
                stage=stage,
                error_kind=error_kind,
                intent_prefix_id=(
                    requested_id
                    if id_field == "intent_prefix_id"
                    else (intent_ids or {}).get(requested_id)
                ),
                candidate_id=requested_id if id_field == "candidate_id" else None,
                error_detail=error_detail,
            )

    def derive_intent_checklists(self, prefixes, *args, **kwargs):
        self.requests_by_stage["derive_intent_checklists"] += 1
        requested_ids = tuple(
            str(item["intent_prefix_id"])
            for item in prefixes
            if isinstance(item, dict) and item.get("intent_prefix_id")
        )
        intent_ids = {value: value for value in requested_ids}
        try:
            result = self._provider.derive_intent_checklists(prefixes, *args, **kwargs)
        except Exception:  # Provider/judge failures become auditable abstentions.
            for prefix_id in requested_ids:
                self._record(
                    stage="derive_intent_checklists",
                    error_kind="unexpected_error",
                    intent_prefix_id=prefix_id,
                )
            raise
        self._inspect_result(
            stage="derive_intent_checklists",
            result=result,
            requested_ids=requested_ids,
            id_field="intent_prefix_id",
            intent_ids=intent_ids,
            row_field="checklist",
        )
        return result

    def judge_premise_rework(self, cases, *args, **kwargs):
        self.requests_by_stage["judge_premise_rework"] += 1
        requested_ids = tuple(str(case["candidate_id"]) for case in cases)
        try:
            result = self._provider.judge_premise_rework(cases, *args, **kwargs)
        except Exception:
            for candidate_id in requested_ids:
                self._record(
                    stage="judge_premise_rework",
                    error_kind="unexpected_error",
                    candidate_id=candidate_id,
                )
            raise
        self._inspect_result(
            stage="judge_premise_rework", result=result,
            requested_ids=requested_ids, id_field="candidate_id", row_field=None,
        )
        return result

    def judge_repeat_error(self, case, *args, **kwargs):
        stage = "judge_repeat_error"
        self.requests_by_stage[stage] += 1
        candidate_id = (
            str(case.get("candidate_id"))
            if isinstance(case, dict) and case.get("candidate_id")
            else None
        )
        try:
            result = self._provider.judge_repeat_error(case, *args, **kwargs)
        except Exception:
            self._record(
                stage=stage, error_kind="unexpected_error", candidate_id=candidate_id
            )
            raise
        self.requests_by_stage[stage] += (
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0)
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(
            result, "format_retry_recovered", 0
        )
        content = getattr(result, "content", None)
        error_kind = getattr(result, "error_kind", None)
        error_detail = getattr(result, "error_detail", None)
        if error_kind:
            self._record(
                stage=stage, error_kind=str(error_kind), candidate_id=candidate_id,
                http_status=getattr(result, "http_status", None),
                error_detail=error_detail,
            )
        elif not isinstance(content, str) or not content:
            self._record(
                stage=stage, error_kind="empty_response", candidate_id=candidate_id,
                error_detail=error_detail,
            )
        else:
            try:
                decoded = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                decoded = None
            row = _repeat_error_row(decoded, candidate_id) if candidate_id else None
            if row is None or not _validate_repeat_error_row(row, case):
                self._record(
                    stage=stage, error_kind="invalid_response",
                    candidate_id=candidate_id, error_detail=error_detail,
                )
        return result

    def judge_refusal_lift(self, case, *args, **kwargs):
        stage = "refusal_lift"
        self._add_stage(stage)
        try:
            result = self._provider.judge_refusal_lift(case, *args, **kwargs)
        except Exception:
            self._record(
                stage=stage, error_kind="unexpected_error",
                candidate_id=(
                    str(case.get("candidate_id"))
                    if isinstance(case, dict) and case.get("candidate_id")
                    else None
                ),
            )
            raise
        self.requests_by_stage[stage] += (
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0)
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(
            result, "format_retry_recovered", 0
        )
        content = getattr(result, "content", None)
        error_kind = getattr(result, "error_kind", None)
        error_detail = getattr(result, "error_detail", None)
        if error_kind:
            self._record(
                stage=stage, error_kind=str(error_kind),
                http_status=getattr(result, "http_status", None),
                error_detail=error_detail,
            )
        elif not isinstance(content, str) or not content:
            self._record(
                stage=stage, error_kind="empty_response",
                error_detail=error_detail,
            )
        else:
            try:
                decoded = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                decoded = None
            row = _refusal_lift_row(decoded)
            if row is None or not _validate_refusal_lift_row(row, case):
                self._record(
                    stage=stage, error_kind="invalid_response",
                    error_detail=error_detail,
                )
        return result

    def judge_low_yield(self, case, *args, **kwargs):
        stage = "judge_low_yield"
        self.requests_by_stage[stage] += 1
        candidate_id = (
            str(case.get("candidate_id"))
            if isinstance(case, dict) and case.get("candidate_id")
            else None
        )
        try:
            result = self._provider.judge_low_yield(case, *args, **kwargs)
        except Exception:
            self._record(
                stage=stage, error_kind="unexpected_error", candidate_id=candidate_id
            )
            raise
        self.requests_by_stage[stage] += (
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0)
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(
            result, "format_retry_recovered", 0
        )
        content = getattr(result, "content", None)
        error_kind = getattr(result, "error_kind", None)
        error_detail = getattr(result, "error_detail", None)
        if error_kind:
            self._record(
                stage=stage, error_kind=str(error_kind), candidate_id=candidate_id,
                http_status=getattr(result, "http_status", None),
                error_detail=error_detail,
            )
        elif not isinstance(content, str) or not content:
            self._record(
                stage=stage, error_kind="empty_response", candidate_id=candidate_id,
                error_detail=error_detail,
            )
        else:
            try:
                decoded = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                decoded = None
            row = _low_yield_row(decoded, candidate_id) if candidate_id else None
            if row is None or not _validate_low_yield_row(row, case):
                self._record(
                    stage=stage, error_kind="invalid_response",
                    candidate_id=candidate_id, error_detail=error_detail,
                )
        return result

    def confirm_intent_flag(self, flag, item, checklist, action_summary, *args, candidate_id=None, later_user_entries=None, **kwargs):
        stage = "confirm_intent_flag"
        self.requests_by_stage[stage] += 1
        if later_user_entries is not None:
            kwargs["later_user_entries"] = later_user_entries
        try:
            result = self._provider.confirm_intent_flag(
                flag, item, checklist, action_summary, *args, candidate_id=candidate_id, **kwargs
            )
        except Exception:
            self._record(stage=stage, error_kind="unexpected_error", candidate_id=candidate_id)
            raise
        self.requests_by_stage[stage] += result.initial_request_count - 1 + result.format_retry_count
        self.format_retry_count_by_stage[stage] += result.format_retry_count
        self.format_retry_recovered_by_stage[stage] += result.format_retry_recovered
        if result.error_kind or not result.content:
            self._record(
                stage=stage, error_kind=result.error_kind or "empty_response",
                candidate_id=candidate_id, http_status=result.http_status,
                error_detail=getattr(result, "error_detail", None),
            )
        return result

    def derive_intent_records(self, entry_request, *args, **kwargs):
        stage = "derive_intent_records"
        self._add_stage(stage)
        try:
            result = self._provider.derive_intent_records(entry_request, *args, **kwargs)
        except Exception:
            self._record(
                stage=stage, error_kind="unexpected_error",
                intent_prefix_id=None,
            )
            raise
        self._add_stage(
            stage,
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0),
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(result, "format_retry_recovered", 0)
        if getattr(result, "error_kind", None) or not getattr(result, "content", None):
            self._record(
                stage=stage,
                error_kind=str(getattr(result, "error_kind", None) or "empty_response"),
                http_status=getattr(result, "http_status", None),
                error_detail=getattr(result, "error_detail", None),
            )
        return result

    def judge_triggered_action(self, case, *args, **kwargs):
        stage = "judge_triggered_action"
        self._add_stage(stage)
        try:
            result = self._provider.judge_triggered_action(case, *args, **kwargs)
        except Exception:
            self._record(stage=stage, error_kind="unexpected_error")
            raise
        self._add_stage(
            stage,
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0),
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(result, "format_retry_recovered", 0)
        if getattr(result, "error_kind", None) or not getattr(result, "content", None):
            self._record(
                stage=stage,
                error_kind=str(getattr(result, "error_kind", None) or "empty_response"),
                http_status=getattr(result, "http_status", None),
                error_detail=getattr(result, "error_detail", None),
            )
        return result

    def judge_single_question(self, request, *args, **kwargs):
        # A split question is still one trigger-judge request; keep its counts
        # under the same stage so reports do not gain a new column.
        stage = "judge_triggered_action"
        self._add_stage(stage)
        try:
            result = self._provider.judge_single_question(request, *args, **kwargs)
        except Exception:
            self._record(stage=stage, error_kind="unexpected_error")
            raise
        self._add_stage(
            stage,
            getattr(result, "initial_request_count", 1) - 1
            + getattr(result, "format_retry_count", 0),
        )
        self.format_retry_count_by_stage[stage] += getattr(result, "format_retry_count", 0)
        self.format_retry_recovered_by_stage[stage] += getattr(result, "format_retry_recovered", 0)
        if getattr(result, "error_kind", None) or not getattr(result, "content", None):
            self._record(
                stage=stage,
                error_kind=str(getattr(result, "error_kind", None) or "empty_response"),
                http_status=getattr(result, "http_status", None),
                error_detail=getattr(result, "error_detail", None),
            )
        return result

    def map_actions_to_checklist(self, actions, checklist, *args, **kwargs):
        self.requests_by_stage["map_actions_to_checklist"] += 1
        requested_ids = tuple(
            str(item["candidate_id"])
            for item in actions
            if isinstance(item, dict) and item.get("candidate_id")
        )
        try:
            result = self._provider.map_actions_to_checklist(
                actions, checklist, *args, **kwargs
            )
        except Exception:
            for candidate_id in requested_ids:
                self._record(
                    stage="map_actions_to_checklist",
                    error_kind="unexpected_error",
                    candidate_id=candidate_id,
                )
            raise
        self._inspect_result(
            stage="map_actions_to_checklist",
            result=result,
            requested_ids=requested_ids,
            id_field="candidate_id",
            row_field="mapped",
        )
        return result


def _prediction(
    *,
    call_id: str,
    verdict: RedundancyVerdict,
    decided_by: str,
    detector_type: str,
    evidence_refs: tuple[str, ...] = (),
    error_reason: str | None = None,
    provider_errors: tuple[ProviderErrorRecord, ...] = (),
) -> DetectorPrediction:
    normalized_verdict = verdict.verdict
    if normalized_verdict not in {"REDUNDANT", "NOT_REDUNDANT", "CANNOT_DECIDE"}:
        normalized_verdict = "CANNOT_DECIDE"
        error_reason = error_reason or "invalid_verdict"
        verdict = RedundancyVerdict(
            "CANNOT_DECIDE",
            category=verdict.category,
            rationale=verdict.rationale or "invalid_verdict",
        )
    if normalized_verdict != verdict.verdict:
        normalized_verdict = verdict.verdict
    incomplete = any(
        error.error_kind in _INCOMPLETE_PROVIDER_ERRORS for error in provider_errors
    )
    if normalized_verdict == "CANNOT_DECIDE" and error_reason is None:
        error_reason = verdict.rationale or "cannot_decide"
    return DetectorPrediction(
        call_id=call_id,
        verdict=normalized_verdict,
        decided_by=decided_by,  # type: ignore[arg-type]
        predicted=(
            True
            if normalized_verdict == "REDUNDANT"
            else False
        ),
        category=verdict.category or "goal_inflation",
        kind=verdict.kind,
        detector_type=detector_type,
        rationale=verdict.rationale,
        evidence_refs=evidence_refs,
        error_reason=error_reason,
        provider_errors=provider_errors,
        incomplete=incomplete,
    )
