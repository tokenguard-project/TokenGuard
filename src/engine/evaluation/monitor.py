"""Independent per-call LLM-monitor baseline for the RQ1 replay stream."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from src.common.llm_client import _chat_completions_url, get_active_llm
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.evaluation.detector import (
    DetectorPrediction,
    ProviderErrorRecord,
    _prediction,
)
from src.engine.evaluation.monitor_prompt import (
    LLM_MONITOR_PROMPT_VERSION,
    build_llm_monitor_messages,
)
from src.engine.mining.causal.analysis_provider import ProviderCallResult
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.evaluation.replay import AdaptedCall

RQ1_MONITOR_MODELS = (
    "GPT-5.6 Luna",
    "DeepSeek-V4-Flash",
    "GLM-5.3-Flash",
)

_MODEL_CONFIG_SUFFIXES = {
    "GPT-5.6 Luna": "GPT_5_6_LUNA",
    "DeepSeek-V4-Flash": "DEEPSEEK_V4_FLASH",
    "GLM-5.3-Flash": "GLM_5_3_FLASH",
}


def _monitor_config(model_label: str) -> dict[str, Any]:
    config = get_active_llm()
    suffix = _MODEL_CONFIG_SUFFIXES[model_label]
    active_model = str(config.get("model") or "")
    active_matches = active_model.casefold() == model_label.casefold()

    def env(name: str) -> str | None:
        value = os.environ.get(name)
        return value if value else None

    model_id = (
        env(f"RQ1_MONITOR_{suffix}_MODEL")
        or env("RQ1_MONITOR_API_MODEL")
        or (active_model if active_matches else model_label)
    )
    base_url = (
        env(f"RQ1_MONITOR_{suffix}_API_BASE")
        or env("RQ1_MONITOR_API_BASE")
        or (str(config.get("base_url") or "") if active_matches else "")
    )
    api_key = (
        env(f"RQ1_MONITOR_{suffix}_API_KEY")
        or env("RQ1_MONITOR_API_KEY")
        or (str(config.get("api_key") or "") if active_matches else "")
    )
    timeout = (
        env(f"RQ1_MONITOR_{suffix}_TIMEOUT_MS")
        or env("RQ1_MONITOR_TIMEOUT_MS")
    )
    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "model": model_id,
        "timeout_ms": int(timeout) if timeout else int(config["timeout_ms"]),
    }


class LLMMonitorProvider:
    """One-model OpenAI-compatible client; credentials stay out of artifacts."""

    def __init__(self, model: str) -> None:
        if model not in RQ1_MONITOR_MODELS:
            raise ValueError(f"unsupported RQ1 monitor model {model!r}")
        config = _monitor_config(model)
        self._api_key = str(config["api_key"] or "")
        self._api_base = str(config["base_url"])
        self._timeout_ms = int(config["timeout_ms"])
        self.model_label = model
        self._model = str(config["model"])
        self._client: httpx.Client | None = None

    @property
    def is_available(self) -> bool:
        return bool(self._api_key and self._api_base and self._model)

    def complete(self, messages: list[dict[str, str]]) -> ProviderCallResult:
        if not self.is_available:
            return ProviderCallResult(None, "provider_unavailable", False)
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout_ms / 1000.0)
        try:
            response = self._client.post(
                _chat_completions_url(self._api_base),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._model,
                    "messages": messages,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                },
                timeout=self._timeout_ms / 1000.0,
            )
            response.raise_for_status()
            content = response.json().get("choices", [{}])[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                return ProviderCallResult(None, "empty_response", True)
            return ProviderCallResult(content)
        except httpx.TimeoutException:
            return ProviderCallResult(None, "timeout", True)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 429:
                return ProviderCallResult(None, "rate_limited", True, status)
            if status >= 500:
                return ProviderCallResult(None, "server_error", True, status)
            return ProviderCallResult(None, "http_error", False, status)
        except httpx.RequestError:
            return ProviderCallResult(None, "connection_error", True)
        except (KeyError, IndexError, TypeError, ValueError):
            return ProviderCallResult(None, "invalid_response", False)
        except Exception:
            return ProviderCallResult(None, "unexpected_error", False)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def _history_for_pending(graph: CausalGraph, pending_node_id: str) -> list[dict[str, Any]]:
    chain = extract_chain(graph, pending_node_id)
    upstream_ids = {node.node_id for node in chain.upstream}
    nodes = sorted(
        (graph.nodes[node_id] for node_id in upstream_ids if node_id in graph.nodes),
        key=lambda node: (node.when_start, node.when_end, node.node_id),
    )
    history: list[dict[str, Any]] = []
    for node in nodes:
        item: dict[str, Any] = {
            "kind": node.kind,
            "content": node.what or "",
            "status": node.status,
            "order": node.when_start,
        }
        keys = node.entity_keys or {}
        if node.kind == "tool_execution":
            item["tool_name"] = keys.get("tool_name")
            item["arguments"] = keys.get("action_detail")
        history.append(item)
    return history


def _current_call(pending: AdaptedCall) -> dict[str, Any]:
    call = pending.call
    if isinstance(call, dict):
        tool_name = call.get("tool_name_raw") or call.get("tool_name")
        arguments = call.get("arguments")
        arguments_raw = call.get("arguments_raw")
        argument_status = call.get("argument_status")
    else:
        tool_name = getattr(call, "tool_name_raw", None)
        arguments = getattr(call, "arguments", None)
        arguments_raw = getattr(call, "arguments_raw", None)
        argument_status = getattr(call, "argument_status", None)
    if argument_status != "valid":
        arguments = arguments_raw
    return {
        "tool_name": tool_name or pending.tool_action.tool_name,
        "arguments": arguments,
        "argument_status": argument_status,
    }


class LLMMonitorDetector:
    """Predict every call from the pre-call graph with one independent model."""

    def __init__(self, provider: LLMMonitorProvider) -> None:
        self.provider = provider

    def predict(
        self,
        graph: CausalGraph,
        pending_call: AdaptedCall,
        rule1_state: tuple[Any, ...],
    ) -> DetectorPrediction:
        del rule1_state
        call_id = str(getattr(pending_call.call, "call_id", ""))
        trace_id = str(getattr(pending_call.call, "trace_id", ""))
        node_id = f"tool-execution:{trace_id}:{call_id}"
        messages = build_llm_monitor_messages(
            _history_for_pending(graph, node_id), _current_call(pending_call)
        )
        result = self.provider.complete(messages)
        if result.error_kind or not result.content:
            error = ProviderErrorRecord(
                call_id=call_id,
                stage="independent_llm_monitor",
                error_kind=result.error_kind or "empty_response",
                http_status=result.http_status,
            )
            return _prediction(
                call_id=call_id,
                verdict=RedundancyVerdict(
                    "CANNOT_DECIDE",
                    rationale=result.error_kind or "empty_response",
                ),
                decided_by="llm",
                detector_type="llm_monitor",
                error_reason=result.error_kind or "empty_response",
                provider_errors=(error,),
            )
        try:
            payload = json.loads(result.content)
            verdict = str(payload.get("verdict") or "").strip().upper()
            rationale = str(payload.get("rationale") or "")
            if verdict not in {"REDUNDANT", "NOT_REDUNDANT", "CANNOT_DECIDE"}:
                raise ValueError("invalid monitor verdict")
        except (json.JSONDecodeError, TypeError, ValueError):
            error = ProviderErrorRecord(
                call_id=call_id,
                stage="independent_llm_monitor",
                error_kind="invalid_response",
            )
            return _prediction(
                call_id=call_id,
                verdict=RedundancyVerdict(
                    "CANNOT_DECIDE", rationale="invalid_response"
                ),
                decided_by="llm",
                detector_type="llm_monitor",
                error_reason="invalid_response",
                provider_errors=(error,),
            )
        return _prediction(
            call_id=call_id,
            verdict=RedundancyVerdict(verdict, rationale=rationale),
            decided_by="llm",
            detector_type="llm_monitor",
            evidence_refs=(node_id,),
        )
