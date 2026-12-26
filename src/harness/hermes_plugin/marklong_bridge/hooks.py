"""Hermes host hook registration for the Marklong bridge plugin.

This module owns everything the *host* sees: the seven hook names the plugin
declares, the narrow translation of host callback kwargs into runtime
operations, and the context/block response shapes the host understands.  It
never touches the event queue, the session state or the wire — every decision
below the translation belongs to ``runtime``.
"""

from __future__ import annotations

from typing import Any

from .runtime import BridgeCallContext, BridgeClient, ModelCallInputs

HOOK_NAMES = (
    "on_session_start",
    "on_session_end",
    "pre_llm_call",
    "pre_tool_call",
    "post_tool_call",
    "post_api_request",
    "post_llm_call",
)


class HermesHookAdapter:
    """Translate Hermes host callbacks into bridge runtime operations."""

    def __init__(self, client: BridgeClient | None = None) -> None:
        self._client = BridgeClient() if client is None else client

    @property
    def client(self) -> BridgeClient:
        return self._client

    @staticmethod
    def _context(kwargs: dict[str, Any]) -> BridgeCallContext:
        return BridgeCallContext(
            session_id=kwargs.get("session_id") or kwargs.get("task_id"),
            run_id=kwargs.get("run_id") or kwargs.get("task_id"),
            turn_id=kwargs.get("turn_id"),
            agent_id=kwargs.get("agent_id"),
        )

    @staticmethod
    def _tool_name(kwargs: dict[str, Any]) -> str:
        return str(kwargs.get("tool_name") or "unknown")

    @staticmethod
    def _tool_args(kwargs: dict[str, Any]) -> dict[str, Any]:
        args = kwargs.get("args")
        return args if isinstance(args, dict) else {}

    @staticmethod
    def _model_call_inputs(kwargs: dict[str, Any]) -> ModelCallInputs:
        assistant = kwargs.get("assistant_response")
        if assistant is None:
            assistant = kwargs.get("assistant_content")
        return ModelCallInputs(
            model=kwargs.get("model") or kwargs.get("response_model"),
            usage=kwargs.get("usage"),
            response=kwargs.get("response"),
            assistant=assistant,
            assistant_chars=kwargs.get("assistant_content_chars"),
            api_request_id=kwargs.get("api_request_id"),
            api_call_count=kwargs.get("api_call_count", 0),
        )

    def on_session_start(self, **kwargs: Any) -> None:
        self._client.probe()

    def on_session_end(self, **kwargs: Any) -> None:
        self._client.record_run_end(
            context=self._context(kwargs),
            completed=bool(kwargs.get("completed", True)),
            interrupted=bool(kwargs.get("interrupted", False)),
        )

    def pre_llm_call(self, **kwargs: Any) -> dict[str, str] | None:
        prompt_text = self._client.record_user_prompt(
            context=self._context(kwargs),
            user_message=str(kwargs.get("user_message") or ""),
        )
        if prompt_text:
            return {"context": prompt_text}
        return None

    def pre_tool_call(self, **kwargs: Any) -> dict[str, str] | None:
        message = self._client.record_tool_call(
            context=self._context(kwargs),
            tool_name=self._tool_name(kwargs),
            args=self._tool_args(kwargs),
            native_tool_call_id=str(kwargs.get("tool_call_id") or ""),
        )
        if message is None:
            return None
        return {"action": "block", "message": message}

    def post_tool_call(self, **kwargs: Any) -> None:
        self._client.record_tool_result(
            context=self._context(kwargs),
            tool_name=self._tool_name(kwargs),
            args=self._tool_args(kwargs),
            native_tool_call_id=str(kwargs.get("tool_call_id") or ""),
            result=kwargs.get("result"),
            status=kwargs.get("status"),
            success=kwargs.get("success"),
        )

    def post_api_request(self, **kwargs: Any) -> None:
        self._client.record_model_call(
            context=self._context(kwargs),
            inputs=self._model_call_inputs(kwargs),
        )

    def post_llm_call(self, **kwargs: Any) -> None:
        self._client.record_turn_end(
            context=self._context(kwargs),
            inputs=self._model_call_inputs(kwargs),
            finish_reason=kwargs.get("finish_reason"),
        )

    def close(self) -> None:
        self._client.close()

    def register(self, ctx: Any) -> None:
        for name in HOOK_NAMES:
            ctx.register_hook(name, getattr(self, name))


# 宿主只持有回调本身，没有这个引用回调会被 GC；这也是本包唯一的模块级可变状态。
_ACTIVE_HOOK_ADAPTER: HermesHookAdapter | None = None


def register(ctx: Any) -> None:
    """Register the plugin's seven bridge hooks with the Hermes host."""
    global _ACTIVE_HOOK_ADAPTER
    _ACTIVE_HOOK_ADAPTER = HermesHookAdapter()
    _ACTIVE_HOOK_ADAPTER.register(ctx)


__all__ = ["HermesHookAdapter", "register"]
