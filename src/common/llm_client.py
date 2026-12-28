"""llm_client.py — 统一 LLM 客户端（全局供应商切换）

设计说明
--------
通过仓库根 ``config.py`` 的 ``ACTIVE_LLM`` 常量（或同名环境变量）选择激活的
LLM 供应商，从 ``LLM_PROVIDERS`` 注册表读取 API key / base_url / model。
单字段环境变量（``ANALYSIS_API_KEY`` / ``ANALYSIS_API_BASE`` / ``ANALYSIS_MODEL`` /
``ANALYSIS_TIMEOUT_MS``）仍可覆盖对应字段，实现细粒度运行时调整。

分层规则
--------
``src/engine/`` 的运行时代码不能静态 import 仓库根 ``config.py``（见 config.py
的分工说明）。本模块与 analysis_provider.py 一样，通过 importlib 按绝对路径动态
加载 config.py，并在 ``PYTEST_CURRENT_TEST`` 环境变量存在时跳过，以保持测试离线。

公开 API
--------
- ``get_active_llm() -> dict`` — 返回激活供应商的完整配置字典。
- ``chat_completion(messages, *, model, temperature, timeout_ms, response_format) -> str``
  — 执行 OpenAI 兼容 /v1/chat/completions POST，失败时返回 ``""`` 而不是抛出。

可导入路径
----------
``src`` 在 pytest 的 pythonpath 中，因此 ``from common import llm_client`` 或
``from common.llm_client import chat_completion`` 均可用于 engine/agents 两侧。
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 内部: 动态加载仓库根 config.py
# ---------------------------------------------------------------------------

_REPO_CONFIG_CACHE: Any = None  # None = not yet loaded; False = not available
_REPO_CONFIG_LOADED = False


def _load_repo_config() -> Any:
    """Load repo-root ``config.py`` by absolute path, or return None.

    Skipped under pytest so the test suite never picks up a live API key.
    Cached after the first successful load.
    """
    global _REPO_CONFIG_CACHE, _REPO_CONFIG_LOADED  # noqa: PLW0603
    if _REPO_CONFIG_LOADED:
        return _REPO_CONFIG_CACHE

    _REPO_CONFIG_LOADED = True

    if os.environ.get("PYTEST_CURRENT_TEST"):
        _REPO_CONFIG_CACHE = None
        return None

    try:
        # This file lives at src/common/llm_client.py → parents[2] = repo root.
        resolved_parents = Path(__file__).resolve().parents
        if len(resolved_parents) > 2:
            cfg_path = resolved_parents[2] / "config.py"
            if cfg_path.is_file():
                spec = importlib.util.spec_from_file_location(
                    "_repo_config_llm_client", cfg_path
                )
                if spec is not None and spec.loader is not None:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)  # type: ignore[union-attr]
                    _REPO_CONFIG_CACHE = module
                    return module
        if getattr(sys, "frozen", False):
            module = importlib.import_module("config")
            _REPO_CONFIG_CACHE = module
            return module
        _REPO_CONFIG_CACHE = None
        return None
    except Exception:  # noqa: BLE001 — config optional; env-only is valid
        _REPO_CONFIG_CACHE = None
        return None


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

_DEFAULT_TIMEOUT_MS = 30_000


def _chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized

    last_segment = normalized.rsplit("/", 1)[-1].lower()
    if (
        len(last_segment) > 1
        and last_segment[0] == "v"
        and last_segment[1:].isdigit()
    ):
        return f"{normalized}/chat/completions"

    return f"{normalized}/v1/chat/completions"


def get_active_llm() -> dict[str, Any]:
    """Return config dict for the currently active LLM provider.

    Resolution order (highest → lowest priority):
    1. Per-field env overrides: ``ANALYSIS_API_KEY``, ``ANALYSIS_API_BASE``,
       ``ANALYSIS_MODEL``, ``ANALYSIS_TIMEOUT_MS``.
    2. ``ACTIVE_LLM`` env / ``config.py`` ``ACTIVE_LLM`` → selects provider
       from ``LLM_PROVIDERS`` registry in ``config.py``.
    3. Hard-coded fallback (deepseek defaults) if config.py unavailable.

    Returns a dict with keys: ``api_key``, ``base_url``, ``model``,
    ``timeout_ms``.  ``api_key`` may be empty — callers should degrade
    gracefully.
    """
    repo_cfg = _load_repo_config()

    # Determine active provider name
    active_name: str = os.environ.get("ACTIVE_LLM", "")
    if not active_name and repo_cfg is not None:
        active_name = getattr(repo_cfg, "ACTIVE_LLM", "") or "deepseek"
    if not active_name:
        active_name = "deepseek"

    # Pull provider entry from registry
    provider: dict[str, Any] = {}
    if repo_cfg is not None:
        providers: dict[str, dict] = getattr(repo_cfg, "LLM_PROVIDERS", {})
        provider = providers.get(active_name, {})

    # Build config — env vars override per-field.
    # Explicit ANALYSIS_API_KEY (including empty "") in os.environ is authoritative
    # and MUST NOT fall back to config.py / provider defaults.
    if "ANALYSIS_API_KEY" in os.environ:
        api_key = os.environ["ANALYSIS_API_KEY"].strip()
    else:
        api_key = str(provider.get("api_key", "") or "").strip()
        # Also accept a repo-level ANALYSIS_API_KEY (backward-compat for callers
        # that only set the key without selecting a provider).
        if not api_key and repo_cfg is not None:
            api_key = str(getattr(repo_cfg, "ANALYSIS_API_KEY", "") or "").strip()

    base_url = (
        os.environ.get("ANALYSIS_API_BASE", "")
        or provider.get("base_url", "https://api.deepseek.com")
    )
    model = (
        os.environ.get("ANALYSIS_MODEL", "")
        or provider.get("model", "deepseek-chat")
    )
    timeout_ms_raw = os.environ.get("ANALYSIS_TIMEOUT_MS", "")
    timeout_ms = int(timeout_ms_raw) if timeout_ms_raw else _DEFAULT_TIMEOUT_MS

    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "timeout_ms": timeout_ms,
    }


def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    timeout_ms: int | None = None,
    response_format: dict[str, Any] | None = None,
    max_tokens: int | None = None,
) -> str:
    """Call ``{base_url}/chat/completions`` and return the assistant content.

    On ANY error (missing key, network failure, non-200, bad JSON) logs a
    warning and returns ``""`` — never raises.

    Parameters
    ----------
    messages:
        OpenAI-style message list.
    model:
        Override model; falls back to active provider's model.
    temperature:
        Sampling temperature (default 0.0).
    timeout_ms:
        Request timeout in milliseconds; falls back to provider default.
    response_format:
        Optional ``{"type": "json_object"}`` or similar dict.
    max_tokens:
        Optional max token cap for the response.
    """
    cfg = get_active_llm()
    api_key = cfg["api_key"]
    base_url = cfg["base_url"]
    effective_model = model or cfg["model"]
    effective_timeout = (timeout_ms if timeout_ms is not None else cfg["timeout_ms"]) / 1000.0

    if not api_key:
        logger.warning("llm_client: no API key configured; skipping request")
        return ""

    payload: dict[str, Any] = {
        "model": effective_model,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    try:
        import httpx

        with httpx.Client(timeout=effective_timeout) as client:
            response = client.post(
                _chat_completions_url(base_url),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content: str = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            return content
    except Exception as exc:  # noqa: BLE001
        logger.warning("llm_client.chat_completion failed: %s", exc)
        return ""
