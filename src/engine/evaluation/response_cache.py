"""Cache provider answers by request content and successful occurrence.

The two consistency-check passes must use separate cache directories: they
measure agreement between two independent requests.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path

from src.engine import settings
from src.engine.mining.causal.analysis_provider import ProviderCallResult, reasoning_effort


class ResponseCache:
    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = threading.Lock()
        self._occurrences: dict[str, int] = {}
        self._hits = 0
        self._writes = 0
        self._misses = 0

    @staticmethod
    def _only_cached() -> bool:
        """RQ1_RESPONSE_CACHE_ONLY=1 (10-28): never send an uncached request."""
        return settings.enabled("RQ1_RESPONSE_CACHE_ONLY")

    def install(self, provider) -> None:
        original = getattr(provider, "_post_once", None)
        if not callable(original):
            raise ValueError("response cache requires provider._post_once")

        def cached(messages, *, max_tokens=500, response_format=None, timeout_seconds=None, thinking=None):
            payload = {
                "base_url": provider._api_base, "model": provider._model,
                "thinking": thinking or getattr(provider, "_thinking", None), "temperature": 0.0,
                "messages": messages, "max_tokens": max_tokens, "response_format": response_format,
            }
            # Unset keeps the earlier keys, so runs without it reuse old answers.
            effort = reasoning_effort(payload["thinking"])
            if effort:
                payload["reasoning_effort"] = effort
            key = hashlib.sha256(json.dumps(
                payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            with self._lock:
                n = self._occurrences.get(key, 0)
                path = self.directory / key[:2] / f"{key}-{n}.json"
                if path.exists():
                    content = json.loads(path.read_text(encoding="utf-8"))["content"]
                    self._hits += 1
                    self._occurrences[key] = n + 1
                    return ProviderCallResult(content)
                if self._only_cached():
                    self._misses += 1
                    return ProviderCallResult(None, "cache_miss", False)
                result = original(messages, max_tokens=max_tokens, response_format=response_format,
                                  timeout_seconds=timeout_seconds,
                                  **({"thinking": thinking} if thinking is not None else {}))
                if isinstance(result.content, str) and result.content and not result.error_kind:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                                         suffix=".tmp", delete=False) as stream:
                            temporary = stream.name
                            json.dump({"key": key, "occurrence": n, "model": provider._model,
                                       "content": result.content}, stream, ensure_ascii=False)
                        os.replace(temporary, path)
                    finally:
                        if temporary is not None and os.path.exists(temporary):
                            os.unlink(temporary)
                    self._writes += 1
                    self._occurrences[key] = n + 1
                return result

        provider._post_once = cached

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self._hits, self._writes

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses
