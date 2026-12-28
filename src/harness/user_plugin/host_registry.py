"""Resolve product host names to lazily created adapters."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import RLock

from src.engine.agent_adapters.harness_identity import canonical_user_plugin_host
from src.harness.user_plugin.host_contracts import HostAdapter
from src.harness.user_plugin.host_metadata import PRODUCT_HOSTS, HostCapabilities, HostMetadata

__all__ = ["DEFAULT_HOST_REGISTRY", "HostRegistry", "get_host_adapter", "get_host_registry"]


def _create_claude() -> HostAdapter:
    from .hosts.claude import ClaudeHostAdapter

    return ClaudeHostAdapter()


def _create_codex() -> HostAdapter:
    from .hosts.codex import CodexHostAdapter

    return CodexHostAdapter()


def _create_dsh() -> HostAdapter:
    from .hosts.dsh import DshHostAdapter

    return DshHostAdapter()


def _create_antigravity() -> HostAdapter:
    from .hosts.antigravity import AntigravityHostAdapter

    return AntigravityHostAdapter()


def _create_cursor() -> HostAdapter:
    from .hosts.cursor import CursorHostAdapter

    return CursorHostAdapter()


class HostRegistry:
    """Cache one adapter per canonical product host within a registry."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], HostAdapter]] = {
            "claude": _create_claude,
            "codex": _create_codex,
            "dsh": _create_dsh,
            "antigravity": _create_antigravity,
            "cursor": _create_cursor,
        }
        self._adapters: dict[str, HostAdapter] = {}
        self._lock = RLock()

    def get(self, host: str) -> HostAdapter:
        adapter = self.try_get(host)
        if adapter is None:
            raise KeyError(host)
        return adapter

    def try_get(self, host: str) -> HostAdapter | None:
        canonical = canonical_user_plugin_host(host)
        if canonical is None:
            return None
        with self._lock:
            factory = self._factories.get(canonical)
            if factory is None:
                return None
            if canonical not in self._adapters:
                self._adapters[canonical] = factory()
            return self._adapters[canonical]

    def supported(self) -> tuple[str, ...]:
        return PRODUCT_HOSTS

    def detected(self, home: Path | None = None) -> tuple[str, ...]:
        return tuple(
            host for host in self.supported() if self.get(host).installation().detect(home=home)
        )

    def capabilities(self, host: str) -> HostCapabilities:
        return self.get(host).capabilities

    def metadata(self, host: str) -> HostMetadata:
        return self.get(host).metadata

    def register(self, host_id: str, factory: Callable[[], HostAdapter]) -> None:
        """Replace a product host's factory and invalidate its cached adapter."""
        canonical = canonical_user_plugin_host(host_id)
        if canonical is None or canonical not in PRODUCT_HOSTS:
            raise KeyError(host_id)
        with self._lock:
            self._factories[canonical] = factory
            self._adapters.pop(canonical, None)


DEFAULT_HOST_REGISTRY = HostRegistry()


def get_host_registry() -> HostRegistry:
    return DEFAULT_HOST_REGISTRY


def get_host_adapter(host: str) -> HostAdapter:
    return get_host_registry().get(host)
