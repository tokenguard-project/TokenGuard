"""Fail-open Hermes plugin for the Marklong lab bridge.

The host loads this package and calls :func:`register`; ``hooks`` owns the
host ABI and ``runtime`` owns the state and the wire.
"""

from .hooks import register
from .runtime import BridgeClient

__all__ = ["BridgeClient", "register"]
