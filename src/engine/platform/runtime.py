"""Runtime compatibility configuration for the desktop backend."""

import asyncio
import os
from typing import Any


def configure_windows_event_loop_policy(
    *, system_name: str | None = None, asyncio_module: Any = asyncio
) -> bool:
    """Use the Windows selector loop for stable HTTP accept handling.

    The Windows proactor loop can tear down Uvicorn's listening socket after
    a client disconnects during concurrent OTLP/hook traffic (WinError 64).
    The selector loop is slower for exotic overlapped I/O but is stable for
    this local HTTP workload and keeps the backend listener alive.
    """
    platform_name = os.name if system_name is None else system_name
    policy_type = getattr(asyncio_module, "WindowsSelectorEventLoopPolicy", None)
    if platform_name != "nt" or policy_type is None:
        return False
    asyncio_module.set_event_loop_policy(policy_type())
    return True
