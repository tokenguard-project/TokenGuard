"""Session-wide test isolation (lesson #36: pytest must never touch the dev DB).

If TOKEN_TOOL_DATA_DIR / TOKEN_TOOL_DATABASE_URL are not set, point them at a
throwaway per-session directory so a stray ``SessionLocal()`` in any test can
neither read nor create the development database.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_token_tool_data(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("token-tool-data")
    os.environ.setdefault("TOKEN_TOOL_DATA_DIR", str(data_dir))
    os.environ.setdefault(
        "TOKEN_TOOL_DATABASE_URL",
        f"sqlite:///{(data_dir / 't.db').as_posix()}",
    )
    yield
