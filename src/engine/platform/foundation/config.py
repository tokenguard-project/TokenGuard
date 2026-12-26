import os
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


def _default_db_url() -> str:
    """Use a fixed path outside the repo so data survives branch switches and worktrees."""
    data_dir = os.getenv("TOKEN_TOOL_DATA_DIR") or str(Path.home() / ".tokreduce")
    db_path = os.path.join(data_dir, "token_tool.db").replace("\\", "/")
    return f"sqlite:///{db_path}"


def _default_enterprise_trace_outbox_dir() -> str:
    data_dir = os.getenv("TOKEN_TOOL_DATA_DIR") or str(Path.home() / ".tokreduce")
    return str(Path(data_dir) / "enterprise-trace-outbox")


class Settings(BaseSettings):
    model_config = {"env_prefix": "TOKEN_TOOL_", "env_file": ".env", "extra": "ignore"}

    flavor: Literal["full", "marklong"] = "full"
    database_url: str = _default_db_url()
    log_level: str = "INFO"
    refresh_interval_seconds: int = 300
    sessions_dir: str = ""
    redact_sensitive: bool = True
    hermes_bridge_token: str = Field(default="", repr=False)
    openclaw_bridge_token: str = Field(default="", repr=False)
    hermes_context_mode: Literal["normal", "off", "override"] = "normal"
    hermes_context_override_text: str = Field(default="", repr=False)
    enterprise_trace_enabled: bool = False
    enterprise_trace_endpoint: str = ""
    enterprise_trace_tenant_id: str = ""
    enterprise_trace_device_id: str = ""
    enterprise_trace_device_credential: str = Field(default="", repr=False)
    enterprise_trace_full_next_session: bool = False
    enterprise_trace_full_until_utc: datetime | None = None
    enterprise_trace_outbox_dir: str = Field(
        default_factory=_default_enterprise_trace_outbox_dir
    )
    enterprise_trace_max_pending_bytes: int = 32 * 1024 * 1024
    enterprise_trace_max_pending_batches: int = 256

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


settings = Settings()
