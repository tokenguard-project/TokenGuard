from typing import Literal

from pydantic import BaseModel, Field

from src.engine.diagnosis.policies import LevelStr

OtelEvidenceLevel = Literal["basic", "higher", "highest"]


class MonitoringSettingsUpdate(BaseModel):
    sessions_dir: str | None = None
    auto_import_on_startup: bool = True
    redact_sensitive: bool = True
    refresh_interval_seconds: int = Field(default=300, ge=1)
    enable_background_monitoring: bool = True
    enable_file_watcher: bool = True
    otel_evidence_level: OtelEvidenceLevel = "higher"
    intervention_level: LevelStr | None = None


class MonitoringSettingsResponse(BaseModel):
    sessions_dir: str | None = None
    resolved_sessions_dir: str | None = None
    uses_default_sessions_dir: bool = True
    auto_import_on_startup: bool = True
    redact_sensitive: bool = True
    refresh_interval_seconds: int = 300
    enable_background_monitoring: bool = True
    enable_file_watcher: bool = True
    otel_evidence_level: OtelEvidenceLevel = "higher"
    intervention_level: LevelStr = "L1"


class EvidenceLevelInfo(BaseModel):
    """Single evidence level description for UI rendering."""
    level: OtelEvidenceLevel
    label: str
    description: str
    claude_code_env: dict[str, str]
    openclaw_config: dict[str, bool]


class EvidenceLevelsResponse(BaseModel):
    """All available evidence levels with Claude Code / OpenClaw configs."""
    current: OtelEvidenceLevel
    levels: list[EvidenceLevelInfo]
