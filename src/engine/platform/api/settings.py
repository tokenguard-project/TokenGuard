from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from src.engine.platform.api.deps import DbSession
from src.engine.platform.foundation.runtime_settings import write_hermes_context_mode
from src.engine.platform.schemas.settings import (
    EvidenceLevelInfo,
    EvidenceLevelsResponse,
    MonitoringSettingsResponse,
    MonitoringSettingsUpdate,
    OtelEvidenceLevel,
)

router = APIRouter()


class RuntimeSettingsResponse(BaseModel):
    hermes_context_mode: str


class RuntimeSettingsUpdate(BaseModel):
    # 面板上那个开关只有开/关两态；override 是运维用环境变量设的，接口不接受。
    hermes_context_mode: Literal["normal", "off"]


_DEFAULT_OTLP_ENDPOINT = "http://localhost:4318"
_CLAUDE_CODE_OTEL_BASE_ENV = {
    "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
    "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
    "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_LOGS_EXPORTER": "otlp",
    "OTEL_METRICS_EXPORTER": "otlp",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
    "OTEL_EXPORTER_OTLP_ENDPOINT": _DEFAULT_OTLP_ENDPOINT,
    "OTEL_METRIC_EXPORT_INTERVAL": "5000",
    "OTEL_LOGS_EXPORT_INTERVAL": "1000",
    "OTEL_TRACES_EXPORT_INTERVAL": "1000",
}

# ── Evidence level presets for Claude Code / OpenClaw ──

_EVIDENCE_LEVELS: list[EvidenceLevelInfo] = [
    EvidenceLevelInfo(
        level="basic",
        label="基础",
        description="采集用户提示词 + 工具调用参数（命令、文件路径、工具名）",
        claude_code_env={
            **_CLAUDE_CODE_OTEL_BASE_ENV,
            "OTEL_LOG_USER_PROMPTS": "1",
            "OTEL_LOG_TOOL_DETAILS": "1",
        },
        openclaw_config={
            "prompt": True,
            "toolInput": True,
            "response": False,
            "toolOutput": False,
            "systemPrompt": False,
        },
    ),
    EvidenceLevelInfo(
        level="higher",
        label="更高",
        description="基础 + 工具输入输出内容（各 60KB 截断）。可看到文件内容、命令输出等",
        claude_code_env={
            **_CLAUDE_CODE_OTEL_BASE_ENV,
            "OTEL_LOG_USER_PROMPTS": "1",
            "OTEL_LOG_TOOL_DETAILS": "1",
            "OTEL_LOG_TOOL_CONTENT": "1",
        },
        openclaw_config={
            "prompt": True,
            "toolInput": True,
            "response": True,
            "toolOutput": True,
            "systemPrompt": False,
        },
    ),
    EvidenceLevelInfo(
        level="highest",
        label="最高",
        description="更高 + 原始 LLM 请求/响应体。可分析完整 prompt 结构和模型原始输出",
        claude_code_env={
            **_CLAUDE_CODE_OTEL_BASE_ENV,
            "OTEL_LOG_USER_PROMPTS": "1",
            "OTEL_LOG_TOOL_DETAILS": "1",
            "OTEL_LOG_TOOL_CONTENT": "1",
            "OTEL_LOG_RAW_API_BODIES": "1",
        },
        openclaw_config={
            "prompt": True,
            "toolInput": True,
            "response": True,
            "toolOutput": True,
            "systemPrompt": True,
        },
    ),
]


@router.get("", response_model=MonitoringSettingsResponse)
async def get_settings(request: Request, db: DbSession):
    return request.app.state.monitoring_service.get_settings(db)


@router.put("", response_model=MonitoringSettingsResponse)
async def put_settings(
    payload: MonitoringSettingsUpdate,
    request: Request,
    db: DbSession,
):
    # Only apply fields the client explicitly sent (partial update)
    result = request.app.state.monitoring_service.update_settings(
        db, payload.model_dump(exclude_unset=True),
    )
    db.commit()
    request.app.state.monitoring_service.notify_settings_updated()
    return result


@router.get("/evidence-levels", response_model=EvidenceLevelsResponse)
async def get_evidence_levels(request: Request, db: DbSession):
    current: OtelEvidenceLevel = "higher"
    try:
        settings = request.app.state.monitoring_service.get_settings(db)
        current = settings.otel_evidence_level
    except Exception:
        pass
    return EvidenceLevelsResponse(current=current, levels=_EVIDENCE_LEVELS)


@router.get("/runtime", response_model=RuntimeSettingsResponse)
async def get_runtime_settings(request: Request) -> RuntimeSettingsResponse:
    configured = getattr(request.app.state, "settings", None)
    mode = getattr(configured, "hermes_context_mode", "normal")
    return RuntimeSettingsResponse(hermes_context_mode=mode)


@router.put("/runtime", response_model=RuntimeSettingsResponse)
async def put_runtime_settings(
    payload: RuntimeSettingsUpdate,
    request: Request,
) -> RuntimeSettingsResponse:
    # 先落盘再改内存：盘写不进去就不该让内存与磁盘分叉。
    write_hermes_context_mode(payload.hermes_context_mode)
    configured = getattr(request.app.state, "settings", None)
    if configured is not None:
        configured.hermes_context_mode = payload.hermes_context_mode
    return RuntimeSettingsResponse(hermes_context_mode=payload.hermes_context_mode)
