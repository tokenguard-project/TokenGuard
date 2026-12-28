"""
config.py — 项目级共享路径常量（仓库根）

定位与分工
----------
本文件提供**跨组件共享的目录路径常量**与少量通用默认值，供仓库内各类脚本
（`utils/`、`src/agents/pipeline-agents/`、临时分析脚本等）按需引用，避免各处硬编码
`Path(__file__).parents[N]` 之类的脆弱相对路径。

> ⚠️ 这**不是**后端运行时配置。FastAPI 后端的真实配置（数据库 URL、端口、环境变量
> 等）位于 `src/engine/platform/foundation/config.py`（`Settings`，基于 pydantic-settings）。
> 两者职责互不重叠：
>   - `src/engine/platform/foundation/config.py` → 后端**运行时**设置（被 `engine` 包 import）。
>   - 本文件（仓库根 `config.py`）→ 仓库**布局**路径常量（被脚本/工具 import）。
> 请勿在 `src/engine/` 运行时代码中 import 本文件，以免核心引擎反向依赖仓库布局。
"""
from __future__ import annotations

import os
from pathlib import Path

# ── 仓库布局 ────────────────────────────────────────────────────────────────
REPO_ROOT: Path = Path(__file__).resolve().parent
SRC_DIR: Path = REPO_ROOT / "src"                         # ★ 代码实现根

ENGINE_DIR: Path = SRC_DIR / "engine"                     # ★ 算法引擎（采集→建模→挖掘→诊断 + platform）
APP_DIR: Path = SRC_DIR / "app"                           # 前端/客户端展示产品
BACKEND_DIR: Path = APP_DIR / "backend"                   # 服务/部署层
FRONTEND_DIR: Path = APP_DIR / "frontend"
DESKTOP_DIR: Path = APP_DIR / "desktop"
DOCKER_DIR: Path = APP_DIR / "docker"                     # 部署编排（含 OTel Collector 配置）

SPECS_DIR: Path = REPO_ROOT / "specs"                     # 规格文档（spec-driven 唯一事实源）
DOCS_DIR: Path = REPO_ROOT / "docs"                       # 实现文档与设计参考
COMMON_DIR: Path = SRC_DIR / "common"                     # 代码内跨模块通用工具

AGENTS_DIR: Path = SRC_DIR / "agents"                     # 智能体编程
DEV_AGENTS_DIR: Path = AGENTS_DIR / "dev-agents"          #   开发态智能体
PIPELINE_AGENTS_DIR: Path = AGENTS_DIR / "pipeline-agents"  # 运行态智能体
AUTO_OPT_DIR: Path = PIPELINE_AGENTS_DIR / "auto_opt"     #   自动优化引擎

UTILS_DIR: Path = REPO_ROOT / "utils"                     # 仓库级脚本（分析/同步，非运行时依赖）

# 测试 fixture（被 engine.collection.ingestion.fixtures 与测试共用）
TEST_FIXTURES_DIR: Path = BACKEND_DIR / "tests" / "fixtures"

# ── 通用默认值（可被环境变量覆盖） ──────────────────────────────────────────
# 数据/工作目录默认 ~/.tokreduce，与 engine.platform.foundation.config 的数据库默认位置一致。
DATA_DIR: Path = Path(os.getenv("TOKEN_TOOL_DATA_DIR") or (Path.home() / ".tokreduce"))


# ── LLM Provider 注册表 ───────────────────────────────────────────────────────
# 全局 LLM 供应商注册表。每个条目是 OpenAI 兼容 /v1/chat/completions 的完整配置。
# 所有供应商 API Key 均仅从环境变量读取，不内置硬编码默认密钥。
# 通过环境变量 ACTIVE_LLM 或本文件 ACTIVE_LLM 常量选择激活的供应商。
LLM_PROVIDERS: dict[str, dict] = {
    "deepseek": {
        "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
    "openai_compat": {
        "api_key": os.getenv("OPENAI_COMPAT_API_KEY", ""),
        "base_url": "https://api.chatanywhere.tech/v1",
        "model": "gpt-4o-mini",
    },
    "qwen_turbo": {
        "api_key": os.getenv("QWEN_API_KEY", ""),
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-turbo",
    },
    "glm": {
        "api_key": os.getenv("GLM_API_KEY", ""),
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
    },
    "llama_scout": {
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "base_url": "https://api.groq.com/openai/v1",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
    },
}

# 激活的 LLM 供应商名称（对应 LLM_PROVIDERS 的键）。可被 ACTIVE_LLM 环境变量覆盖。
ACTIVE_LLM: str = os.getenv("ACTIVE_LLM") or "deepseek"

# ── LLM 分析配置（因果链冗余裁决，向后兼容） ─────────────────────────────────
# 这些常量从激活的 provider 派生默认值，环境变量仍可单独覆盖。
# 显式设置 ANALYSIS_API_KEY="" 时视为主动禁用，不回退到 provider 默认 key。
# engine.mining.causal.analysis_provider.DeepSeekProvider 使用这些常量。
_active_provider: dict = LLM_PROVIDERS.get(ACTIVE_LLM, LLM_PROVIDERS["deepseek"])

ANALYSIS_API_KEY: str = (
    os.environ["ANALYSIS_API_KEY"]
    if "ANALYSIS_API_KEY" in os.environ
    else _active_provider["api_key"]
)
ANALYSIS_API_BASE: str = os.getenv("ANALYSIS_API_BASE", "") or _active_provider["base_url"]
ANALYSIS_MODEL: str = os.getenv("ANALYSIS_MODEL", "") or _active_provider["model"]
ANALYSIS_TIMEOUT_MS: int = int(os.getenv("ANALYSIS_TIMEOUT_MS", "0") or 0) or 30000


__all__ = [
    "REPO_ROOT", "SRC_DIR", "ENGINE_DIR", "APP_DIR", "BACKEND_DIR", "FRONTEND_DIR",
    "DESKTOP_DIR", "DOCKER_DIR", "SPECS_DIR", "DOCS_DIR", "COMMON_DIR",
    "AGENTS_DIR", "DEV_AGENTS_DIR", "PIPELINE_AGENTS_DIR", "AUTO_OPT_DIR",
    "UTILS_DIR", "TEST_FIXTURES_DIR", "DATA_DIR",
    "LLM_PROVIDERS", "ACTIVE_LLM",
    "ANALYSIS_API_KEY", "ANALYSIS_API_BASE", "ANALYSIS_MODEL", "ANALYSIS_TIMEOUT_MS",
]
