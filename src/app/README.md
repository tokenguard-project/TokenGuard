# src/app/ — 前端 / 客户端展示

工具的**展示与交付层**:把 `src/engine/` 算出来的结果呈现给用户。**只放前端、客户端、服务层、部署相关内容,不放算法逻辑**(算法在 `src/engine/`)。

## 子目录

| 子目录 | 职责 |
|---|---|
| `backend/` | FastAPI 服务层 + SSE 推流;连接 `engine` 与前端。含 `run_backend.py`(入口)、`pyproject.toml`、`migrations/` |
| `frontend/` | 历史会话分析 Web（Next.js）；仅供开发者手动启动，浏览器访问 |
| `desktop/` | Windows/Electron 实时 v2 客户端；只有悬浮球 + 四页面板，不加载 Next.js |
| `docker/` | 部署编排(Dockerfile、docker-compose、entrypoint;含原 OTel Collector 配置) |
| `packaging/` | 安装包打包 |
| `scripts/` | 构建 / 本地起服务脚本(dev.sh、build-*) |

## 对应规格

客户端展示规格原位于 `docs/specs/presentation-tool/`（02-backend/06-api-and-sse → `backend/`；03-frontend → `frontend/`；04-desktop/05-floating-ball → `desktop/`），该谱系已于 2026-08-30 移出仓库，映射沿革见 git 历史。

## 运行边界

- 桌面启动链只管理 OTel Collector 和 FastAPI 后端；后端必须通过 `/health` 声明
  `desktop_live_v2` 能力后才会被复用和监督。
- Electron 不创建历史分析主窗口，不探测或占用 3000 端口，也不包含
  `frontend/` 资源。
- 历史分析 Web 需要时由开发者在 `frontend/` 下运行 `npm run dev`，并自行确保
  8000 端口上的后端可用。它没有 Electron preload/IPC 权限。

## 规矩

- backend 以 `from engine.main import create_app` 装配引擎;`engine` 包靠 `src/` 在 sys.path(入口已注入)。
- 跑测试:`cd src/app/backend && <Tools python> -m pytest -k "not stream"`(stream 测试会挂起,跳过)。
