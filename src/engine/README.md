# src/engine/ — 算法引擎

检测引擎的全部算法逻辑。**只放算法 / 检测 / 建模代码,不放任何前端、客户端、部署相关内容**(那些在 `src/app/`)。

## 是什么

输入 = 用户某个 agentic 项目运行时产生的 OTel 数据;输出 = 哪些行为是冗余(无用功)+ 根因定位。引擎按**数据流向**分四个阶段 + 一个横切平台层:

```
  collection ──▶ modeling ──▶ mining ──▶ diagnosis
  (采集监控)     (建模规范)    (挖掘分析)   (根因诊断)
        └──────────── platform(横切:存储/schema/配置/api)────────────┘
```

| 阶段目录 | 职责 | 原子模块 |
|---|---|---|
| `collection/` | ① 实时监控数据采集 | `ingestion`(摄取/持久化)、`monitoring`(实时监控扫描)、`telemetry`(事件总线) |
| `modeling/` | ② 建模 / 规范化 | `normalizer`(span 归一化、解码、分类)、`metrics`(指标聚合、成本、taskflow) |
| `mining/` | ③ 挖掘 / 分析 | `analyzer`(冗余检测、序列模式、候选窗口、findings) |
| `diagnosis/` | ④ 根因 / 诊断 / 干预 | `interventions`、`policies`、`suggestions` |
| `platform/` | 横切基础设施 | `storage`(DB/仓储)、`schemas`(数据模型)、`foundation`(运行时配置/错误处理)、`api`(FastAPI 路由) |
| `main.py` | 引擎装配入口 | `create_app()` 组装 FastAPI 应用 |

## 对应规格

- `docs/specs/` → 整个 `engine/`
- `docs/specs/08-redundancy-locator-architecture.md` → `mining/analyzer/`（定位与分析）
- `docs/specs/02-data-model.md` → `platform/schemas/`

## 规矩

- 运行时配置在 `platform/foundation/config.py`(pydantic Settings),**不要** import 仓库根 `config.py`。
- 通用工具优先放 `src/common/`,别在阶段目录里重复实现。
- 新增算法先选阶段(见上表),拿不准看 [docs/README.md](../../docs/README.md)。
