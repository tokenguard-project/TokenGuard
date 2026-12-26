# SWE-chat 冗余判定管线

把 `../../mining/swe-chat/` 召回出的窗口交给大模型逐窗判定，产出冗余段清单与聚合统计。判定口径的权威文本是 `docs/research/empirical-study/method/冗余定义与判定协议.md`（分类体系见 `docs/research/empirical-study/taxonomy/冗余行为分类.md`）。

**只做判定，不做召回。** 不 import 任何产品代码（`src/`），不复用产品侧的图建模、Intent 检测、循环检测或冗余检测——否则构成用算法证明算法。

**语料库全程只读。** `candidates.sqlite` 以 `mode=ro` 打开、不加判定字段；判定结果落在另一个库 `judgments.sqlite`。API key 只从环境变量读，不入库、不入日志、不进异常信息。

## 文件

| 文件 | |
|---|---|
| `cohort.py` | 物化判定域：候选库里含 ≥1 个 agent 动作（`tool_use ≥ 1`）的窗口。零动作窗（占候选库 23.7%）以 `in_domain=0` 留库、不判 |
| `bundle.py` | 只读读取层：窗口/事件取数与渲染。渲染截断参数在此（`MAX_RENDERED_EVENTS = 34`、`HEAD_KEEP, TAIL_KEEP = 14, 18`） |
| `evidence.py` | 七块证据包构造（含上下文重置标记注入）；第二遍判定打乱块的呈现顺序，块内事件时序不动 |
| `judge_api.py` | 网络边界：key 解析、prompt 常量、单次 HTTP 调用、余额查询。`prompt_hash` 只由 prompt 模板算出 |
| `judge_llm.py` | 花钱的主循环：一窗一调用、每窗两遍（第一遍温度 0.0、第二遍 0.3）。主键 `(window_id, pass_no, prompt_hash)` + `INSERT OR REPLACE`，断点续跑不重复计费 |
| `judge_store.py` | `judgments.sqlite` 落库层 |
| `check.py` | 前六道机检：引文必须能在**判官实际看到的渲染文本**里逐字回溯（对不上原始 trace 只记为截断损失指标，不是闸门）；字段非法（如 `B != "B0"`）拒收；引文不匹配降为 R0/undecidable |
| `contradiction_gate.py` | 第七道机检：判官自述与其 R 值自相矛盾的段整条移除，原 R 值留在 `segment.R_before_gate` |
| `kappa.py` | 成本计量：`κ_emit`（段内成员事件按 `DIVISOR = 2.35` 由字符数折算，因为只有 `assistant_response` 带真实 token 字段）与 `κ_carry = κ_emit × 段后调用数`；`κ < KAPPA_MIN_DEFAULT`（200）记 `trivial`、不进主集 |
| `export_deliverables.py` | 导出交付包五个文件；主交付集 = 两遍都 confirmed ∧ C1 ∧ 非 trivial |
| `report_stats.py` | 冗余率与 Wilson 区间、Fisher 检验、逐条召回规则的实测精度（含分母 `windows_recalled`） |
| `strata_stats.py` | 按月份/模型/模型家族/执行框架分层的冗余率 |
| `morphology.py` | 主交付集 `mechanism` 自由文本的机械分桶与形态命名（位置封闭、形态开放） |
| `preflight_report.py` | 放量前的诊断报告：决定「改 prompt 还是继续跑」的那些数 |
| `calibration_pack.py` | 校准包：把二、三轮已用旧口径编码的 133 个窗做成盲重编码工作包 |
| `test_*.py` | 单测；同目录运行 |

## 数据

**语料库与判定库都不入 Git。** 各脚本顶部的 `DEFAULT_DB` / `DEFAULT_OUT` 是产出本轮结果那台机器上的本地路径，换机器需用命令行参数覆盖。

| | |
|---|---|
| 输入 | 召回产出库 `candidates.sqlite`（来源见 `../../mining/swe-chat/README.md`） |
| 输出 | `<out>/judgments.sqlite` + `<out>/deliverables/`（五个文件：`redundant_segments.csv`、`borderline_segments.csv`、`session_rollup.csv`、统计 JSON、`README.md`） |
| 已入库的聚合快照 | `docs/research/empirical-study/method/挖掘算法审查-证据快照/`（五个统计文件，不含语料原文） |

## 本轮实跑

| | |
|---|---|
| 判定域 | 12,607 窗（候选 11,836 + 对照 771），来自 4,800 个会话 |
| 调用量 | 每窗两遍 |
| `prompt_hash` | `e7f4cd61a7c71cbe` |
| 主交付集 | 666 段（矛盾闸移除 603 段之后） |

判定协议一改 → `prompt_hash` 变 → 已跑结果不可与新结果混用，续跑时按 `(window_id, pass_no, prompt_hash)` 区分。

## 测试

```bash
cd tools/redundancy-mining/judging/swe-chat && python -m pytest -q
```

脚本之间是同目录平铺 import（`from bundle import ...`），所以要在本目录内运行。测试不需要真实语料库。
