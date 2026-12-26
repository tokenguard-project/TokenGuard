# RQ1 unified scorer (`score_all.py`)

## UID projection before scoring (`uid_projection.py`)

Labels are frozen on the old dump.  The current normalizer can renumber
reply events while preserving calls, model-message indices and original source
coordinates.  Build one auditable table and apply it to predictions before
calling the scorer; do not change labels or detector code.

```powershell
python -I -B -X utf8 tools/rq1-benchmark/uid_projection.py build `
  --index <normalized-index.json> --old-zip <01-Benchmark轨迹.zip> `
  --labels <release/labels.tsv> --manifest <release/manifest.tsv> --out <table-dir>

python -I -B -X utf8 tools/rq1-benchmark/uid_projection.py apply-hits `
  --table <table-dir> --in <ineff_hits.tsv> --out <ineff_hits.projected.tsv> --family ineff

python -I -B -X utf8 tools/rq1-benchmark/uid_projection.py apply-runs `
  --table <table-dir> --in <ad-plain-dir> --out <ad-plain-projected-dir>
```

`apply-runs` accepts plain `.json` and compressed `.json.gz` shards and writes
the same suffix.  A new unit with no old label stays at its real new id and is
listed under `projection.unlabeled_units`; ambiguous evidence is never guessed.
The table contains only ids, coordinates, hashes and short reasons, never raw
prompt/reply text.


同一个计分入口，保留 bench-unify-1130 的原始 CLI，并增加显式 `--version v2`。

- **默认 `--version v1`**：与 `refactor/jobs/bench-unify-1130/score_all.py`
  （SHA256 `f1651dd7772979d8d66174a3c1e21fe15a6e31b406465296f3114a8b91e4624f`）
  逐字节一致，输出列也完全不变。
- **`--version v2`**：按计划 §2 修正 v2 标签的“任一允许类型即单位命中”、
  编号映射、未知清单键/范围外、低效回放完成清单、意图缺答案、硬/软命中、
  x/F.7、误类型、多命中、全体/全家族/小类聚合和实际 A–D 遮罩。
  v2 的 `score.tsv` 在旧列后增加 `basis`、`遮罩`、`x`、`F7`、`sample_fp_any`。

本工具只读输入，不发请求，不写产品代码，不复制 trace。依据：
`评估文档/RQ1-整榜提分执行计划-2026-12-05.md` §2、`分类2.1.md` §5/附录 D、
`低效标注定义-v2.md`、`低效标注范围.md`、`意图漂移取样与计分.md`。

## 运行

```powershell
# v1 原始口径（与原 score_all.py 相同）
python -I -B -X utf8 tools/rq1-benchmark/score_all.py `
  --release <release 目录> --ad-runs <run 目录...> --intent <意图目录...> `
  --ineff-hits <hits.tsv...> --cache <reuse.jsonl> --prev <上次 units.tsv> `
  --out <输出目录>

# v2：标签和清单可以同目录，也可以分开传
python -I -B -X utf8 tools/rq1-benchmark/score_all.py --version v2 `
  --release <含 labels.tsv+manifest.tsv 的目录> `
  --ad-runs <AD run 目录...> --intent <意图目录...> `
  --ineff-hits <低效命中.tsv...> --ineff-complete <低效完成清单.tsv> `
  --intent-complete <意图完成清单.tsv> `
  --out <输出目录>
# 正式整榜默认 A-D 优先遮罩（exclude）。复现已发布低效基线时才显式：
#   --mask-mode wide
```

`--labels`、`--manifest` 可分别覆盖 `--release/labels.tsv` 和
`--release/manifest.tsv`。`--release` 仍然必填（兼容原 CLI）。

## 输入 schema

### `--ineff-hits`（可多个文件）

制表符表，必需列 `unit`、`type`；可选 `trace`、`harness`、`detector`。
`type` 可用 v2 的 `F.*`，也接受 v1 的 `A.3`、`B.2`、`D.2`、`E.4`、`E.5`、`E.6`
（自动归一为 `F.5/F.2/F.1/F.3/F.4/F.6`）。同一单位多行合并。
`F.7` 预测整条丢弃，不进入 FP；不在标签表里的单位只计入
`score-meta.json.low_hits_unknown_unit`。

### 完成清单 `--ineff-complete` / `--intent-complete`（closure 版）

制表符表；**表头可省略**。必需 `trace_id`（或 `trace`）；可选
`segment`、`unit`、`uid`、`status`（或 `outcome`）、`completed`、`stage`、
`source`、`reason`。旧列 `units`/`hits` 保留但不再用于推断完成。

- `segment` 为空、`*` 或 `all` 表示覆盖该 trace 的全部段。
- **逐单位行**：同时给 `unit` 或 `uid` 时只作用于该单位；这是唯一能把
  正例判成“合法无请求/无命中”的证据。建议同时给 `source` 或 `reason`。
- **段/整 trace 行**：只表示回放已尝试；一个 trace 的 `done` 不能推出
  某个 UID 是 `no_case`。低效零命中要判 `FN/TN`，至少要有段/整 trace 的
  `done` 行，或有该单位的已证实命中；只有命中时按命中确证处理。
- **优先级**：单位+段 > 单位+通配段 > 段 > 整 trace；同级取最后一行。
  因此重试后的最终状态覆盖先前状态，段失败不会被整 trace 的 done 盖过；
  但整 trace 失败也不能盖过已证实的单位命中（部分成功）。单位级失败可以
  覆盖命中（最终失败）。
- `status` 缺省视为 `done`。`missing`、`todo`、`pending`、`failed`、
  `error`、`skipped`、`0`、`no`、`false`、`未跑`、`未完成`、`缺回放`、
  `not_run` 表示未跑；也可用 `completed=0/1`。
- **意图专用状态**：`no_case`/`no-case`/`nocase`、`open_authorization`、
  `no_change` 表示正常路径或 rescue 已走完且产品不建请求 → 正例 `FN`、
  负例 `TN`。`missing_answer`、`parse_failed`、`verdict_none`、`not_run`、
  `failed`、`cannot_decide` → `未判` 并写 `miss_reason`。`done` 但无答案
  且单位在 send-list → `missing_answer`；不在 send-list 且无逐单位证据 →
  `no_unit_completion`，不推断 `no_case`。
- **来源校验**：`source` 指向存在的 JSON/JSONL/GZ 时读取；`ok=false`、
  `failed/error`、非 0 返回码等视为失败（`source_failed`）；路径不存在为
  `source_missing`，读不了为 `source_unreadable`。无 `source` 的旧清单视为
  已声明（declared），不会被追溯作废。
- 低效：已确证完成且零命中 → 正例 `FN`、负例 `TN`；无完成清单且无命中 →
  `未判`（`no_completion_evidence`），不再默认整份跑过。
- AD 的完成状态仍由 `--ad-runs` 的 run JSON（`trace`/`units`/`old`）提供；
  一个零命中的 trace 也应写一份 `old={}` 的 run JSON。

### `--ad-runs`（AD run JSON，v2 单位覆盖）

单个 JSON 对象，至少含 `trace`；`units` 是该 trace 已回放的候选单位，
`old` 是命中的 `{unit: detectors}`（通常为 `units` 子集）。可选
`verification`（真实文件含 `part`/`source`/`cli_completion`）、`status`
等。按 trace 合并多个文件/目录，单位按集合去重。

- **trace 完成**：至少一个可读、未显式失败的 run 带非空 `units` 或 `old`。
  只有 `units=[]` 且 `old={}` 的空 run 不算完成（`ad_run_empty`）。
- **逐单位覆盖**：标签单位必须在该 trace 自己的 `units ∪ old` 中。缺单位
  （例如图上没有该节点或该单位未回放）→ `未判`（`ad_unit_missing`），
  不记 `FN/TN`；在 `units` 但零命中 → 正常 `FN/TN`；在 `old` → 正常命中。
- **显式失败**：`verification.cli_completion=false`、`ok/success=false`、
  `failed/error` 或失败 `status` 的 run 不算完成（`ad_run_failed`）；无法
  解析的 JSON 也不算完成（`ad_run_parse_failed`）。失败 run 里已存在的
  `old` 命中仍作为预测计分，但不能支撑零命中单位判 `FN/TN`。
- **旧格式**：没有 `verification` 的 `trace`/`units`/`old` 文件按已声明完成
  处理（`legacy_runs` 计数）；也可以只有 `old`，此时未命中的单位因无
  `units` 证据而记 `ad_unit_missing`。
- v1 入口完全不变：v1 仍只看 trace 是否出现在 run 文件里，空 run 也按旧
  行为处理。

`units.tsv` 的 `ad_run_state` 取值：`done_hit`、`done_no_hit`、`unit_missing`、
`trace_missing`、`empty`、`failed`、`parse_failed`、`invalid`、`hit_only`；
非冗余家族为空。`ad_run_reason` 在未判行写原因。

### 标签 / 清单

`labels.tsv` 必需列：`uid,family,trace_id,segment,unit,part,harness,y,type,type_old`。
`manifest.tsv` 必需列：`trace_id,segment,in_scope`。`in_scope=1` 才进
“部分/全部”合计；`in_scope=0` 单列 `范围外`；清单里没有的键单列 `无键`。
两者都不进总分。

## v2 计分口径

- **低效总体（`basis=unit`，`type=ALL`）**：一个单位只算一次。标签类型集合
  与预测类型集合有交集即 `TP`；正例无交集记 `FN`，若还有预测则同时在该单位上
  记一个总体 `FP`；负例有预测记 `FP`，否则 `TN`。多标、任一同族类型命中都算。
- **`basis=single_type`**：只取单类型标签单位（正式 #161 的 16,635 单类型表）；
  每个预测类型分别记 TP/FP。
- **`basis=per_label`**：多类型标签按每个标签类型分别记一次（F.1 的 144 分母）。
- **发布侧 x**：`y=x` 的标签保留；有预测时计入 P 分母（`FP`），无预测不记
  TP/FN/TN。**国产侧 x/F.7**：整单位剔除（x 与 F.7 都不计）。
- **F.7**：标签为 F.7 的单位整单位剔除；预测为 F.7 的命中整条丢弃。
- **AD 遮罩**：v2 默认 `--mask-mode exclude`，按产品优先级“A–D 先于低效”
  把遮罩单位从低效 P/R 分母移除；`--mask-mode wide` 只用于复现已发布低效
  基线，遮罩单位仍按原预测计分，同时在 `遮罩` 列报数。两种口径都输出；
  同一单位传多个 hits 文件也不能把已压掉的命中扭回 `TP`。
- **A–D**：保持 v1 的原有全量、八批/国产“有正例 trace”主范围和 R3 规则；
  v2 只修正范围外/无键不进入合计，并让未判行始终进入总表。国产 A–D
  15,079 单位、220/15/68 已用 `dom-ad-timeout-min-1204/work/runs-final` 实跑核对。
- **意图**：正例报召回；`label0` 抽样报误报。`sample_fp` 为主口径
  （不含 `intent_violation:v1`），`sample_fp_any` 含违反限制支。结构命中区分
  hard（非门控）与 soft（仅门控）；仅有 soft 的命中记 `R3`，不记 TP/FP。
  **主口径与 R3-first 分列**：`basis=unit` 的 `R` 分母对意图为
  `TP+FN+R3`（R3 算未命中），`basis=r3first` 行把门控单位从分子分母一起剔除，
  `R3_first_*` 列给出该诊断；`R_all` 再把 `未判` 计入分母。`CANNOT_DECIDE`、
  `verdict=None`、解析失败、缺答均为 `未判`，不混入 `FN`。
- **样本**：`label0` 按 `unit` 去重，按 `label_y=0` 和 manifest 范围内 trace
  过滤；被去掉的重复/范围外/非 0 样本计数写入 `score-meta.json`。
- **harness**：优先用 manifest 的 harness；`Copilot CLI`/`Copilot IDE`/
  `GitHub Copilot` 并成 `Copilot`，`Cursor IDE` 并成 `Cursor`。

## 输出

`score.tsv`（v2 列）：
`part,family,type,harness,basis,TP,FP,FN,TN,R3,未判,遮罩,x,F7,P,R,
P_denom,R_denom,R_all,R3_first_TP,R3_first_denom,R3_first_R,
sample_n,sample_answered,sample_fp,sample_fp_any,sample_fp_rate,
source_type,display_type,display_note`。

- `P_denom=TP+FP`，`R_denom=TP+FN(+R3 仅意图主口径)`；`R_all` 把 `未判`
  计入分母；`R3_first_*` 是意图的 R3-first 诊断。
- `basis` 取 `unit`（总体）、`single_type`（16,635 单类型）、`per_label`
  （每标签）或 `r3first`（仅意图）。
- `type` 是计分/标签来源编号；`source_type` 与它相同，单独保留以便展示列
  永远不覆盖来源。`display_type` 是按 `分类2.1.md` 附录 D 派生的展示编号，
  `ALL` 行也是 `ALL`。`display_note` 记录映射说明；无类型、未注明、F.7
  不编造编号，展示列为空。

`units.tsv`（v2 列）：在 v1 列后增加
`label_types,pred_types,masked,miss_reason,completion_state,completion_source,
completion_stage,unit_kind,label_source_types,label_display_types,
label_display_note,pred_source_types,pred_display_types,ad_run_state,
ad_run_reason`。`unit_kind` 为 `reply`（m 回复）/`event`（e 工具调用）/`other`。
`ad_run_state`/`ad_run_reason` 只对冗余 A–D 行非空，按上节逐单位给出
`done_hit`/`done_no_hit`/`unit_missing`/`trace_missing`/`empty`/`failed`/
`parse_failed`/`invalid`/`hit_only`。

- `label_source_types` 原样保存标签 `type`，多标不拆散；`label_display_types`
  按附录 D 逐标映射并保序，例如 `F.1,F.4 → D.2,E.5`。
- `pred_source_types` 是计分用的规范预测类型（`F.*`/`A.2`），
  `pred_display_types` 是它的附录 D 展示编号；错类型预测也能直接读展示号。
- `type_old` 原样保留，不参与展示派生；因此旧号缺失或错号（如 `F.2` 的旧号
  `E.5`）不会改变 `B.2` 展示。历史冗余 `A.2`（旧“重复查询”）按附录 A 并入
  `A.1`，`family=redundancy` 与来源 `A.2` 保留；低效 `A.2` 仍展示 `A.2`。
- `label_display_note` 取值包括 `untyped`、`unannotated`、`withdrawn_F7`、
  `historical_redundancy_A.2->A.1`、`family_mismatch`、`unknown_type`；多个说明
  以 `;` 连接。无类型行展示列为空，不猜测。

`undecided.tsv`：`part,family,miss_reason,count`，总表每个 `未判` 的去向。

`diff.tsv`：**严格按 UID 匹配**，绝不按 `unit` 回退。列为
`uid,unit,family,type,before,after,result_changed,desc_changed,changed_fields,
part,harness,before_type,after_type,before_detectors,after_detectors,
before_masked,after_masked,before_miss,after_miss`。`result_changed=1` 才是
计分翻动；`desc_changed=1` 但 `result_changed` 为空只算字面/描述变化。
另出 `diff-added.tsv`、`diff-removed.tsv`、`diff-unmatched.tsv`。

`score-meta.json`：版本、完成清单行数与状态分类、未判按族/原因、reply/event、
harness 原值/归一、sample 去重/过滤、diff 计数、范围计数、F.7 丢弃数、遮罩数
和输入 SHA256。AD 另给 `ad_run_stats`（文件/trace/ok/failed/legacy/empty/
parse 计数）和 `ad_unit_coverage`（在范围非 x A–D 标签按
`covered_hit`/`covered_no_hit`/`missing_unit`/`not_done` 分解；`not_done`
再按原因细分），重复传入同一 run 目录时标签与 trace 计数不重复。

## 测试

```powershell
python -I -B -X utf8 -m pytest tools/rq1-benchmark/tests -q
python -I -B -X utf8 -m compileall -q tools/rq1-benchmark
```

测试使用合成小表，不读私有 trace。真实输入的 16 例探针、v1 全表复现、
发布/国产低效基线、国产 A–D 和变异验证在作业目录
`refactor/jobs/score-v2-1205/` 中，输入只读。

## 842 条 / 11 款 Harness / 13 小类规范复现

闭集口径：closing v3.3 计分表 + 剔除 8 条非真实 IDE 会话（SpecStory）后，
**842 条有正例 Trace / 11 款 Harness / 13 个活跃小类**。整条链路只读输入、
不发请求、不复制 trace。

### 1. 重新计分（closing v3.3，排除 A.2 / F.5）

```powershell
python -I -B -X utf8 tools/rq1-benchmark/score_all_closing.py --version v2 `
  --release <release 目录> --labels <labels_closing_v2.tsv> `
  --manifest <manifest.tsv> `
  --ad-runs <AD run 目录...> --intent <意图目录...> `
  --ineff-hits <低效命中.tsv...> --ineff-complete <低效完成清单.tsv> `
  --intent-complete <意图完成清单.tsv> `
  --mask-mode exclude --exclude-a2 --exclude-f5 --out <输出目录>
```

`--exclude-a2` / `--exclude-f5` 让纯 A.2、纯 F.5 单位整单位移出 13 小类口径；
`units.tsv` 中以 `EXCLUDED_A2` / `EXCLUDED_F5` 结果行留痕。

### 2. 汇总表与 RQ1 指标（`compute_benchmark_842.py`）

脚本不写死任何本地盘符，所有输入来自 `--data-dir` 或显式覆盖参数。
`--data-dir` 约定的目录结构：

```text
<data-dir>/
  release/manifest.tsv
  release/labels.tsv
  release/normalized-index.json
  score/units.tsv
  score/adjudication_73.tsv
  tables/trace_metadata_842.csv
  traces/                       # 可选：解包后的 trace 根目录
```

```powershell
python -I -B -X utf8 tools/rq1-benchmark/compute_benchmark_842.py `
  --data-dir <data-dir> --out-json <out.json> --out-tables-dir <out-tables>
```

等价的全显式写法：

```powershell
python -I -B -X utf8 tools/rq1-benchmark/compute_benchmark_842.py `
  --manifest <manifest.tsv> --labels <labels.tsv> --units <units.tsv> `
  --adjudication <adjudication_73.tsv> --metadata <trace_metadata.csv> `
  --normalized-index <normalized-index.json> `
  --traces-dir <解包 trace 根目录> `
  --out-json <out.json> --out-tables-dir <out-tables>
```

- `events_path` 支持上游绝对路径，也支持相对 `--traces-dir` 的路径（HF 解包
  的 `01-Benchmark轨迹-v2-842.zip`）；`call_map.jsonl` 与 `events.jsonl` 同目录，
  按 `(offset, size)` 字节偏移读取。
- `--unit-op-map` 可额外传入 `unit,operation,tool_name_raw` 制表符表，覆盖/补充
  操作类型映射。
- 硬校验（默认开启，仅对完整 842 语料）：`traces=842`、`steps=132200`、
  `harness=11`、`pos_units_unique=11617`、跨表 `TP=10997 / FP=335 / FN=492`、
  `P=97.04 / R=95.72 / F1=96.38`、P10 对账、P12/P14 三桶求和，以及
  “活跃集合中不含 SpecStory”。任一不满足即报错。
- 合成/子集数据用 `--allow-subset`（或显式 `--no-verify-closing-assertions`）
  关闭硬门；跨表一致性仍会计算并写入 `validation`。
- 输出 JSON 含 `totals`、`p3_subtypes`、`p4_tasks`、`p5_summary`、
  `p6_harnesses`、`p7_comp`、`p8_fam`、`p8_task_big`、`p9_tasks`、`p9_ops`、
  `p10_subtypes`、`p11_harnesses`、`p12_fp_buckets`、`p14_fn_buckets`、
  `p10_reconciliation` 与 `validation`；`--out-tables-dir` 额外导出
  `p8_fam.csv`、`p9_tasks.csv`、`p9_ops.csv`、`p10_subtypes.csv`、
  `p11_harnesses.csv`。

### 2b. 导出 8 页公式底表（`export_excel_842.py`）

在 `compute_benchmark_842.py` 的全量复算之上，导出公式驱动的
`Benchmark与RQ1底表_842.xlsx`（所有汇总、计数、P/R/F1、每百步密度、桶占比与
73 条审计 FPR 都是指向 `明细_*` 底表的标准非数组公式；仅中位数/分位数为静态
核对值）：

```powershell
python -I -B -X utf8 tools/rq1-benchmark/export_excel_842.py `
  --data-dir <data-dir> --out-xlsx Benchmark与RQ1底表_842.xlsx
```

- 加 `--recalc` 会在 Windows + Microsoft Excel 环境下用 Excel COM
  （`CalculateFullRebuild`）写回公式缓存值，便于非 Excel 阅读器直接取值；
  缺少 `pywin32` / Excel 时抛出明确的 `RuntimeError`。
- 合成/子集语料加 `--allow-subset` 关闭 842 硬校验（与复算脚本同一开关）。
- 若 `--data-dir` 下没有解包的 `traces/`，但存在
  `tables/unit_operation_map_842.tsv`，脚本会自动改用它做操作类型映射，
  无需解压归一化轨迹。
- 工作簿共 8 页：`明细_842条Trace`、`明细_13小类与操作_底层`、
  `00_口径说明与总览`、`01_13小类GT与RQ1`、`02_11类任务规模与RQ1`、
  `03_图结构与运行态`、`04_11款Harness构成与RQ1`、`05_6类操作与误漏报三桶`。
- 离线测试在 `tools/rq1-benchmark/tests/test_export_excel_842.py`：复用合成
  3 条 Trace 语料，校验 8 页顺序、53 列明细、全部公式范围（动态 `det_last`）、
  空裁决与无 COM 两条降级路径，以及全簿零 Excel 错误 token。

### 3. 数据卫生

- 13 小类之外的纯 `A.2` / `F.5` 标签不进入正例集合（`EXCLUDED_TYPES`）。
- SpecStory 不属于 11 款 Harness：按 `units.tsv` 的 harness 列显式剔除并计数，
  绝不进入任何表格；未知 Harness 直接报错，不静默吞掉。
- 冗余家族遵循 `part == "原有"` 或该 Trace 已有冗余 TP/FN 或结果 `未判` 的
  计分门控；裁决表只把 `GENUINE_FP` / `BORDERLINE_KEEP_FP` 追加为意图误报，
  `TRUE_INTENT_POSITIVE_UNADJUDICATED` 不计。

对应的离线测试在 `tools/rq1-benchmark/tests/test_benchmark_842.py`，使用
`tmp_path` 合成 3 条干净 Trace（另有 1 条被剔除的 SpecStory 与 1 条范围外
Trace），覆盖多 Harness / 多任务 / 多小类、相对 `events_path`、字节偏移
`call_map`、裁决 FP 与全部跨表不变量。
