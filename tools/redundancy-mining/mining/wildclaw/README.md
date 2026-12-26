# WildClawBench 数据试点、阶段 3 复放与阶段 4 收口工具

本目录是 WildClawBench 小样本语料包（阶段 1）的独立研究脚本集：完成来源冻结、按任务划分、保真解码、字段审计和证据包导出。它只做数据定位与证据保全，不把样本数量、字段完整率或工具重复次数当成冗余发现结果。阶段 3 在本目录另加三个复放脚本，把同一批冻结证据喂给**固定的公共检测器**，再逐条回原文审查；阶段 4 另加 `closeout.py`，在证据完整的输入上重判阶段三的处置并输出类型级与任务级清单。

计划依据：

- 阶段 1：`docs/plans/current/冗余类型扩充-阶段1-实现计划.md`（含阶段 0 文档依赖）
- 阶段 3：`docs/plans/current/冗余类型扩充-阶段3-实现计划.md`
- 阶段 4：`docs/plans/current/冗余类型扩充-阶段4-实现计划.md`

## 环境

使用执行工作树根目录下的隔离虚拟环境，不改动产品运行依赖：

```bash
py -3 -m venv .tmp/wildclaw-phase1-venv
.tmp/wildclaw-phase1-venv/Scripts/python.exe -m pip install 'duckdb>=1.1,<2' huggingface_hub 'pytest>=8'
```

实际记录版本（2026-09-16 首次安装，写入 `source.json.environment`）：

| 组件 | 版本 |
|---|---|
| Python | 3.14.0 |
| duckdb | 1.5.5 |
| huggingface_hub | 1.31.0 |
| pytest | 9.1.1 |

数据仓库固定为 `internlm/WildClawBench-Trajectories`，以 Hub API 取得 commit SHA 后所有下载均钉在该 SHA。默认下载预算 **2 GiB**（`--max-bytes 2147483648`，含 Hub 缓存带来的实际新增下载），预算不足记 `budget_exceeded`，不自动扩大。

## CLI 契约

所有命令从实现工作树根目录运行；`W` = `tools/redundancy-mining/mining/wildclaw`，`D` = `.tmp/redundancy-expansion/wildclaw-phase1`。每个脚本能由文件路径直接执行。

```bash
PY=.tmp/wildclaw-phase1-venv/Scripts/python.exe
W=tools/redundancy-mining/mining/wildclaw
D=.tmp/redundancy-expansion/wildclaw-phase1

# 1) 来源冻结：枚举远端目录、固定 README/许可/Parquet、写 source.json 与 catalog
"$PY" "$W/inventory.py" freeze --out "$D" --max-bytes 2147483648

# 2) 按 sample 选择下载 session（group 取 schema_probe 或 all_selected）
"$PY" "$W/inventory.py" fetch --data "$D" --group schema_probe

# 3) 来源身份复验：重算 raw 哈希与清单比对
"$PY" "$W/inventory.py" verify --data "$D"

# 3b) 映射核实后修订目录：重验每个 session 头后写回 catalog（先写失败测试再改映射）
"$PY" "$W/inventory.py" remap --data "$D" --mapping "$D/mapping.json"

# 4) 冻结任务划分与试点样本（固定种子，仅用目录元数据）
"$PY" "$W/sample.py" --catalog "$D/catalog.jsonl" --out "$D" --seed wildclaw-phase1-v1-20260916

# 5) 保真解码为研究事件视图
"$PY" "$W/decode.py" --data "$D" --group schema_probe|all_selected

# 6) 审计配对、证据能力并导出 runs.jsonl / summary.json
"$PY" "$W/audit.py" --data "$D"

# 7) 导出证据包与 handoff；--verify 复验整链并输出逐项核验数量
"$PY" "$W/packet.py" --data "$D" [--verify]
# 可选：按记录边界导出前缀包（仅证序列裁剪）
"$PY" "$W/packet.py" --data "$D" --prefix RUN_ID:SEQ
```

## 数据与恢复

- 原始数据与运行产物只放在执行工作树的 `D`（`.tmp/` 已被 `.gitignore` 忽略）。`source.json` 记录固定 revision、许可来源、版本、下载预算与环境版本；`inventory.jsonl` 记录远端清单与逐文件下载状态。
- 重复运行仅复用身份与 SHA-256 匹配的文件；配置改变写新运行目录，禁止覆盖旧结果。中断后重跑 `freeze`／`fetch` 会跳过已验证文件继续。
- 下载先落临时目标，哈希验证通过后才登记完成；失败文件不进入后续阶段。
- 模型显示名不能凭去空格等方式猜目录名；映射不唯一的运行记 unresolved／pending，由 schema_probe 头核实后才可下载。
- 划分种子固定 `wildclaw-phase1-v1-20260916`，执行期间不得因 main 前进而静默改变数据 revision 或已冻结的划分。

## 纪律

- **raw 不入库**：trace、图片、Hub 缓存、下载凭据和原始归档一律不提交 Git；`D/` 中只有派生的 JSON/JSONL 元数据可读，`raw/` 保持只读并带源文件哈希与字节长度。
- 盲读包（`packets/`）与终局元数据（`evaluation-only/`）目录隔离；packet manifest 不嵌入终局标签、评分或“冗余类型”字段。
- holdout 任务的内容不供 schema_probe、人工精读或规则开发，只做目录级数量检查。
- 测试以模拟 Hub 与内联 fixture 为主，不读网络、不读真实 holdout。

## 2026-09-16 阶段 1 实际执行记录

按计划顺序完整执行，产物全部在执行工作树的 `D`（不入库）：

1. `freeze` → revision `d2816016…fd93`，README+parquet（≈24 MiB），catalog 720 行（当时全部 unresolved：12 个显示名 vs 10 个 session 目录）。
2. `sample`（种子 `wildclaw-phase1-v1-20260916`）→ 45 dev / 15 holdout；15 任务／30 运行全达标；30 运行 pending，生成 10 个映射探针（`mapping_probes.json`）。
3. 探针下载 → 头部核实 10 对目录↔模型映射（`mapping.json` v1）→ `remap` 写回 catalog（600 行 resolved、120 行 Qwen 无 session）→ `sample` 重跑（split 未漂移，runs resolved）。
4. `fetch --group schema_probe`（6 运行）→ 字段实测冻结为 [schema 文档](../../../../docs/empirical-study/dataset/observations/wildclaw-phase1-schema.md) r1。
5. `decode`（r1）→ 发现 4 个运行含内联 `image` 块与 `web_fetch` 工具 → 按纪律回任务 3 补文档并以失败测试扩展解码（r2：image 块按角色映射、>4 KiB base64 外置到 `views/media/<sha>.b64`，可逐字重建）。
6. `fetch/decode --group all_selected` → `audit`：405 调用／406 结果消息／405 配对、1 孤立结果、0 歧义、0 缺失；能力矩阵见 [结果报告](../../../../docs/empirical-study/dataset/observations/wildclaw-phase1-results.md)。
7. `packet` 导出 30/30 包 + evaluation-only + handoff，另含 1 个示例前缀包；`--verify` 全部检查通过（退出码 0）。人工核销记录在 `D/review.jsonl`（49 条，核销人=执行代理）。

派生文件说明（`D/`）：`views/<run_id>.jsonl` 为保真事件流，`views/<run_id>.meta.json` 为结构元数据，`views/media/` 存原始 base64 文本，`decode_manifest.json` 记录逐运行解码状态；`mapping.json`／`mapping_probes.json` 为映射核实中间产物。

## 2026-09-18 阶段 3：公共检测复放与候选收口

阶段 3 不重做数据冻结，直接消费阶段 1 的冻结包（`P1`）与阶段 2 的线索产物（`P2`），并在**独立进程**内加载一份固定提交的公共算法仓库（`E`），把 WildClaw 证据薄映射成公共行为图后复用其结构检测器。**不复制检测逻辑，不把 WildClaw 注册成在线来源。**

阶段 3 的运行产物目录 `P3 = .tmp/redundancy-expansion/wildclaw-phase3`。当前已产出 `input_manifest.json`、`adapter_coverage.json`、`detector_hits.jsonl`、`engine_import.json`、`worker_report.json`、`summary.json`。

### 输入冻结复验（现在可用）

```bash
PY=py
W=tools/redundancy-mining/mining/wildclaw
P1=<阶段1执行工作树>/.tmp/redundancy-expansion/wildclaw-phase1

# 用本分支的原脚本复验冻结包：逐项核验 raw/划分/视图/包/媒体/handoff
"$PY" "$W/packet.py" --data "$P1" --verify
```

阶段 3 的 `input_manifest.json` 记录本次复验的逐项数量、逐包 `content_hash`、阶段二产物的 SHA-256、31 条线索的 ID 唯一性与 allowlist 归属判定，以及引擎固定提交。**旧锚点 `c240c837…` 的包不可恢复**，因此只基于当前已验证包（`bada50a6…`）作结论，线索逐条回源；详见类型规格文档 §1.1。

### 复放 CLI

三个脚本由阶段 3 计划规定，均已实现：

```bash
# 任务 3：薄适配 + 复用公共检测，覆盖全部 30 运行
"$PY" "$W/replay_detect.py" --data "$P1" --engine-repo "$E" \
      --expected-engine-commit 4dd372ac2 --out "$P3"

# 任务 4：合并线索与命中、审查、收口任务清单
"$PY" "$W/review_instances.py" --phase1 "$P1" --phase2 "$P2" --phase3 "$P3" --prepare
"$PY" "$W/review_instances.py" --phase1 "$P1" --phase2 "$P2" --phase3 "$P3" --finalize
```

- `replay_adapter.py`：证据事件 → 公共图输入的薄映射（保留 `source event_id` / `source_line` / `json_pointer`，输出 node→events 对照；时间用显式标注的 synthetic 顺序时间）。
- `replay_detect.py`：校验引擎路径与实到 commit，子进程导入、建图、调用公共结构检测器，导出原始命中与**适配覆盖限制**。公共检测声称 REDUNDANT 仍只是研究审查线索，不直接入实例库。逐检测器声明支持度并写进 `adapter_coverage.json`：`idle_loop` / `blind_retry` 为 `supported`（前者需失败反馈边，实测可达；后者只覆盖命令类重试，依赖结果哈希的文件类重试弃权），`repetition_read` 与 `verification_gap` 为 `degraded`（前者请求范围不可投影、且脚本重写的产物对失效规则不可见；后者的"回读同一文件"判据看不见本语料真实的验证通道——重跑生成器读产物、看渲染图），`zero_info_repeat` / `zero_info_undo` 为 `unsupported`（证据包既无结果哈希也无 `action_detail`，**不靠在这里重算哈希来凑出内容身份**）。**不支持不等于无冗余。**
- `review_instances.py`：队列 = 31 条线索 ∪ 全部检测命中 ∪ 从全量 30 运行另选的真实难负例，逐条原文审查后输出 `instances.jsonl` / `tasks.json`。脚本不判案：它组装审查包（完整任务约束 + 按序工具调用 + 被引原文）、逐条回原文校验引用、把未审项与引用错位挡住完成。D.1 记入实例但不进运行时清单。

### 阶段 3 纪律（相对阶段 1 的增量）

- **不伪造图事实**：结果缺 `success` 时不依赖公共 builder 的默认布尔值（该 builder 在判失败与判成功两处默认方向相反），改为把该事件留在 sidecar、不投影进图，并把受影响运行标 `limitation`。
- **不冒充**：`image` 视觉工具不映射成 `Read`；未知工具不映射成任何文件工具。
- **检测 ≠ 判定**：结构命中只是审查队列的入口；`insufficient` 与未命中都不是负例。
- **引擎不并入**：公共算法仓库不合并进实施分支，只按显式路径与固定提交导入，并记录实际 `__file__` 与提交。

## 2026-09-18 阶段 4：证据补全与结果收口

阶段 4 不重跑检测器、不增加来源，只补齐阶段 3 明确留下的三个缺口：审查输入不含工具返回、人工报告与机器清单口径不一致、G7/G8 撤回后成员没有全部进入可核验的转归表。入口是新增的 `M/closeout.py`（阶段 3 的 `review_instances.py` 仍是阶段 3 的复放脚本，二者不互相替代）。

计划依据：`docs/plans/current/冗余类型扩充-阶段4-实现计划.md`；结果见 `docs/empirical-study/dataset/observations/wildclaw-phase4-results.md`，最终规格见 `docs/empirical-study/taxonomy/冗余类型扩充-阶段4-最终规格与任务.md`。

产物目录 `P4 = .tmp/redundancy-expansion/wildclaw-phase4`（`.tmp/` 已被 gitignore）。**阶段一至三的目录只读，不覆盖。**

### 收口 CLI（PowerShell，本机实测路径）

```powershell
$PY = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase4-impl\.tmp\wildclaw-phase4-venv\Scripts\python.exe"
$W  = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase4-impl\tools\redundancy-mining\mining\wildclaw"
$P1 = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase1-plan\.tmp\redundancy-expansion\wildclaw-phase1"
$P2 = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase2-impl\.tmp\redundancy-expansion\wildclaw-phase2"
$P3 = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase3-impl\.tmp\redundancy-expansion\wildclaw-phase3"
$P4 = "D:\work\auto_promotion\token_reduce\.claude\worktrees\redundancy-phase4-impl\.tmp\redundancy-expansion\wildclaw-phase4"

# 0) 基线：只读重算阶段三计数、记阶段一/二/三输入的逐文件 SHA-256（不改任何标签）
& $PY "$P4\baseline_recount.py" --phase1 $P1 --phase2 $P2 --phase3 $P3 --out $P4

# 1) 队列表：阶段三 54 条 ∪ G7/G8 的 6 个成员（并集键 run_id + type_id + 成员事件）
& $PY "$W\closeout.py" --phase1 $P1 --phase2 $P2 --phase3 $P3 --out $P4 --prepare

# 2) 只算不发：逐条组装请求并检查上下文预估，不调用任何远端
& $PY "$W\closeout.py" --phase1 $P1 --out $P4 --dry-run

# 3) 有限复核：39 条待审，上限 100 次调用 / 4 小时，串行；触顶即报 partial
#    --resume 保留已落盘的原始响应与卡片，只在追加时用
& $PY "$W\closeout.py" --phase1 $P1 --phase3 $P3 --out $P4 --review --resume

# 4) 收口：写 dispositions/instances、revisions、tasks、id_map、summary
& $PY "$W\closeout.py" --phase1 $P1 --phase3 $P3 --out $P4 --finalize

# 5) 类型级代表例：每类型 1 个，只装入 cutoff 以内的记录；不成立最多再换 1 条路径
& $PY "$W\closeout.py" --phase1 $P1 --out $P4 --prepare-prefix
& $PY "$W\closeout.py" --phase1 $P1 --out $P4 --run-prefix --resume
& $PY "$W\closeout.py" --phase1 $P1 --phase3 $P3 --out $P4 --finalize   # 回填 prefix 字段
```

判据与 `verification_gap` / `repetition_read` 的产品修复不在本轮：那两个检测器的修复另行立项，本轮只输出带原文的最小反例。

### 本轮实际执行结果（2026-09-19）

| 项 | 值 |
|---|---|
| 队列 / 复用 / 重审 | 60 / 21 / 39 |
| 实耗 | 65 次调用、4383 秒（上限 100 次 / 4 小时，未触顶）；模型 `deepseek-flash`；`protocol_hash = 1636bf8d…` |
| 已处置 | 59（本轮判定 38 + 复用 21）；未决 1（`q_5105d6d5a66bf317`，判官引文始终无法定位，按门禁拒收，不算正例也不算负例） |
| 判定 | accepted 6（其中事后 D.1 两条）／rejected 52（justified 26、not_this_type 26）／insufficient 1 |
| type_scope | runtime_candidate 4、posthoc 2、unresolved 53 |
| 正例任务 / 难负例任务 | 4 / 8 |
| 类型级代表例 | A.1 → **supported**（`q_a91df99b15f061e0`，边界 sequence 73）；A.2 → **unsupported**（`q_947982e84404ce04`，边界 sequence 20，被标返回不在边界内） |

复核分三轮：第 1 轮 39 条中 7 条因修复请求未点名错误引文而被拒（工具缺陷，非判官问题）；补上 `citation_detail()` 与可用指针形式后第 2 轮恢复 5 条；再补上"至少保留一条能定位的引文"后第 3 轮恢复 1 条；最后 1 条按"每条最多一轮补证、不无限循环"记未决。三轮同协议，第 1 轮结果不受影响。逐条计数与理由见 `docs/empirical-study/dataset/observations/wildclaw-phase4-results.md` §8。

### 阶段 4 纪律（相对阶段 3 的增量）

- **展示不能冒充证据**：审查输入给的是该运行的完整记录文本（每个条目的附件另记 sha256 与段数）。附件超限按行切段并写明段数，**不静默截断**；来源自身声明的字段缺口（`missing`）与展示折叠分开记。
- **一个声明要有它的证据**：A.1/A.2/A.3 判 accepted 必须给 `increment_basis`——要么引用两条工具返回本身，要么引用某命令字段的**全部**记录值。相同路径、相同参数、折叠摘要都不算。
- **未决不是负例**：`insufficient` 单列，不进正例也不进难负例。
- **类型属性与实例判定分开**：`type_scope`（runtime_candidate / posthoc / unresolved）说这个类型在本轮能主张什么，`prefix_check`（not_checked / supported / unsupported / insufficient）说有没有真问过；旧的 `runtime_instances=52` 只是"非 D.1 条目数"，不沿用它的名字宣称资格化。
- **前缀不含后到信息**：被标事件是工具返回时，前缀边界取**产生它的调用**——返回是后到的信息。引文越过边界直接拒收；替换边界之后的文本不改变请求。
- **不宣称当时已能被制止**：调用结果出来才发现浪费，不等于那次调用可以撤回。代表例只说明类型级路径存在，不使该类型的全部实例自动 qualified。
- **预算先扣后发**：每次实际传输尝试**发出前**检查并扣记（阶段二是 `invoke()` 返回后记一次，一个作业能在只够一次的额度上用掉三次）。
- **撤回的名字不复活**：G7 成员按 A.1 审、G8 成员按 E.8 审，并类本身不构成 accepted。
