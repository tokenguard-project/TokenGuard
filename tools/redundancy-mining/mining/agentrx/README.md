# AgentRx 失败前窗口召回脚本

从 AgentRx 失败轨迹数据集召回「失败前窗口」及窗口内的冗余暗示信号，落成 SQLite，供人工开放编码使用。

**只做召回，不做冗余判定。** 输出 schema 中没有 `is_redundant`、`redundancy_type`、置信度或人工标签字段，有测试守着这条边界。规则回答「此处发生了 X」，不回答「这算不算冗余」。

**不调用大模型，不复用产品侧的图建模、Intent 检测、循环检测或冗余检测代码**——否则构成用算法证明算法的循环论证。

## 文件

| 文件 | |
|---|---|
| `agentrx_miner.py` | 全部实现，单文件，只依赖标准库 |
| `rules.v1.json` | 10 条规则定义 |
| `test_agentrx_miner.py` | 61 个测试 |

## 依赖

无。脚本只用标准库，不需要安装任何东西。

## 运行

```bash
python agentrx_miner.py run --dataset-dir <AgentRx 目录> --out <输出目录>
```

`run` 依次执行三个阶段：

| 阶段 | 产出 |
|---|---|
| `profile` | `profile.json` — 字段路径、各 split 计数、角色分布、类别与 agent 词表、连接覆盖率、根因步分布、数据实情 |
| `recall` | `candidates.sqlite` + `bundle-manifest.json` |
| `verify` | 重算 `content_hash` 与行数，比对 manifest |

也可单独调用 `profile` / `recall` / `verify`，以及：

```bash
python agentrx_miner.py show --bundle-dir <...>
python agentrx_miner.py show --bundle-dir <...> --trajectory-id tau_retail_2 --max-chars 400
```

`show` 不带 `--trajectory-id` 时列出全部窗口；带上时渲染该窗口的全部步骤与命中。`--max-steps` / `--max-chars` 只截断终端预览，库里的窗口始终完整，报告的窗口边界始终是真实边界。

输出目录不得位于数据集目录内部。

## 召回方法

### 事件

以轨迹的 `steps` 为基础构造事件，每步一行。`substeps` 恒为长度 1，拍平存储；`sub_index` 原样保留。正文存全文不截断，另存该步的原始 JSON。原始 JSONL 行逐字节存进 `source_record`。

**87 条轨迹的全部 4,057 步都入库**，不论该轨迹是否有标注、该步是否落在窗口内。

从正文中另行解析两类嵌入结构，解析失败不是错误：

- tau 的 `assistant` 步：若正文可解析为工具调用列表，存进 `tool_call_json`。
- magentic 的 `Orchestrator (thought)` 步：若正文含 `Updated Ledger:`，取其后第一个 JSON 对象存进 `ledger_json`（正文尾部还有散文，所以只取一个值）。

### 角色

原始角色字符串原样存进 `role`，另行解析为 `role_base` / `role_target` / `role_kind`。`Orchestrator (-> WebSurfer)` 解析为基名 `Orchestrator`、目标 `WebSurfer`、类别 `orchestrator_delegation`。未知形状的角色是致命错误，不归入兜底类别。

`role_kind` 九类：`assistant`、`tool`、`user`、`system`、`human`、`agent_response`、`orchestrator_thought`、`orchestrator_delegation`、`orchestrator_termination`。

### 信号

10 条规则，全部启用。每条规则命中一个步骤，写入 `signal_hit`。文本匹配一律先做 NFKC + casefold + 空白折叠；模式按规则文件中的顺序试，首个命中者写入 `matched_value`。

| 规则 | 判据 | 作用 split | `signal_origin` |
|---|---|---|---|
| `A1.annotated_failure` | 每条 `failures[]` 记录，命中其 `step_number` 所在步 | 双 | `dataset_annotation` |
| `A2.root_cause_step` | 每条标注轨迹的根因步 | 双 | `dataset_annotation` |
| `S1.repeated_step_content` | 归一化正文在本轨迹内重复出现，命中后一次 | 双 | `independent_script` |
| `S2.repeated_tool_call` | 工具调用重复，命中后一次 | tau | `independent_script` |
| `S3.repeated_delegation` | 同一目标收到同一条指令，命中后一次 | magentic | `independent_script` |
| `S4.tool_error` | `tool` / `agent_response` 步正文匹配报错词表 | 双 | `independent_script` |
| `S5.self_correction_text` | `assistant` / `agent_response` / `orchestrator_thought` 步正文匹配自述返工词表 | 双 | `independent_script` |
| `S6.ledger_in_loop` | ledger 的 `is_in_loop.answer` 为 true | magentic | `independent_script` |
| `S7.ledger_no_progress` | ledger 的 `is_progress_being_made.answer` 为 false | magentic | `independent_script` |
| `S8.user_pushback` | `user` 步（不含该轨迹第一条 user 步）正文匹配返工词表 | tau | `independent_script` |

`signal_origin` 二分是为了让「不依赖数据集标注」的召回量可以单独统计。

三条重复类规则的键：

- `S1` 用归一化正文本身，跳过空正文和以 `next speaker` 开头的常量。
- `S2` 用工具调用的 `function.name` 与 `arguments`，**不含每次调用唯一的 `id`**；用整条 JSON 做键会让两次相同调用永不匹配。原始调用仍完整存在 `tool_call_json`。
- `S3` 用 `role_target` 加归一化正文；同一条指令发给不同目标不算重复。

三者都在 `detail_json` 里记录 `prior_step_index`、`distance` 和 `occurrence`，不设距离阈值。

以下两项不做成规则：`next speaker` 常量作为 `S1` 的排除前缀并单独计数；`Max time/rounds reached` 用于 `trajectory.terminal_state` 分类（未标注轨迹没有窗口，规则命中会悬空）。

### 窗口

每条**有标注**的轨迹出一个窗口：第 1 步到根因步，**含根因步**。

- 根因步经 `root_cause_failure_id → failures[].failure_id → step_number` 解析得到，不取最早的 failure——73 条中有 19 条存在更早的 failure。
- 窗口连续且不跨轨迹，因此不建成员关系表：`step_index BETWEEN start_step AND end_step` 即成员谓词，有测试锁住这条等价关系。
- 未标注的轨迹不出窗口，但其全部步骤仍在 `event` 里。

不建对照窗口。数据集不提供正确性标签，14 条未标注轨迹中 3 条死于资源上限，当对照组不成立；它们按自身末尾标记记入 `terminal_state`，该字段**没有** success 取值。

### token 计数

数据集不记录 token。`approx_tokens` 是声明的代理值 `ceil(字符数 / 4)`，只用于描述规模，**不参与任何规则判定**。

## 可复现性

产物携带六个哈希，写在 `run_manifest` 表与 `bundle-manifest.json`：

| 哈希 | 覆盖 |
|---|---|
| `dataset_hash` | 四个输入文件的路径、字节数与 sha256 |
| `schema_hash` | 实测的 JSON 字段路径图 |
| `rules_hash` | 规则定义 |
| `window_hash` | 窗口切分口径 |
| `run_identity_hash` | 上述四者的合成 |
| `implementation_hash` | 产出该库的代码版本 |

另有 `content_hash`（`agentrx-content-hash-v1`）：遍历九张业务表、按长度前缀规范化 JSON 后排序取 SHA-256。`run_manifest`、`rule_definition`、`stage_metric` 三张运行记录表不进这个投影。

`source_record`、`trajectory`、`event` 的 `source_line` 进投影：它记录每条记录来自输入文件的哪一行，属于内容的一部分。

改动源码后必须重跑 `profile`，否则 `recall` 会被 `implementation_hash` guard 拦下。

## 输出

| 表 | 一行 |
|---|---|
| `trajectory` | 一条轨迹，含标注侧摘要与 `terminal_state` |
| `event` | 一个步骤，含全文、原始 JSON 与解析出的结构 |
| `failure_annotation` | 一条 `failures[]` 记录，含原始与规范化的类别和 agent |
| `window` | 一个失败前窗口 |
| `signal_hit` | 一次规则命中 |
| `source_record` | 一条原始 JSONL 行的逐字节原文 |
| `source_file` | 一个输入文件的指纹 |
| `source_stat` | 一项剖面统计 |
| `rule_definition` / `rule_availability` | 规则定义与启用状态 |
| `run_manifest` / `stage_metric` | 运行记录 |

## 全量运行结果

87 条轨迹 / 4,057 步 / 334 条 failure 标注 / 73 个窗口 / 999 次命中，运行耗时秒级。

窗口规模：magentic 44 个，中位 10.5 步；tau 29 个，中位 21 步；合计 1,348 步。

各规则命中数（括号内为落在窗口内的数量）：

| 规则 | 命中 | 窗口内 | 涉及轨迹 |
|---|---|---|---|
| `A1.annotated_failure` | 334 | 99 | 73 |
| `A2.root_cause_step` | 73 | 73 | 73 |
| `S6.ledger_in_loop` | 236 | 26 | 36 |
| `S7.ledger_no_progress` | 211 | 24 | 35 |
| `S1.repeated_step_content` | 53 | 5 | 27 |
| `S4.tool_error` | 28 | 7 | 25 |
| `S3.repeated_delegation` | 27 | 4 | 17 |
| `S5.self_correction_text` | 25 | 4 | 16 |
| `S8.user_pushback` | 8 | 5 | 7 |
| `S2.repeated_tool_call` | 4 | 1 | 4 |

`S4` 的词表初版包含裸词 `error` 和 `failed`，在写入规则文件前已去掉：magentic 的 `WebSurfer` 步是网页转储、占该 split 文本量的一半以上，裸词会大面积误命中。实测收紧后的词表命中 28 次，占 `agent_response` 步的 4.3%，其中 25 次是 `traceback (most recent call last)`。

`A1` 有 334 次命中但只有 99 次落在窗口内：根因是「第一个不可恢复的失败」，其后的失败不在失败前窗口里。

## 测试

```bash
python -m pytest tools/redundancy-mining/mining/agentrx -q
python -m ruff check tools/redundancy-mining/mining/agentrx
```

测试用临时 JSONL 构造语料，不需要真实数据集。其中包含四类边界测试：schema 不得出现冗余判定字段、`terminal_state` 枚举不得出现 success 取值、`agentrx_miner.py` 不得引入标准库以外的依赖、同一输入两次运行的 `content_hash` 必须一致。
