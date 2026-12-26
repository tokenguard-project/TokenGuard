# SWE-chat 疑似冗余片段召回脚本

从 SWE-chat 数据集召回「疑似冗余行为」候选片段，落成 SQLite，供人工开放编码使用。

**只做召回，不做冗余判定。** 输出 schema 中没有 `is_redundant`、`redundancy_type`、置信度或人工标签字段，有测试守着这条边界。规则回答「此处发生了 X」，不回答「这算不算冗余」。

**不调用大模型，不复用产品侧的图建模、Intent 检测、循环检测或冗余检测代码**——否则构成用算法证明算法的循环论证。

## 文件

| 文件 | |
|---|---|
| `swe_chat_miner.py` | 全部实现，单文件，只依赖标准库 + duckdb |
| `rules.v1.json` | 15 条规则定义 |
| `test_swe_chat_miner.py` | 182 个测试 |

## 数据获取

**语料与产出库都不入 Git。** 压缩包曾以 `SWE-chat-1k.tar.xz`（59 MB）跟踪在本目录，已移除——它在仓库里没有任何引用方，而解包后的权威副本本就在外置盘上。可复现性由下面的指纹承载，不由 blob 承载。

| | 路径 / 值 |
|---|---|
| 召回产出库 | `/Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite`（601 MB） |
| 该库 SHA-256 | `df5b5396b9bfba34852c7edd9b10d1b2e6022e9ac438307b1e2f8e8801912b42` |
| 抽样清单 | 同目录 `sample-manifest.json`，来源说明见同目录 `README.md` |
| 已移除压缩包的 SHA-256 | `a1f1c4a79bbef147c2950cd8c397d56a29618e40bbc88e4b908bd5cbb4df2c2f`（如需从 git 历史取回：`git show 83387ab^:tools/redundancy-mining/mining/swe-chat/SWE-chat-1k.tar.xz > out.tar.xz`） |

上游语料为 HuggingFace 上的 SWE-chat 数据集；凭据一律从 `HF_TOKEN` 环境变量读取，**不得写入仓库任何文件**。

校验：

```bash
shasum -a 256 /Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite
```

库本身的身份不看文件哈希而看 `content_hash` 与七个哈希（见下方「可复现性」）——文件哈希只用来确认这一份拷贝没有损坏。

## 依赖

```bash
pip install -e "src/app/backend[research]"     # duckdb>=1.1,<2 + pytz
```

`pytz` 是必需的：数据集有 6 列是 `TIMESTAMP WITH TIME ZONE`，DuckDB 把行物化成 Python 对象时要用它。

## 运行

```bash
python swe_chat_miner.py run --dataset-dir <SWE-chat 目录> --out <输出目录>
```

`run` 依次执行三个阶段：

| 阶段 | 产出 |
|---|---|
| `profile` | `profile.json` — 列类型、空值率、重复率、词表计数、产物覆盖率 |
| `recall` | `candidates.sqlite` + `bundle-manifest.json` |
| `verify` | 重算 `content_hash` 与行数，比对 manifest |

也可单独调用 `profile` / `recall` / `verify`，以及：

```bash
python swe_chat_miner.py pilot --dataset-dir <...> --out <...> --sessions 200
python swe_chat_miner.py show  --bundle-dir <...> --window-id <id>
```

中断后加 `--resume` 续跑（`recall` 与 `run` 支持）。续跑前校验七个哈希，任一不符即拒绝执行，不会把两次运行的结果混在一起。

运行期 DuckDB 固定 `memory_limit=2GiB`、`threads=1`。这是脚本自定的约束，不是机器限制，目的是让管道在小机器上可复现。

## 召回方法

### 事件

以 `conversations` 的行为基础构造事件。正文存全文不截断，保留 `source_json`（原始行）与 transcript 指针。parquet 缺失、transcript 中存在的事件（主要是 thinking）按时间戳插入，以 `content_source='transcript'` 标记。

### 信号

15 条规则，`R7` 默认禁用。每条规则匹配一个字段，命中写入 `signal_hit`。

| 规则 | 判据 | `signal_origin` |
|---|---|---|
| `R1.correction` / `.rejection` / `.failure_report` | `prompt_pushback` 取对应值 | `dataset_llm_annotation` |
| `R1.unknown_nonempty` | `prompt_pushback` 非空且不属于分类器定义的 4 类 | `dataset_llm_annotation` |
| `R2.user_prompt_text` | 用户消息正文匹配返工词表 | `independent_script` |
| `R3.interrupt_user` / `.interrupt_user_for_tool_use` | 正文为对应中断字面量 | `independent_script` |
| `R3.queue_user_prompt_discarded` | `queue_op_subtype = user_prompt_discarded` | `independent_script` |
| `R4.self_correction` | assistant 正文匹配自述返工词表 | `independent_script` |
| `R5.tool_error` | tool_result 正文为错误 | `independent_script` |
| `R5.rollback_command` | 命令匹配回滚模式 | `independent_script` |
| `R5.repeated_normalized_command` | 相邻重复的同一条归一化命令 | `independent_script` |
| `R6.agent_change_overwritten` | agent 写过的文件，提交版本归因为 `human_only` | `artifact` |
| `R6.agent_change_uncommitted` | agent 写过的文件，会话可达的全部 commit 归因中均未出现 | `artifact` |
| `R7.cross_session_evidence` | 禁用：`disabled_insufficient_abandonment_evidence` | — |

R6 在**会话层**判定：先汇总该会话可达的全部 commit 的 `file_attribution`，再对每个 agent 写过的文件路径下结论。逐 commit 判定会得出错误结果，因为一条 commit 的归因只覆盖它自己动过的文件。

`signal_origin` 三分是为了让「不依赖数据集 LLM 标注」的召回量可以单独统计。

### 候选窗口

以信号命中为终点，向前找最近的任务边界为起点。

- 任务边界 = `role='user'` 且 `turn_type='user_prompt'` 的事件。
- 起点取信号**严格之前**最近的边界；不存在则退到会话开头，标 `boundary_status='boundary_fallback'`。
- 同一会话内相交或相接的区间合并为一个窗口。
- 窗口不跨会话。

`user_prompt_delivered` 默认不作为任务边界（实测为队列记账，非任务边界）。

### 对照窗口

来自**未命中任何启用规则**、且代码存活率 ≥ 同 agent Q75 阈值的会话。一个会话要么出候选、要么出对照。

存活率 = `agent_lines / (agent_lines + human_modified + human_removed)`。

锚点为「每条合格用户消息所**开启**的那个任务的最后一条事件」，窗口切分复用与候选完全相同的代码路径。合格用户消息指正文非空、非续写、`prompt_pushback` 为空或 `non_pushback`。

### 配对

候选按 `window_id` 排序后贪心配对，先试 `repo_and_agent`，退到 `agent`，不跨 agent。同一对照不复用；同层级内取 `size_distance` 最小者，并列按规范化哈希决定。配不上的候选保留为未配对。

**抽取阶段多抽全留**：未配对的对照窗口同样入库，更换配对口径无需重新扫描语料。

## 可复现性

产物携带七个哈希，写在 `run_manifest` 表与 `bundle-manifest.json`：

| 哈希 | 覆盖 |
|---|---|
| `dataset_hash` | 输入语料文件指纹 |
| `rules_hash` | 规则定义 |
| `schema_hash` | 输入表结构 |
| `window_hash` | 窗口切分口径 |
| `matching_hash` | 对照配对口径 |
| `run_identity_hash` | 上述五者的合成 |
| `implementation_hash` | 产出该库的代码版本 |

另有 `content_hash`（`content-hash-v1`）：遍历七张业务表、按长度前缀规范化 JSON 后取 SHA-256。`recall_checkpoint` 与 `resume_state` 两张续跑用的表**不进**这个投影——跑了几次才跑完不应改变产物身份。

改动源码后必须重跑 `profile`，否则 `recall` 会被 `implementation_hash` guard 拦下。

## 输出

| 表 | 一行 |
|---|---|
| `window` | 一个窗口，`window_kind` 为 `candidate` 或 `control` |
| `event` | 一个事件，含全文与原始 `source_json` |
| `window_event` / `window_signal` | 窗口与事件/命中的关系 |
| `signal_hit` | 一次规则命中 |
| `control_match` | 一对候选–对照，含两侧规模与 `size_distance` |
| `source_record` | 被召回会话可达的原始行全文，覆盖 5 张非对话表 |
| `rule_definition` / `rule_availability` | 规则定义与启用状态 |
| `source_schema` / `source_stat` / `source_file` | 输入剖面与文件指纹 |
| `run_manifest` / `stage_metric` / `pipeline_error` | 运行记录 |
| `recall_checkpoint` / `resume_state` | 续跑状态 |

## 测试

```bash
python -m pytest tools/redundancy-mining/mining/swe-chat -q
python -m ruff check tools/redundancy-mining/mining/swe-chat
```

测试用临时 parquet 构造语料，不需要真实数据集。其中包含三类边界测试：schema 不得出现冗余判定字段、`swe_chat_miner.py` 不得引入 duckdb 以外的第三方依赖、断点续跑的 `content_hash` 必须与一次跑完完全一致。
