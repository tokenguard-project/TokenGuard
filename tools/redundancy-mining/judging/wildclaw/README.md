# WildClaw 阶段二：开放发现判官（judging/wildclaw）

用阶段一冻结的 30 个 WildClawBench 文本轨迹包做开放发现、机制归并、旧类型对照、难负例挑战和代表例前缀重判。研究协议见 [protocol.md](./protocol.md)；上位计划见 [阶段二实现计划](../../../../docs/plans/current/冗余类型扩充-阶段2-实现计划.md)。

## 文件

| 文件 | 职责 |
|---|---|
| `protocol.md` | 工作定义、五类作业模板、输出契约、构造边界样例、通道与预算。全文 SHA-256 = `protocol_hash` |
| `evidence.py` | allowlist／哈希核验、文本请求构造、引文核验、前缀裁剪、上下文预检（任务 2） |
| `run.py` | 单通道调用、响应校验、有限重试、断点续跑、预算记录（任务 3） |
| `collect.py` | 结果去重、审查作业生成、前缀作业生成、最终清单（任务 4） |
| `test_*.py` | 无网络单测，使用 fake transport |

## 环境

- Python：本机 `python` 是 Windows Store 别名（退出码 49、无输出），一律用 `py`（3.14.0）。pytest 9.0.3。
- 密钥：只从环境变量 `DEEPSEEK_API_KEY` 读取。不要把密钥写进配置文件、请求或日志。
- 通道实测（2026-09-17）：`https://api.deepseek.com/v1/chat/completions`，请求 `model=deepseek-flash`，响应 `model=deepseek-flash`；余额查询可用；104K token 的完整包请求被接受；实测 2.76–3.14 字符/token。zcode/GLM agent 通道不用于任何作业（无法保证前缀隔离）。

## 目录约定

```powershell
$phase1Data = 'D:/work/auto_promotion/token_reduce/.claude/worktrees/redundancy-phase1-plan/.tmp/redundancy-expansion/wildclaw-phase1'
$phase2Data = Join-Path (Get-Location) '.tmp/redundancy-expansion/wildclaw-phase2'
$judgeDir   = 'tools/redundancy-mining/judging/wildclaw'
```

- `$phase1Data` 只读。不要在其中运行会写入包的 `packet.py --prefix`。
- `$phase2Data` 结构：`config.json`（非秘密配置）、`jobs/<job_id>/{request.json,response-<n>.json,card.json}`、`ledger.jsonl`、`budget.json`、`review_jobs.jsonl`、`prefix_jobs.jsonl`、`candidates.jsonl`、`types.json`、`old_type_leads.jsonl`、`summary.json`。该目录在 `.tmp/` 下，不入库。

## 命令

`--config` 可省略：`run.py` 内置的默认值就是任务 0 实测的通道（DeepSeek chat completions、`deepseek-flash`、`temperature=0`、`max_tokens=65536`、上下文 1,000,000、单次超时 600 s、3 次传输尝试、1 次修复、200 次调用／10 小时预算、锚定 handoff 哈希 `bada50a6…`）。要覆盖某项，把下面的 JSON 存到 `$phase2Data/config.json` 后用 `--config` 指定；文件里**没有**密钥字段，密钥只从 `api_key_env` 指定的环境变量读取。

```json
{
  "channel": "deepseek-chat-completions",
  "base_url": "https://api.deepseek.com",
  "model": "deepseek-flash",
  "api_key_env": "DEEPSEEK_API_KEY",
  "temperature": 0,
  "max_tokens": 65536,
  "context_limit_tokens": 1000000,
  "chars_per_token": 2.5,
  "timeout_s": 600,
  "transport_attempts": 3,
  "repair_attempts": 1,
  "max_calls": 200,
  "max_hours": 10,
  "expected_handoff_sha256": "bada50a6bf248fb02cabfa376959344cfd56a2bd494dc3c60a8219863d377988"
}
```

```powershell
# 0. 阶段一包只读校验（预期 10 项全部通过、OK）
py tools/redundancy-mining/mining/wildclaw/packet.py --data $phase1Data --verify

# 预检：构造请求、估算 token、打印 job_id，不调用远端、不写文件
py "$judgeDir/run.py" --data $phase1Data --out $phase2Data --mode discover --limit-tasks 3 --dry-run

# 1. 校准：按 task_id 排序前 3 个任务 × 2 运行
py "$judgeDir/run.py" --data $phase1Data --out $phase2Data --mode discover --limit-tasks 3

# 2. 全量 30 运行发现；--resume 只补缺项，预算从 budget.json 延续
py "$judgeDir/run.py" --data $phase1Data --out $phase2Data --mode discover --resume

# 3. 生成 compare/challenge 审查作业并执行（collect.py 见任务 4）
py "$judgeDir/collect.py" --data $phase1Data --out $phase2Data --prepare-review
py "$judgeDir/run.py" --data $phase1Data --out $phase2Data --jobs "$phase2Data/review_jobs.jsonl" --resume

# 4. 生成代表例前缀作业并执行
py "$judgeDir/collect.py" --data $phase1Data --out $phase2Data --prepare-prefix
py "$judgeDir/run.py" --data $phase1Data --out $phase2Data --jobs "$phase2Data/prefix_jobs.jsonl" --resume

# 5. 最终清单
py "$judgeDir/collect.py" --data $phase1Data --out $phase2Data --finalize

# 离线测试（与阶段一 mining/wildclaw 的测试分开运行：两边都有 evidence.py 之类的同名模块）
py -m pytest "$judgeDir" -q
py -m pytest tools/redundancy-mining/mining/wildclaw -q
```

`--jobs FILE` 是 JSONL，每行一个作业规格：

```json
{"kind": "compare", "group_id": null, "input": {"CANDIDATES": "...", "TAXONOMY": "...", "DUPLICATE_HINTS": "...", "candidate_ids": ["<job_id>-c1"]}}
{"kind": "challenge", "group_id": "g1", "input": {"MECHANISM": "...", "INSTANCES": "...", "candidate_ids": ["..."], "pool_run_ids": ["<run_id>", "..."]}}
{"kind": "prefix", "run_id": "<run_id>", "cutoff_sequence": 17, "type_id": "T1", "input": {"TYPE_CRITERIA": "..."}}
```

`run.py` 只发送 `model / temperature / max_tokens / response_format / messages`，没有 `tools`，也没有历史会话；每个作业都是全新上下文。

## 每个作业的落盘

`jobs/<job_id>/request.json`（调用前写入，含完整请求体与 `input_hash`）→ `response-<n>.json`（每次成功返回的原始响应）／`failure-<n>.json`（每次传输失败）→ `card.json`（只有结构、引用、成员归属、前缀边界全部通过才写）。`ledger.jsonl` 每个阶段（initial／repair）一行，状态为 `valid / invalid / transport_error / truncated / context_overflow / budget_exhausted`（`truncated` = 三次尝试都被 `finish_reason=length` 截断，不计为"无候选"），附实际 `model_identity`、usage、错误清单和"远端不保证恰好一次"的计费说明。

## 续跑

- `job_id` 由作业种类、输入 hash、`protocol_hash` 和模型配置决定；协议或配置改动会生成新作业，旧结果不复用。
- `--resume` 跳过已有 `card.json` 且 ledger 记 `valid` 的作业，只补缺项；失败与重试记录保留。
- 预算（调用次数、累计时长）在 `budget.json` 累计，续跑不重置；触顶即停并打印剩余作业。
- 通道故障、`context_overflow`、`truncated`、`budget_exhausted` 都写进 ledger，不计为"无候选"。

## 2026-09-18 实测运行记录

- 校准 v1（6 运行）：2 次输出截断——`deepseek-flash` 默认输出 `reasoning_content`，16384 的 `max_tokens` 被思考耗尽、正文为空；repair 如实拒绝编造候选。据此修订协议（`max_tokens=65536`、截断记 `truncated` 可重试、三次截断不得记无候选）并重跑全部校准（提交 `4fecaf384`、`b819c25eb`）。v1 产物存档于 `.tmp/redundancy-expansion/wildclaw-phase2-calib-v1-truncated/`（不入库）。
- 校准 v2 通过后冻结协议（哈希 `005a2b9c…`），`--resume` 跑完 30 运行 discover：30/30 有效（8 个语义性零候选；2 个运行首轮修复失败后经 resume 新调用通过），compare 1、challenge 2（均 narrow）、prefix 3（g7 cutoff=50 yes；g8 cutoff=10 no 后换证据路径补代表例 cutoff=98 yes）。
- 全批共 49 次远端调用、0.71 小时（上限 200 次/10 小时）。结果与限制见 [阶段二结果报告](../../../../docs/empirical-study/dataset/observations/wildclaw-phase2-results.md)；候选规格见 [冗余类型扩充-阶段2-候选规格](../../../../docs/empirical-study/taxonomy/冗余类型扩充-阶段2-候选规格.md)。
