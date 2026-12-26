# RQ1 benchmark 回放与计分

这套脚本使用项目组 11 月 29 日交付的数据包。将 01 和 02 两个 zip 解压到同一目录，目录下应有 `indexes/`、`records/`、`intent/`、`research/`。03 是来源记录，04 是本轮 PPT 与统计表。

## 复算八批意图漂移

在本仓库根目录运行，以下为 PowerShell 示例。

```powershell
$env:RQ1_DATA = 'D:/rq1-data'
python tools/rq1/benchmark/score_e.py
```

脚本读取八批的标签、结构回放、已发请求和返回结果，写出 `intent/score.json`、`intent/E-detail.tsv` 和 `intent/sample-fp.tsv`。原始八批为 1,014 个正例、324 个检出、690 个漏报。400 个抽样负例中 399 个进入误报率分母，误报 30 个。复算仅需 Python 标准库。PPT 第 25 页的合计仅覆盖已计分的五个冗余和两个低效小类。

## 查意图漂移的具体行为

按 `E-detail.tsv` 中的 batch、trace、unit 找对应项。每批的 `indexes/<batch>.json` 提供事件、调用和元数据文件的位置及字节偏移。已有请求在 `intent/requests/<batch>/`，实际发送清单和答案在 `intent/send-list.jsonl`、`intent/results.jsonl`。模型请求沿用提交 `9747194f` 的语义逻辑；工作树中的判定代码供后续修改。需要严格复现原提示词时，可用普通 Git 工作树选定该提交。

```powershell
git worktree add --detach ../rq1-intent-original 9747194f
$env:RQ1_CODE = (Resolve-Path ../rq1-intent-original).Path
$batch = 'b1'
$trace = 'gh-entire-harshkolte01__AgentForge-01a126cb-551d-79a3-a241-6a27bd9a06e1'
python tools/rq1/benchmark/build_trace.py $trace --batch $batch --index "$env:RQ1_DATA/indexes/$batch.json" --no-facts
```

针对正例建请求时，按原批次附加 `--epos-units` 参数，超大轨迹可用 `build_units.py` 指定单位。已有请求默认跳过；做修复实验时先复制对应材料到实验目录，再对选定 trace 使用 `--force`。原 pilot 批直接复用了上一轮请求，复算该批直接读取交付的请求与答案。重建模型请求需安装项目依赖（包括 httpx）。已有答案缓存可离线复用；发送新请求时通过环境变量 `DEEPSEEK_API_KEY` 提供自己的凭据，`send.py --list ... --out ...` 支持单独记录新答案。

## 结构与低效

`run_structure.py` 以 `--code`、`--out`、可选的 `--traces` 接受源码目录、输出目录和 trace 名单；`ONESHOT_INDEX` 可指定分批索引。结构判定用 `score.py <labels.tsv> <runs>`；低效用 `score_ineff.py <labels.tsv> <hits.tsv>`。当前默认源码包含 PPT 两个低效小类用到的 F.6 分支版本。`variants/` 中两份补丁是独立实验结果：在本提交的单独工作树中用 `git apply` 任选一份，分别复现八批恢复标签后的 attr168 或国产第三轮的代码。低效新合并版及国产第四轮仍在本机验收。

