#!/usr/bin/env bash
# 开放编码轮的驱动：只对**判为有冗余**的窗口跑，让 agent 用自己的话
# 描述浪费在哪，全程不给类型清单。
#
# 与 run_judging.sh 的差别只有三处——窗口来源（仅阳性）、任务书、输出目录。
# 没有把两者合并成一个参数化脚本，是因为 run_judging.sh 正在长跑，
# 改动一个正在被 bash 边读边执行的文件会让它从错误的偏移继续读。
#
# 其余机制完全照搬那边的教训：
#   · 桶内固定种子随机打散（防长度偏倚）
#   · 一个进程都不杀，靠输出文件数判完成
#   · 派新轮之前在入口限流（防 load 冲到 1010）
#
# 用法: bash scripts/run_opencoding.sh [最大轮次] [每轮批数] [并发上限]
#
# 注意：任务书 docs/research/empirical-study/archive/tasks/opencode-开放编码任务书.md 已于
# 2026-08-30 随仓库重构移出；opencode 派发流程亦已停用（2026-08-23）。
# 如需重跑先从 git 历史恢复任务书（commit d207e6bc~1 可取）。

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY=/Volumes/ExtendHD/Environment/miniconda3/miniconda3/envs/Tools/bin/python
TASKS=/Volumes/ExtendHD/Environment/agent-orch/tasks
DISPATCH=/Volumes/ExtendHD/Environment/agent-orch/bin/dispatch.sh

MAX_ROUNDS="${1:-10}"
NBATCH="${2:-8}"
MAX_AGENTS="${3:-16}"

mkdir -p data/opencoding data/batches

for round in $(seq 1 "$MAX_ROUNDS"); do
  remain=$("$PY" - "$round" "$NBATCH" <<'PY'
import json, os, glob, random, sys
round_no, nbatch = int(sys.argv[1]), int(sys.argv[2])

# 只取判为「有冗余」的窗口 —— 开放编码是要描述浪费长什么样，
# 判为无冗余的窗口没有可描述的对象
positive = set()
for p in glob.glob("data/judgments*/**/*.json", recursive=True):
    if "作废" in p:
        continue
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    if d.get("有无冗余") == "有":
        positive.add(os.path.basename(p)[:-5])

done = {os.path.basename(p)[:-5]
        for p in glob.glob("data/opencoding/**/*.json", recursive=True)}
metas = [m for m in json.load(open("data/windows/_index.json"))
         if m["window_id"] in positive and m["window_id"] not in done]
print(f"阳性 {len(positive)}，待编码 {len(metas)}", file=sys.stderr)
if not metas:
    sys.exit(0)

rng = random.Random(20260806)
metas.sort(key=lambda m: -m["digest_chars"])
buckets = [[] for _ in range(nbatch)]; loads = [0]*nbatch
for m in metas:
    i = loads.index(min(loads)); buckets[i].append(m["window_id"])
    loads[i] += m["digest_chars"]
for b in buckets:
    rng.shuffle(b)

book = open("../../docs/research/empirical-study/archive/tasks/opencode-开放编码任务书.md", encoding="utf-8").read()
root = os.path.abspath(".")
tasks = "/Volumes/ExtendHD/Environment/agent-orch/tasks"
names = []
for i, b in enumerate(buckets, 1):
    if not b: continue
    tag = f"oc{round_no}b{i:02d}"; names.append(tag)
    open(f"data/batches/{tag}.txt", "w").write("\n".join(b))
    open(f"{tasks}/TASK-oc-{tag}.md", "w", encoding="utf-8").write(f"""# TASK-oc-{tag}

清单：`{root}/data/batches/{tag}.txt`（**{len(b)} 个**窗口 id）
窗口文件：`{root}/data/windows/<window_id>.md`（**一次 Read 读完，不要分页**）
输出目录：`{root}/data/opencoding/{tag}/`（先 mkdir -p）

**必须处理完清单里的每一个窗口**，逐个读、逐个写 `<window_id>.json`。
处理完一个立刻写一个。做完后核对：输出目录的文件数应等于清单行数。

## 约束
- 工作根目录 `{root}`，**只写 `data/opencoding/{tag}/`**
- 临时文件写自己的输出目录，**不要写 `/tmp`**（无权限，会中断）
- 不需要联网；**绝不打印或写入 `HF_TOKEN`**

---

{book}
""")
print(" ".join(names))
PY
) || true
  coded=$(find data/opencoding -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
  echo "[轮 $round] 已编码 $coded"
  [ -z "$remain" ] && { echo "全部完成"; break; }

  waited=0
  while [ "$(pgrep -f 'opencode run' 2>/dev/null | wc -l | tr -d ' ')" \
          -ge "$MAX_AGENTS" ] && [ "$waited" -lt 60 ]; do
    [ "$waited" = 0 ] && echo "  已达 $MAX_AGENTS 个并发上限，等待腾出名额"
    sleep 30
    waited=$((waited + 1))
  done

  for tag in $remain; do
    mkdir -p "data/opencoding/$tag"
    nohup "$DISPATCH" "TASK-oc-$tag" opencode volcano/glm-5.2 execute "$ROOT" \
      >/dev/null 2>&1 </dev/null &
  done

  quiet=0
  for i in $(seq 1 180); do
    sleep 20
    alldone=1
    for tag in $remain; do
      want=$(wc -l < "data/batches/$tag.txt" | tr -d ' ')
      have=$(ls "data/opencoding/$tag"/*.json 2>/dev/null | wc -l | tr -d ' ')
      [ "$have" -ge "$want" ] || alldone=0
    done
    [ "$alldone" = 1 ] && { echo "  轮 $round 全部批次达标"; break; }
    if [ "$i" -gt 6 ] && [ "$(pgrep -fc opencode 2>/dev/null || echo 0)" -eq 0 ]; then
      quiet=$((quiet + 1))
      [ "$quiet" -ge 2 ] && { echo "  轮 $round agent 已全部收工"; break; }
    else
      quiet=0
    fi
  done
done

echo "=== 最终 ==="
find data/opencoding -name '*.json' | wc -l
