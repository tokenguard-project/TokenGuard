#!/usr/bin/env bash
# 判定驱动：反复派发 opencode，直到所有窗口都判完或不再有进展。
#
# 为什么需要这个循环：opencode agent 会**提前收工**——读几个窗口就退出，
# 且 wrapper 仍写 DONE(rc=0)，没有任何报错。实测一轮 12 批里有 5 批
# 只处理了 0–3 个窗口就"完成"了。
#
# 判定是逐个窗口增量落盘的，所以重派完全幂等：每轮重新计算「还没判的」
# 再分批，已判的自动跳过。
#
# 用法: bash scripts/run_judging.sh [最大轮次] [每轮批数]
#
# 注意：任务书 docs/research/empirical-study/archive/tasks/opencode-判定任务书.md 已于
# 2026-08-30 随仓库重构移出；opencode 派发流程亦已停用（2026-08-23）。
# 如需重跑先从 git 历史恢复任务书（commit d207e6bc~1 可取）。

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY=/Volumes/ExtendHD/Environment/miniconda3/miniconda3/envs/Tools/bin/python
TASKS=/Volumes/ExtendHD/Environment/agent-orch/tasks
DISPATCH=/Volumes/ExtendHD/Environment/agent-orch/bin/dispatch.sh

MAX_ROUNDS="${1:-8}"
NBATCH="${2:-12}"
MAX_AGENTS="${3:-16}"       # 同时在跑的 opencode 主进程上限，见下面的限流说明

for round in $(seq 1 "$MAX_ROUNDS"); do
  remain=$("$PY" - "$round" "$NBATCH" <<'PY'
import json, os, glob, random, sys
round_no, nbatch = int(sys.argv[1]), int(sys.argv[2])
# 只有**未作废**目录里的判定才算已判。
# `data/judgments-v1-作废/` 那 413 份是整批错判（把责任归属当成了冗余判定
# 的前置关卡，406 份判「无冗余」），必须重判 —— 早先这里用了不带过滤的
# glob，把其中 315 个窗口当成已完成跳过了。
done = {os.path.basename(p)[:-5]
        for p in glob.glob("data/judgments*/**/*.json", recursive=True)
        if "作废" not in p}
metas = [m for m in json.load(open("data/windows/_index.json"))
         if m["window_id"] not in done]
print(len(metas), file=sys.stderr)
if not metas:
    sys.exit(0)
# 装桶按长度降序做贪心负载均衡，但**桶内必须重新随机打散**。
#
# 只降序不打散会引入系统性偏倚：agent 按清单顺序处理且普遍提前收工，
# 结果判掉的全是长窗口。实测第一轮已判 368 个中位 11537 字符 / 截断率 39%，
# 未判 632 个中位 4200 / 截断率 16%——阳性率和类型频次因此只代表长会话。
rng = random.Random(20260806)                 # 固定种子，漏斗可复现
metas.sort(key=lambda m: -m["digest_chars"])
buckets = [[] for _ in range(nbatch)]; loads = [0]*nbatch
for m in metas:
    i = loads.index(min(loads)); buckets[i].append(m["window_id"])
    loads[i] += m["digest_chars"]
for b in buckets:
    rng.shuffle(b)
book = open("../../docs/research/empirical-study/archive/tasks/opencode-判定任务书.md", encoding="utf-8").read()
root = os.path.abspath(".")
tasks = "/Volumes/ExtendHD/Environment/agent-orch/tasks"
names = []
for i, b in enumerate(buckets, 1):
    if not b: continue
    tag = f"r{round_no}b{i:02d}"; names.append(tag)
    open(f"data/batches/{tag}.txt", "w").write("\n".join(b))
    open(f"{tasks}/TASK-rj-{tag}.md", "w", encoding="utf-8").write(f"""# TASK-rj-{tag}

清单：`{root}/data/batches/{tag}.txt`（**{len(b)} 个**窗口 id）
窗口文件：`{root}/data/windows/<window_id>.md`（中位 111 行，**一次 Read 读完，不要分页**）
输出目录：`{root}/data/judgments/{tag}/`（先 mkdir -p）

**必须处理完清单里的每一个窗口**，逐个读、逐个判、写 `<window_id>.json`。
处理完一个立刻写一个。**不要只做前几个就结束**——上一轮有 agent 读了 3 个
窗口就收工，导致整批白跑。做完后核对：输出目录的文件数应等于清单行数。

## 约束
- 工作根目录 `{root}`，**只写 `data/judgments/{tag}/`**
- 临时文件写自己的输出目录，**不要写 `/tmp`**（无权限，会中断）
- 不需要联网；**绝不打印或写入 `HF_TOKEN`**

---

{book}
""")
print(" ".join(names))
PY
) || true
  left=$(ls data/windows/*.md 2>/dev/null | wc -l | tr -d ' ')
  judged=$(find data/judgments* -name '*.json' 2>/dev/null \
           | grep -v 作废 | wc -l | tr -d ' ')
  echo "[轮 $round] 已判 $judged / $left"
  [ -z "$remain" ] && { echo "全部判完"; break; }

  # 派新一轮之前先限流。
  #
  # 收尾判据是「本轮全部收工」，但总有一两个 agent 卡着不退，于是下一轮照派，
  # 上一轮的残留就一直累积——实测跑到第 4 轮时 65 个 opencode 主进程同时在跑，
  # 机器 load average 冲到 1010。既然一个进程都不杀，就必须在**入口**限流。
  waited=0
  while [ "$(pgrep -f 'opencode run' 2>/dev/null | wc -l | tr -d ' ')" \
          -ge "$MAX_AGENTS" ] && [ "$waited" -lt 60 ]; do
    [ "$waited" = 0 ] && echo "  在跑的 agent 已达 $MAX_AGENTS 个上限，等待腾出名额"
    sleep 30
    waited=$((waited + 1))
  done

  for tag in $remain; do
    mkdir -p "data/judgments/$tag"
    nohup "$DISPATCH" "TASK-rj-$tag" opencode volcano/glm-5.2 execute "$ROOT" \
      >/dev/null 2>&1 </dev/null &
  done

  # 等这一轮跑完。这里**一个进程都不许杀**，两次教训都栽在这上面：
  #
  #   1. 最早用 `pgrep -fc opencode < 3` + `pkill -f opencode` 收尾，
  #      把还在干活的 agent 全杀了，丢掉几百个窗口。
  #   2. 改成「记住 dispatch.sh 的 $! 、只杀自己派的」也不行 ——
  #      dispatch.sh 是**异步**的，$! 几秒就退出，于是判定「本轮结束」
  #      立刻成立，紧跟着的 pkill -P 把刚起来的 opencode 掐死在
  #      第三份判定上。PID 在这里不携带任何信息。
  #
  # 唯一可靠的信号是**磁盘上的输出文件数**，以及 opencode 是否还在跑。
  # agent 提前收工是常态，剩下的窗口下一轮重新计算重派，判定逐个落盘
  # 所以完全幂等，让它自然收尾即可。
  quiet=0
  for i in $(seq 1 180); do
    sleep 20
    alldone=1
    for tag in $remain; do
      want=$(wc -l < "data/batches/$tag.txt" | tr -d ' ')
      have=$(ls "data/judgments/$tag"/*.json 2>/dev/null | wc -l | tr -d ' ')
      [ "$have" -ge "$want" ] || alldone=0
    done
    [ "$alldone" = 1 ] && { echo "  轮 $round 全部批次达标"; break; }

    # 头 2 分钟不算数，opencode 启动本身要时间
    if [ "$i" -gt 6 ] && [ "$(pgrep -fc opencode 2>/dev/null || echo 0)" -eq 0 ]; then
      quiet=$((quiet + 1))
      [ "$quiet" -ge 2 ] && { echo "  轮 $round agent 已全部收工"; break; }
    else
      quiet=0
    fi
  done
done

echo "=== 最终 ==="
find data/judgments* -name '*.json' | wc -l
