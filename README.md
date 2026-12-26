# TokenGuard (`W1-MATURE-V30`)

TokenGuard 是面向 **Claude Code**、**Codex（CLI 与 Desktop 桌面客户端 / IDE 扩展）** 和 **DSH** 的本地静默省 Token 插件。它在后台无界面运行，通过多轮对话轻量引导、防大块倾倒护栏与确定性冗余拦截降低无谓消耗，同时保持非破坏性（不折叠或截断工具输出，不阻断正常任务完成）。内置默认 DeepSeek Key，开箱即用，无需手工配置（也可通过 `DEEPSEEK_API_KEY` 替换为自有 Key）。

前置依赖仅需 **Python 3.11+**。后台异常或超时默认 fail-open 自动放行，所有宿主机配置写入前均先备份，并支持一键无损还原。

---

## 30 秒快速安装（两种方式任选）

### 方式 A：一条命令安装（推荐）

安装脚本会自动完成本地安装、写入宿主机 Hook、为 Codex 开启 Hook 信任、启动静默后台守护进程并运行 `tokenguard doctor` 自检。

macOS / Linux：

```bash
./install.sh
```

Windows PowerShell：

```powershell
.\install.ps1
```

常用可选参数（`install.sh` 与 `install.ps1` 均支持）：

| 参数 | 作用 |
| :--- | :--- |
| `--hosts claude,codex,dsh` | 指定目标宿主（省略时自动检测已安装宿主，均未检测到则安装全部 3 个） |
| `--no-trust-codex-hooks` | 关闭自动写入 Codex Hook 信任条目（默认开启 `--trust-codex-hooks`） |
| `--python <exe>` | 指定 Python 3.11+ 解释器路径 |
| `--state-dir <dir>` | 指定状态与日志目录（默认 `~/.tokenguard`） |
| `--dry-run` | 仅打印将要执行的命令，不写入磁盘 |
| `--uninstall` | 停止后台进程并无损移除已安装的宿主机 Hook |

### 方式 B：手动 pip 与 CLI 安装

在仓库根目录或解压后的三方评测包根目录执行：

```bash
pip install -e .
tokenguard install --hosts claude,codex,dsh --trust-codex-hooks --start
tokenguard doctor
```

若终端尚未将 `tokenguard` 加入 `PATH`，可直接用 `python -m src.harness.user_plugin.cli` 替代 `tokenguard`。

---

## 三宿主支持与核心机制（`W1-MATURE-V30`）

安装器对所有宿主机配置均采用增量写入，修改前自动备份，并在 `~/.tokenguard/install_manifest.json` 中记录每条 Hook 的归属边界，卸载时仅清理 TokenGuard 自身写入的条目，不覆盖或误删用户原有的 Hook。

| 宿主 | 配置写入位置 | 注册事件与特性 |
| :--- | :--- | :--- |
| **Claude Code** | `~/.claude/settings.json` | 注册全部 10 类 Hook 事件（含 `SubagentStart` / `SubagentStop` / `TeammateIdle` / `TaskCompleted`），支持子 Agent 治理与跨子 Agent 用量汇总。 |
| **Codex（CLI / Desktop / IDE 扩展）** | `~/.codex/config.toml`、`~/.codex/hooks.json` | 注册 Codex 6 类 Hook 事件（含 `SessionStart`，无无关事件泄漏）；CLI 与 **Codex Desktop 桌面客户端** 共用同一套 `~/.codex/` 配置。 |
| **DSH** | DSH 插件配置目录（指向 `src/harness/dsh_plugin/`） | 通过本地 IPC 连接守护进程，支持递归子会话用量汇总与确定性约束检查。 |

默认策略 **`W1-MATURE-V30`** 兼顾高节省率与零误伤：

1. **零工具输出折叠**：严格不改写、不截断任何工具返回内容，完整保留宿主上下文保真度。
2. **多轮非破坏性引导与一次性防倾倒护栏**：首轮注入只读安全的精简执行提示，第 2 轮起自动切换为短增量提示，`PostCompact` 压缩后自动重锚；对 Codex 大块倾倒（无界 `git diff`、单条命令连读 3+ 整文件、第 2 轮起全仓重扫及无参数全量 `pytest`）提供单次可重试护栏（每轮最多 2 次，再次重试直接放行）。
3. **四类确定性拦截与多轮约束解除**：仅对具备磁盘校验或确定性证据的 `B.1`（无变化写入）、`C.1`（失败命令原样重试）、`C.2`（已证不可行路径）及 `E.2`（显式用户禁令，支持单次重试放行与多轮“先只读、后要求修改”自动解禁）执行前置拦截，`A.1` 重复读默认保持 `OBSERVE_ONLY`。

关于 **Codex CLI 与 Codex Desktop 桌面客户端** 的两点说明：

1. **Hook 信任**：一键安装脚本默认附带 `--trust-codex-hooks`，自动在 `~/.codex/config.toml` 中写入信任条目；若使用 `--no-trust-codex-hooks`，首次运行前可在 Codex CLI 中执行 `/hooks`，或在 Codex Desktop 的 **Settings -> Hooks** 中手动确认。
2. **首次生效与非交互调用**：**Codex Desktop 首次安装后重启客户端或新开会话即可生效。** 在脚本中运行非交互 `codex exec` 且未持久化 Hook 信任时，可附带 `--dangerously-bypass-hook-trust`。

---

## 无 UI 静默运行与节省日志查看

安装完成后，正常使用 Claude Code、Codex 或 DSH 即可。后台守护进程无桌面弹窗、不向终端打印干扰输出，所有实时节省与辅助模型开销均追加写入 `~/.tokenguard/savings.log` 与 `~/.tokenguard/savings.jsonl`（POSIX 默认 `0600` 权限）。`observe` 对照模式下不向 `savings.log` 写入多余记录。

| 命令 | 用途 |
| :--- | :--- |
| `tokenguard savings` | 查看累计估算节省、DeepSeek 辅助开销与净节省汇总（支持 `--host`、`--session`、`--tail`、`--json`） |
| `tokenguard savings --watch` | 实时滚动刷新节省日志，按 `Ctrl+C` 退出 |
| `tail -f ~/.tokenguard/savings.log` | 直接追踪单行脱敏审计日志（Windows 用 `Get-Content -Wait "$env:USERPROFILE\.tokenguard\savings.log"`） |
| `tokenguard status` | 查看守护进程状态、当前模式与紧凑节省统计 |
| `tokenguard status --pill` | 直接读取本地 `status.json` 快照（毫秒级，不走 IPC），输出单行状态角标 |
| `tokenguard report --session <id>` | 合并实时拦截记录与宿主原生用量日志（含子 Agent），输出单会话对账报告 |
| `tokenguard export-rq5 --out ./export` | 导出脱敏后的会话与指标数据集 |

### 在 tmux / zsh 状态栏显示静默角标（可选）

```bash
# ~/.tmux.conf
set -g status-right '#(tokenguard status --pill) | %H:%M'

# ~/.zshrc（右侧提示符）
setopt PROMPT_SUBST
RPROMPT='$(tokenguard status --pill)'
```

### `savings.log` 单行日志示例

日志仅包含时间戳、宿主、会话 ID、动作、工具名与 Token 核算，不包含源码内容与任何密钥。净节省（`net_saved`）已扣除 DeepSeek 辅助模型开销：

```text
[2026-12-26T06:55:15Z] [codex] session=sess-demo-001 BLOCK_PRE F.4 (codex_unbounded_git_diff_guard) tool=exec_command | est_saved=2560 tok | aux=0 tok | net_saved=+2560 tok ($0.0075)
[2026-12-26T06:55:42Z] [claude] session=sess-demo-002 remind turn1_concise_steering (E.1) tool=UserPromptSubmit | est_saved=0 tok | aux=0 tok | net_saved=+0 tok ($0.0000)
```

---

## 紧急暂停与一键卸载

1. **立即暂停拦截（不卸载 Hook）**：`tokenguard set-mode off` 立刻中止当前活跃会话的在线干预，全部工具调用直接放行。
2. **切换观察或恢复治理**：`tokenguard set-mode observe` 仅记录不拦截（适合 A/B 对照评测）；`tokenguard set-mode active` 对新会话重新开启治理。
3. **停止后台守护进程**：`tokenguard stop` 优雅退出常驻进程并清理运行态文件。
4. **一键停止并无损卸载**：运行 `./install.sh --uninstall`（Windows 运行 `.\install.ps1 --uninstall`），或手动执行 `tokenguard stop && tokenguard uninstall`，按安装清单还原全部宿主机配置。

---

## 三方评测数据集、实测效果与标准打包

本仓库内置自包含多轮评测数据集（`tools/eval_demo/dataset/`）、统一 A/B 与协议验证脚本（`tools/eval_demo/run_ab_eval.py`）以及确定性交付打包工具（`tools/build_eval_package.py`）。全部评测运行在隔离临时目录中，**绝不修改本机 `~/.claude`、`~/.codex` 或 `~/.tokenguard`**。

完整步骤、安全声明与指标口径见 [`EVALUATION.md`](EVALUATION.md)。

### 快速复现命令

```bash
# 1. 离线合成轨迹演示（输出 JSON 报告）
python -B tools/eval_demo/run_demo.py --json

# 2. 双宿主真实守护进程 + Hook 子进程全协议 E2E 验收（Claude Code + Codex，22 项检查）
python -B tools/eval_demo/run_ab_eval.py --host protocol

# 3. 真实多轮配对 A/B 实测（observe vs active，含外部 pytest 自动判题）
python -B tools/eval_demo/run_ab_eval.py --host codex --model gpt-5.6-sol
python -B tools/eval_demo/run_ab_eval.py --host claude

# 4. 生成并校验可交付三方的标准发布包（dist/tokenguard-eval-v0.3.0.tar.gz 与 .zip + SHA256SUMS.txt）
python -B tools/build_eval_package.py --verify
```

### 真实多轮 Codex 配对 A/B 验收实测（`W1-MATURE-V30`，`gpt-5.6-sol`，14 轮实测）

在隔离工作区下执行 `python -B tools/eval_demo/run_ab_eval.py --host codex --model gpt-5.6-sol --semantic-mode auto`，总消耗按 `Active_Main + Active_Aux` 诚实计入，并通过工作区外的独立 `pytest` 判题集验收：

| 评测任务 | 多轮交互场景 | Observe 总 Tokens | Active 净 Tokens（主 + 辅） | 净 Token 节省 | 耗时变化 | 外部 Pytest 判题 | `fail_open` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `task_01_ledger_multiturn` | 4 轮多文件开发 + 轮间模拟手工 IDE 编辑 + 复利税率 + 日期对账 | 400,942 | 239,591（239,591 + 0） | **-40.24%** | 209.63s → 166.37s（-20.6%） | PASS / PASS | 0 |
| `task_02_readonly_to_edit_pivot` | 3 轮：首轮只读审计禁写 → 次轮显式解除禁写修复 → 范围扩展 | 196,276 | 148,310（148,310 + 0） | **-24.44%** | 113.17s → 94.30s（-16.7%） | PASS / PASS | 0 |
| **合计（2 任务 / 14 轮）** | — | **597,218** | **387,901** | **-35.05%** | **322.80s → 260.67s（-19.25%）** | **100% PASS** | **0** |

> 历史 Canary-5（Claude Code 与 Windows DSH）与子 Agent 评估报告及校验器见 [`tools/eval_demo/HONEST_AB_REPORT.md`](tools/eval_demo/HONEST_AB_REPORT.md) 与 [`tools/eval_demo/CANARY5_BUNDLE.md`](tools/eval_demo/CANARY5_BUNDLE.md)。

---

## 目录结构与开发校验

```text
.
├── pyproject.toml                标准 Python 打包与 CLI 入口配置（tokenguard v0.3.0 + ruff 规范）
├── requirements.txt              完整运行时依赖清单（供 pip 与安装脚本回退安装使用）
├── install.sh / install.ps1      macOS/Linux 与 Windows 一键安装/卸载脚本
├── config.py                     模型供应方配置（内置可用 DeepSeek Key，支持环境变量覆盖）
├── README.md                     安装、使用与三方评测总览
├── EVALUATION.md                 三方评测手册（安全保障、安装、数据集、A/B 评测与打包验收）
├── src/
│   ├── harness/                  Claude Code / Codex / DSH Hook、Plugin、守护进程与安装器
│   ├── engine/                   在线治理策略（W1-MATURE-V30）、冗余检测与多宿主适配层
│   └── common/                   跨模块公共工具与 LLM 客户端
├── tools/
│   ├── build_eval_package.py     确定性三方交付打包与 SHA-256 校验脚本
│   └── eval_demo/
│       ├── dataset/              自包含多轮评测数据集（manifest.json + 工作区 + 外部判题集）
│       ├── run_ab_eval.py        统一协议 E2E（Claude+Codex）与真实配对 A/B 评测入口
│       ├── run_demo.py           离线合成轨迹演示脚本
│       ├── verify_canary5_bundle.py  Canary-5 冻结评测包校验器
│       └── win_e2e_smoke.ps1     Windows 三宿主静默冒烟脚本
└── test/                         单元测试与回归测试（按模块镜像组织）
```

### 静态风格与回归测试命令

以下命令在完整仓库与解压后的三方交付包根目录均可直接执行并通过：

```bash
ruff check src/harness/user_plugin/ tools/eval_demo/ tools/build_eval_package.py
python -m pytest test/harness/test_eval_release_hygiene.py -q
python -m pytest test/engine/detection/redundancy/test_v30_savings_preset.py test/engine/balance/ -q
python -m pytest test/harness/ \
  --ignore=test/harness/test_bridge_client.py \
  --ignore=test/harness/test_dsh_plugin.py \
  --ignore=test/harness/test_opencode_plugin.py \
  --ignore=test/harness/test_plugin_roundtrip.py -q
```

若本机已安装 `bun` 运行时，可额外运行 DSH / TypeScript 插件契约测试：

```bash
python -m pytest test/harness/test_bridge_client.py test/harness/test_dsh_plugin.py test/harness/test_plugin_roundtrip.py -q
```

---

## 安全与隐私默认策略

- **Key 管理**：内置默认 DeepSeek Key，开箱即用；可通过 `DEEPSEEK_API_KEY` 替换为自有 Key。未使用的第三方供应商均无硬编码密钥。
- **零默认外传**：企业级 Trace 上报默认关闭（`TOKEN_TOOL_ENTERPRISE_TRACE_ENABLED=0`）；本地 OTel Collector 仅监听 `127.0.0.1`。
- **宿主机配置保护**：写入 `~/.claude/settings.json`、`~/.codex/config.toml`、`~/.codex/hooks.json` 前自动备份并原子替换，遇到非法 JSON/TOML 直接中止而不覆盖。
