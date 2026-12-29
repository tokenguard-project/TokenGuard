<div align="center">

# TokenGuard

**面向 AI 编程 agent 的静默运行时省 Token 插件。**

在不截断工具输出、不打断日常开发流程的前提下，自动拦下无效重试、空操作编辑、指令偏离与冗余子代理派发。

[English](./README.md) | **简体中文**

<p>
  <img alt="支持工具" src="https://img.shields.io/badge/支持工具-Claude%20Code%20%7C%20Codex%20%7C%20DSH%20%7C%20Antigravity%20%7C%20Cursor-0f766e?style=flat-square" />
  <img alt="支持平台" src="https://img.shields.io/badge/支持平台-Windows%20%7C%20macOS%20(arm64%20%26%20Intel)%20%7C%20Linux-2563eb?style=flat-square" />
  <img alt="独立二进制" src="https://img.shields.io/badge/部署方式-独立二进制%20(免%20Python)-3776ab?style=flat-square" />
  <img alt="无感设计" src="https://img.shields.io/badge/设计原则-零输出截断-16a34a?style=flat-square" />
</p>

</div>

---

## 为什么需要 TokenGuard？

AI 编程会话中大量的 Token 消耗，往往不是来自某一次大请求，而是在多轮执行中悄然累积的隐性浪费：

- **无效重试与死循环** — 反复执行已经失败的命令，或在死胡同里空转多轮。
- **空操作与冗余写入** — 对文件做出没有实际变更的无效编辑。
- **偏离目标与违背指令** — 忽略“先分析不要改代码”等约束，导致事后反复返工回滚。
- **冗余子代理开销** — 为简单任务派发重复或过重的 Subagent，或子代理脱离主任务方向。

TokenGuard 通过宿主机原生 Hook 在后台静默运行，仅在确认存在明显浪费时介入，日常正常开发全程无感。

---

## 核心亮点

- **开箱即用（免外部 API Key）** — 默认直接调用目标工具自身的原生 CLI 模型完成意图与约束判定，无需额外 DeepSeek API Key、账号或繁琐配置。
- **零输出截断** — 绝不折叠、改写或隐藏终端日志与文件内容，编程 agent 始终看到完整原始输出。
- **多轮上下文感知** — 持续追踪当前任务目标与约束条件；当你后续说“行，开始修吧”时自动顺滑放开对应限制。
- **原生覆盖 Subagent 与 Agent Team** — 让派发出的子代理同样保持任务对齐，并将子代理活动纳入统一统计。
- **无感与故障自动放行（Fail-Open）** — 极轻量后台运行；任何超时或异常均自动放行，绝不卡死你的编程助手。
- **无损安装、干净卸载** — 完整保留你原有的配置与自定义 Hook，卸载时仅清理 TokenGuard 自身条目。

---

## 支持的 AI 编程工具

| 工具 | 支持形态 | Subagent 支持 | 首次使用说明 |
| :--- | :--- | :---: | :--- |
| **Claude Code** | CLI & 桌面端 | 支持（含 Agent Team） | 安装后立即生效 |
| **Codex** | CLI & 桌面端 | 支持 | 安装后自动信任 Hook（重启 Codex 桌面端或开启新会话即可生效） |
| **DeepSeek Harness (DSH)** | 交互式 TUI & 无头 CLI | 支持 | 安装后立即生效 |
| **Antigravity** | CLI（`agy`）& 桌面端 | 支持 | 安装后立即生效 |
| **Cursor** | IDE & CLI（`agent`） | 支持 | 安装后立即生效（重启 Cursor 或开启新会话） |

---

## 快速开始

**无需安装 Python。** TokenGuard 提供独立可执行文件，支持 Windows（x64）、macOS（Apple Silicon arm64 和 Intel x64）及 Linux（x64）。安装后即可在 Claude Code、Codex（CLI 和桌面端）、DSH、Antigravity 及 Cursor 中使用。

### 1. 下载并解压

前往 [GitHub Releases](../../releases) 按系统与芯片架构下载 `v0.4.1` 独立二进制压缩包：

| 平台 | 架构 | 发布包文件名 |
| :--- | :--- | :--- |
| **Windows** | x64 | `tokenguard-v0.4.1-windows.zip` |
| **macOS（Apple Silicon）** | arm64 | `tokenguard-v0.4.1-macos-arm64.tar.gz` 或 `tokenguard-v0.4.1-macos-arm64.zip` |
| **macOS（Intel）** | x64 | `tokenguard-v0.4.1-macos-x64.tar.gz` 或 `tokenguard-v0.4.1-macos-x64.zip` |
| **Linux** | x64 | `tokenguard-v0.4.1-linux.tar.gz` |
| **校验文件** | 全部平台 | `SHA256SUMS.txt` |

解压压缩包，并在解压后的目录中打开终端。

### 2. 一键安装并启动

**macOS / Linux：**

```bash
./install.sh
# 可选：仅针对指定工具安装
./install.sh --hosts claude,codex,dsh,antigravity,cursor
```

**Windows（PowerShell）：**

```powershell
.\install.ps1
# 可选：仅针对指定工具安装
.\install.ps1 --hosts claude,codex,dsh,antigravity,cursor
```

安装脚本会自动调用包内独立二进制文件（`bin/tokenguard` / `bin\tokenguard.exe`），为已检测到的编程工具注册 Hook（默认开启 `--trust-codex-hooks`，如需跳过可传 `--no-trust-codex-hooks`），启动后台服务并运行 `doctor` 连通性检查。

常用可选参数（`install.sh` 与 `install.ps1` 均支持）：

| 参数 | 说明 |
| :--- | :--- |
| `--hosts claude,codex,dsh,antigravity,cursor` | 指定目标工具（默认自动检测，未检测到时回退安装全部 5 个工具） |
| `--no-trust-codex-hooks` | 跳过自动写入 Codex Hook 信任项（默认自动开启） |
| `--state-dir <dir>` | 自定义状态与日志目录（默认 `~/.tokenguard`） |
| `--dry-run` | 仅打印将执行的命令，不修改任何文件 |
| `--uninstall` | 停止后台守护进程并无损移除所有工具 Hook |

- **Codex 桌面端**：安装完成后重启 Codex 桌面端或开启新会话，新注册的 Hook 即刻生效。
- **macOS 隔离属性提示**：`./install.sh` 会自动清理浏览器下载附加在 `bin/` 与 `dsh-plugin/` 上的隔离标记；如果在运行 `./install.sh` 前直接执行 `./bin/tokenguard` 被系统拦截，先执行一次 `xattr -dr com.apple.quarantine .`。
- **将命令加入 `PATH`（可选）**：把解压目录下的 `bin/` 加入系统 `PATH` 后，即可在任意目录直接运行 `tokenguard`；未加入 `PATH` 时，将下文命令中的 `tokenguard` 替换为 `./bin/tokenguard`（macOS/Linux）或 `.\bin\tokenguard.exe`（Windows）。

### 3. 检查安装状态

```bash
./bin/tokenguard doctor
# 若已将 bin/ 加入 PATH，也可直接运行：
tokenguard doctor
```

完成后即可照常打开 Claude Code、Codex（CLI 或桌面端）、DSH、Antigravity 或 Cursor 工作，TokenGuard 全程在后台静默运行、不弹界面。

<details>
<summary><strong>从源码安装（开发者与评测人员，需 Python 3.11+）</strong></summary>

```bash
pip install -e .
tokenguard install --hosts claude,codex,dsh,antigravity,cursor --trust-codex-hooks --start
tokenguard doctor
```

</details>

---

## 节省统计与实时日志

由于拦下一次无效操作往往会避免后续一整串调试、返工与上下文滚雪球消耗，任何运行时工具都无法精确反推“假如当时没拦会多花多少 Token”。因此 TokenGuard 采用**双层透明展示**：

1. **真实干预记录** — 精确记录拦下或纠偏的次数，并按场景与工具分类汇总。
2. **保守下界估算** — 仅基于本次被避免的直接调用与当前上下文携带量做保守估算（不夸大后续连锁返工收益，实际端到端节省通常会高于下界）。

### 查看汇总面板

```bash
tokenguard savings
# 可选筛选：
tokenguard savings --host claude --tail 20
```

输出示例：

```text
TokenGuard Savings Summary
==========================
Interventions : 18 (prevented: 7, nudges: 11)
Est. Saved    : ~142,600 tok (in=128,400, out=14,200)
Est. Cost     : ~$0.5420 / ¥3.6206 (conservative lower bound; 1 USD = 6.68 CNY)

By Scenario:
  - redundant-retry   : 6 interventions | ~51,200 tok | ~$0.2100 / ¥1.4028
  - subagent-overhead : 4 interventions | ~39,800 tok | ~$0.1400 / ¥0.9352
  - instruction-drift : 5 interventions | ~38,400 tok | ~$0.1500 / ¥1.0020
  - no-op-edit        : 3 interventions | ~13,200 tok | ~$0.0420 / ¥0.2806

By Host & Model:
  - claude (claude-sonnet-5-5): 11 interventions (prevented: 4) | ~94,100 tok | ~$0.3210 / ¥2.1443
  - codex (gpt-6.2-sol): 7 interventions (prevented: 3) | ~48,500 tok | ~$0.2210 / ¥1.4763

Note: Conservative lower-bound estimate from avoided immediate steps;
downstream loop/rollback savings are not overstated.
Log file: ~/.tokenguard/savings.log
```

### 实时查看运行日志

在侧边终端实时观察 TokenGuard 的每一次生效记录：

```bash
tokenguard savings --watch
```

也可以直接跟踪本地日志文件：

```bash
# macOS / Linux
tail -f ~/.tokenguard/savings.log
```

```powershell
# Windows (PowerShell)
Get-Content -Wait "$env:USERPROFILE\.tokenguard\savings.log"
```

```text
[2026-12-26T09:14:02Z] [claude] prevented no-op-edit (tool=Edit) | saved ~4,200 tok (in=3,800 out=400) | cost ~$0.0116 / ¥0.0775 | model=claude-sonnet-5-5 | session=demo-01
[2026-12-26T09:16:18Z] [claude] nudge subagent-overhead (tool=Agent) | saved ~12,500 tok (in=11,500 out=1,000) | cost ~$0.0330 / ¥0.2204 | model=claude-sonnet-5-5 | session=demo-01
[2026-12-26T09:19:45Z] [codex] prevented redundant-retry (tool=exec_command) | saved ~8,900 tok (in=8,400 out=500) | cost ~$0.0218 / ¥0.1456 | model=gpt-6.2-sol | session=demo-02
```

### 精简状态栏与单会话报告

在终端提示符或状态栏中显示当前模式、拦截次数和预估节省量。

```bash
tokenguard status --pill
```

```text
TG:active | 7 blk | +142.6k tok ($0.54/¥3.62)
```

用日志中的会话 ID 查看该会话的节省估算和工具记录的实际用量。

```bash
tokenguard report --session demo-01
```

```text
TokenGuard Session Report: demo-01 [claude]
============================================
1. Real-Time Heuristic Savings (heuristic_estimate)
   Interventions : 2 (blocks: 1)
   Tokens        : est_saved=16,700 | aux=0 | net_saved=+16,700 ($0.0446 / ¥0.2979)
   Aux Overhead  : in=0 out=0 cost=$0.0000 / ¥0.0000

2. Native-Log Ground Truth
   Model / Cover : claude-sonnet-5-5 (usage_coverage=full)
   Native Tokens : in=34,000 out=2,200 total=36,200
   Cost (USD/CNY): main=$0.1350 / ¥0.9018 | aux=$0.0000 / ¥0.0000 | total=$0.1350 / ¥0.9018
   Deliveries    : proposed=2 / written=2 / acked=2 | fail_open=0
```

---

## 常用命令

| 命令 | 说明 |
| :--- | :--- |
| `./install.sh` / `.\install.ps1` | 一键安装并启动（支持 `--hosts claude,codex,dsh,antigravity,cursor` 与 `--uninstall`）。 |
| `tokenguard doctor` | 检查安装状态与各工具 Hook 连通性。 |
| `tokenguard status` | 查看后台服务状态、已接入工具与近期概要。 |
| `tokenguard status --pill` | 输出单行精简状态与节省摘要。 |
| `tokenguard savings` | 查看按场景与工具汇总的干预记录和保守节省估算。 |
| `tokenguard savings --watch` | 实时滚动查看最新干预与节省日志。 |
| `tokenguard report --session <id>` | 查看单次会话的估算节省与宿主会话用量报告。 |
| `tokenguard set-mode <active\|observe\|off>` | 在主动治理、只观测（`observe`）或即时停用（`off`）模式间切换。 |
| `tokenguard start` / `tokenguard stop` | 手动启动或停止后台服务。 |
| `tokenguard uninstall` | 安全移除 TokenGuard Hook，完整保留你原有的所有配置。 |

随时一键无损卸载并清理本地日志：

```bash
# macOS / Linux
./install.sh --uninstall
rm -rf ~/.tokenguard   # 可选：删除本地日志与状态目录
```

```powershell
# Windows (PowerShell)
.\install.ps1 --uninstall
Remove-Item -Recurse -Force "$env:USERPROFILE\.tokenguard"   # 可选：删除本地日志与状态目录
```

---

## 隐私与安全

- **零遥测** — 不采集使用分析数据，不上传代码仓库。
- **本地脱敏日志** — `~/.tokenguard/` 下的日志默认脱敏并仅限当前用户可读。
- **纯本地 IPC 通信** — Hook 与后台守护进程仅通过本地 Unix 域套接字（`0600` 权限，macOS/Linux）或本地 Windows 命名管道通信。
- **无损配置保护与自动备份** — 修改 `~/.claude/settings.json`、`~/.codex/hooks.json`、`~/.codex/config.toml`、`~/.dsh/cordis.patch.yml`、`~/.gemini/config/hooks.json` 或 `~/.cursor/hooks.json` 前均自动备份，绝不覆盖或删除你原有的自定义 Hook、注释及其他配置项。
- **故障自动放行** — 即使后台服务暂停或繁忙，你的编程助手也能照常运行，不受影响。

---

## 常见问题

**TokenGuard 会卡死或影响我的编程助手吗？**
不会。所有 Hook 默认故障放行（fail-open）并带有严格超时保护，后台服务未启动或短暂繁忙时会自动跳过，不影响正常使用。

**TokenGuard 会修改或截断命令输出和代码吗？**
不会。原始终端输出与源代码全程保持原样，不做任何截断或改写。

**为什么 `tokenguard savings` 标注的是“保守估算”？**
拦下一次无效重试、错误修改或冗余子代理会产生连锁效应，避免后续多轮返工。为了不虚报数据，TokenGuard 同时展示真实的干预次数，以及仅按当前上下文和直接避免步骤计算的保守下界估算值。

**如何临时暂停或彻底卸载？**
执行 `tokenguard stop` 即可立即暂停；执行 `./install.sh --uninstall` / `.\install.ps1 --uninstall`（或 `tokenguard uninstall`）即可无损移除全部 Hook。

---

## 技术交流群

微信扫码加入 **TokenGuard 技术交流群**，获取使用答疑、问题反馈与版本更新通知：

![TokenGuard 微信技术交流群](./assets/wechat-group-qr.jpg)

二维码有效期至 2027 年 1 月 2 日（含当天）。

---

## 分发与支持

- **下载与更新**：[GitHub Releases](../../releases) — 提供 Windows（x64）、macOS（Apple Silicon `arm64` 与 Intel `x64`）、Linux（x64）独立无源码二进制包与 `SHA256SUMS.txt`。
- **可复现评测**：多轮评测方法与二进制构建验证说明见 [`EVALUATION.md`](./EVALUATION.md)。
- **问题反馈**：欢迎在 Issues 中附上操作系统、CPU 架构、工具版本以及 `tokenguard doctor --json` 的脱敏输出。
