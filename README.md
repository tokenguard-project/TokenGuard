<div align="center">

# TokenGuard

**Silent runtime token-efficiency plugin for AI coding agents.**

Stop wasted tool loops, redundant operations, instruction drift, and unnecessary subagent runs — without truncating tool outputs or interrupting your workflow.

<p>
  <strong>English</strong> | <a href="./README_ZH.md">简体中文</a>
</p>

<p>
  <img alt="Supported Agents" src="https://img.shields.io/badge/Agents-Claude%20Code%20%7C%20Codex%20%7C%20DSH-0f766e?style=flat-square" />
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-2563eb?style=flat-square" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square" />
  <img alt="Non-Intrusive" src="https://img.shields.io/badge/Design-Zero%20Output%20Truncation-16a34a?style=flat-square" />
</p>

</div>

---

## Why TokenGuard?

Most token waste in AI coding sessions does not come from a single large prompt — it accumulates quietly across multi-turn execution:

- **Repeated failing loops** — retrying the same broken command or dead-end approach turn after turn.
- **No-op & redundant edits** — applying file writes or edits that make no real progress.
- **Instruction & constraint drift** — ignoring constraints like *"analyze first, don't edit yet"*, causing costly rollback turns.
- **Unnecessary subagent sprawl** — spawning duplicate or oversized subagents for small tasks, or letting child agents drift away from your goal.

TokenGuard runs silently behind your agent's native hooks, intervening only when waste is clear while leaving normal development completely untouched.

---

## Highlights

- **Out of the Box** — Install once and keep using your coding agent as usual. No extra account or setup required.
- **Zero Output Truncation** — Never folds, rewrites, or hides terminal output or file contents. Your agent always sees the exact raw output.
- **Multi-Turn Aware** — Tracks both your current goal and your constraints across turns, automatically adapting when you follow up (e.g., *"looks good, go ahead and fix it"*).
- **Subagent & Team Native** — Keeps spawned subagents aligned with your instructions and includes subagent activity in your session summary.
- **Non-Intrusive & Fail-Open** — Lightweight background execution that never freezes your session; if anything times out, your agent proceeds uninterrupted.
- **Lossless Setup & Clean Removal** — Preserves all existing hooks and settings on install, and removes only its own entries on uninstall.

---

## Supported Agents

| Agent | Supported Surfaces | Subagent Support | First-Time Note |
| :--- | :--- | :---: | :--- |
| **Claude Code** | CLI & Desktop | Supported (incl. Agent Teams) | Works immediately after install |
| **Codex** | CLI & Desktop | Supported | Works right after install (hooks auto-trusted; restart Codex Desktop or open a new session) |
| **DeepSeek Harness (DSH)** | TUI & Headless CLI | Supported | Works immediately after install |

---

## Quick Start

**Prerequisite:** Python **3.11+**

### 1. Download & Extract

Download the `v0.3.1` release package for your platform from [GitHub Releases](../../releases):

- **Windows**: `tokenguard-eval-v0.3.1-windows.zip`
- **macOS**: `tokenguard-eval-v0.3.1-macos.zip` or `tokenguard-eval-v0.3.1-macos.tar.gz`
- **Linux**: `tokenguard-eval-v0.3.1-linux.tar.gz`
- **Python Wheel (optional)**: `tokenguard-0.3.1-py3-none-any.whl`

Extract the archive and open a terminal in the extracted folder.

### 2. One-Command Install

**macOS / Linux:**

```bash
./install.sh
# Optional: install for specific agents only
./install.sh --hosts claude,codex,dsh
```

**Windows (PowerShell):**

```powershell
.\install.ps1
# Optional: install for specific agents only
.\install.ps1 --hosts claude,codex,dsh
```

The installer sets up TokenGuard, registers hooks for your detected agents (with Codex hooks trusted automatically), starts the background service, and runs `tokenguard doctor`. If you use **Codex Desktop**, restart the app or open a new session so it loads the newly registered hooks.

*(Optional — installing directly from the wheel:)*

```bash
pip install tokenguard-0.3.1-py3-none-any.whl
tokenguard install --hosts claude,codex,dsh --trust-codex-hooks --start
```

### 3. Verify

```bash
tokenguard doctor
```

That's it. Open Claude Code, Codex (CLI or Desktop), or DSH and work as usual.

---

## Tracking Savings & Activity Logs

Because stopping one wasted action often prevents an entire chain of follow-up turns and rollbacks, exact counterfactual token savings cannot be known with certainty. TokenGuard therefore reports **two transparent views**:

1. **Exact activity counts** — how many wasteful actions were prevented or redirected, grouped by scenario and agent.
2. **Conservative estimated savings** — a lower-bound estimate computed from the avoided immediate turn payload and current context carry-over (excluding downstream chain-reaction turns, so actual end-to-end savings are often higher).

### Summary Dashboard

```bash
tokenguard savings
# Optional filters:
tokenguard savings --host claude --tail 20
```

Example output:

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

### Live Activity Log

Stream new interventions live in a side terminal:

```bash
tokenguard savings --watch
```

Or follow the log file directly:

```bash
# macOS / Linux
tail -f ~/.tokenguard/savings.log
```

```powershell
# Windows (PowerShell)
Get-Content -Wait "$env:USERPROFILE\.tokenguard\savings.log"
```

```text
[2026-12-26T09:14:02Z] [claude] prevented no-op-edit (tool=Edit) | saved ~4,200 tok (in=3,800 out=400) | cost ~$0.0116 / ¥0.0775 | model=claude-sonnet-5-5
[2026-12-26T09:16:18Z] [claude] nudge subagent-overhead (tool=Agent) | saved ~12,500 tok (in=11,500 out=1,000) | cost ~$0.0330 / ¥0.2204 | model=claude-sonnet-5-5
[2026-12-26T09:19:45Z] [codex] prevented redundant-retry (tool=exec_command) | saved ~8,900 tok (in=8,400 out=500) | cost ~$0.0218 / ¥0.1456 | model=gpt-6.2-sol
```

### Status Pill & Per-Session Report

```bash
# Compact single-line status summary (handy for shell prompts or status bars)
tokenguard status --pill

# Detailed per-session savings and usage report
tokenguard report --session <session-id>
```

---

## CLI Commands

| Command | Description |
| :--- | :--- |
| `./install.sh` / `.\install.ps1` | One-command install and startup (supports `--hosts claude,codex,dsh` and `--uninstall`). |
| `tokenguard doctor` | Check installation health and agent hook connectivity. |
| `tokenguard status` | Show background service status, connected agents, and recent summary. |
| `tokenguard status --pill` | Print a compact single-line status and savings summary. |
| `tokenguard savings` | View activity breakdown and conservative estimated token savings. |
| `tokenguard savings --watch` | Stream live intervention and savings logs in real time. |
| `tokenguard report --session <id>` | Inspect a single session's estimated savings alongside host session usage. |
| `tokenguard start` / `tokenguard stop` | Manually start or pause the background service. |
| `tokenguard uninstall` | Cleanly remove TokenGuard hooks while preserving all other user settings. |

To uninstall cleanly at any time:

```bash
# macOS / Linux
./install.sh --uninstall
rm -rf ~/.tokenguard   # optional: remove local logs and state
```

```powershell
# Windows (PowerShell)
.\install.ps1 --uninstall
Remove-Item -Recurse -Force "$env:USERPROFILE\.tokenguard"   # optional: remove local logs and state
```

---

## Privacy & Safety

- **Zero Telemetry** — No usage analytics or source repositories are collected or uploaded.
- **Redacted Local Logs** — All local logs under `~/.tokenguard/` are redacted and restricted to the current user.
- **Safe Config Changes** — Existing agent hooks, comments, and unrelated settings are never overwritten or deleted.
- **Fail-Open by Default** — If the background service is stopped or busy, your coding agent continues normally without interruption.

---

## FAQ

**Will TokenGuard ever freeze or break my coding agent?**
No. Every hook runs fail-open with strict timeouts — if the service is unavailable, your agent proceeds as if TokenGuard were not installed.

**Does TokenGuard modify or truncate my command outputs or code?**
No. Raw tool outputs and source files are never truncated or rewritten.

**Why does `tokenguard savings` say "conservative estimate"?**
Stopping an invalid retry, wrong edit, or unnecessary subagent triggers a chain reaction that avoids multiple future turns. Rather than guessing speculative downstream turns, TokenGuard reports exact intervention counts alongside a conservative lower-bound token estimate for the avoided immediate steps.

**How do I temporarily pause or remove it?**
Run `tokenguard stop` to pause immediately, or run `./install.sh --uninstall` / `.\install.ps1 --uninstall` (or `tokenguard uninstall`) to cleanly remove all registered hooks.

---

## Community

Scan the QR code with WeChat to join the **TokenGuard Technical Community Group** for setup help, feedback, and updates:

<div align="center">
  <img src="./assets/wechat-group-qr.jpg" width="220" alt="TokenGuard WeChat Community Group QR Code" />
  <p><em>WeChat Group: TokenGuard 技术交流群 (if expired, please open an Issue to request an updated QR code)</em></p>
</div>

---

## Distribution & Support

- **Downloads & Updates**: [GitHub Releases](../../releases) (Windows, macOS, and Linux release packages, Python wheel, and `SHA256SUMS.txt`).
- **Reproducible Evaluation**: See [`EVALUATION.md`](./EVALUATION.md) for the bundled multi-turn evaluation guide.
- **Bug Reports & Feedback**: Open an issue with your OS, agent version, and the redacted output of `tokenguard doctor --json`.
