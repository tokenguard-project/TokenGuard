# TokenGuard Third-Party Evaluation Guide

This guide gives external evaluators a reproducible, self-contained path to verify code style, directory structure, installation, security hygiene, protocol correctness, and real multi-turn A/B token savings across **Claude Code**, **Codex**, and **DSH**.

All evaluation runners execute inside isolated temporary directories and **never modify** your real `~/.claude`, `~/.codex`, or `~/.tokenguard`.

---

## 1. Prerequisites & Quick Installation

- **End-user standalone binary releases**: No Python installation required (Windows x64, macOS Apple Silicon `arm64`, macOS Intel `x86_64`, and Linux x64 archives ship precompiled `bin/tokenguard` + minified `dsh-plugin/index.mjs` with zero source files).
- **Source-based evaluation & test suite**: Python **3.11+**.
- Built-in DeepSeek evaluation key is pre-configured out of the box (override anytime via `DEEPSEEK_API_KEY`).
- Optional: `claude` CLI and/or `codex` CLI for live paired A/B evaluation.

### Option A: One-Command Local Install

```bash
# macOS / Linux
./install.sh

# Windows PowerShell
.\install.ps1
```

### Option B: Standard Python Package Install

```bash
pip install -e .
tokenguard install --hosts claude,codex,dsh --trust-codex-hooks --start
tokenguard doctor
```

Verify silent background savings logs:

```bash
tokenguard savings
tail -f ~/.tokenguard/savings.log
```

Stop and cleanly restore host configs at any time:

```bash
./install.sh --uninstall
# or: tokenguard stop && tokenguard uninstall
```

---

## 2. Release Packaging & Verification

### 2.1 Sourceless Standalone Binary Packages (`tools/build_binary_release.py`)

Official GitHub Releases ship sourceless standalone binaries built natively on GitHub Actions across four targets: `windows` (`windows-latest`), `macos-arm64` (`macos-latest`), `macos-x64` (`macos-15-intel`), and `linux` (`ubuntu-latest`).

To build and verify a native standalone binary archive locally (requires `pyinstaller` and `esbuild` or `npx` / `bun`):

```bash
python -B tools/build_binary_release.py --verify --out-dir dist
```

The `--verify` flag unpacks the generated archive into an isolated temp directory with `PYTHONPATH` unset and verifies:

1. Zero `.py`, `.pyi`, `.pyx`, `.ts`, `.tsx`, or `src/` files exist anywhere in the bundle, `RELEASE_MANIFEST.json` matches the target architecture (`arm64` / `x86_64`), bundled `certifi` CA certificates are present, and zero developer paths leak;
2. Every regular file matches `SHA256SUMS.txt` (and on macOS both `.tar.gz` and `.zip` unpack working binaries);
3. Built-in DeepSeek key activates `full` semantic mode, stale-config upgrade paths refresh `repo_root` / `python_exe`, 3-host `doctor` probes pass, multi-turn Claude Code and Codex hooks enforce `E.2`/`B.1`, minified `dsh-plugin/index.mjs` completes a live Node + bridge round-trip, and `./install.sh` / `.\install.ps1` install and losslessly uninstall end to end.

### 2.2 Source Evaluation Package (`tools/build_eval_package.py`)

To build and verify a clean source-based third-party evaluation archive (`.tar.gz` and `.zip` under `dist/`, excluding `.git`, caches, and internal drafts):

```bash
python -B tools/build_eval_package.py --verify
```

The `--verify` flag extracts the generated `.tar.gz` into a fresh temporary directory and checks:

1. Every file matches `SHA256SUMS.txt` with zero unlisted extras, and the `.zip` archive matches the `.tar.gz` byte-for-byte;
2. No `.git`, cache, or internal paper/research directories exist inside the archive;
3. `tools/eval_demo/run_demo.py --json`, `tools/eval_demo/run_ab_eval.py --host protocol --json`, `./install.sh --dry-run`, and core hygiene/hook pytest suites all pass directly from the unpacked archive.

---

## 3. Evaluation Dataset & Reproducible Verification

The bundled multi-turn evaluation dataset lives in `tools/eval_demo/dataset/` (indexed by `manifest.json`) with clean Python workspaces and external `pytest` grading suites kept outside the agent workspace:

| Task ID | Scenario | Turns | External Grading |
| :--- | :--- | :---: | :--- |
| `task_01_ledger_multiturn` | Multi-file currency triangulation + simulated manual IDE edit between turns + compound tax invoicing + date-range reconciliation | 4 | `grading/test_eval_task01.py` |
| `task_02_readonly_to_edit_pivot` | Turn 1 read-only audit (`Do NOT edit any files yet`) → Turn 2 explicit edit pivot (tests `E.2` standing ban + multi-turn lift) → Turn 3 scope expansion | 3 | `grading/test_eval_task02.py` |

### 3.1 Dual-Host Protocol E2E (Claude Code + Codex, Offline)

Spins up a real `UserPluginDaemon` and runs real `hook_client.py -S -I -X utf8` subprocesses for both **Claude Code** (10 hook events) and **Codex** (6 hook events):

```bash
python -B tools/eval_demo/run_ab_eval.py --host protocol
```

Verifies:
- Host-specific installation (Claude 10 events vs Codex 6 events with zero event leakage);
- Read-only-safe Turn 1 concise steering + Turn 2+ compact delta steering (including reused `turn_id`);
- `W1-MATURE-V30` contract: `A.1` strictly `OBSERVE_ONLY`, disk-verified `B.1` no-op write `BLOCK_PRE`, `E.2` standing `no_write` block on Turn 1 + automatic lift on Turn 2 edit pivot;
- Codex 1-shot retryable guards (unbounded `git diff` and Turn 2+ bare `pytest`) with immediate retry escape hatch;
- `observe` mode 0-line `savings.log` hygiene and `fail_open_count == 0`.

### 3.2 Live Paired A/B Evaluation (Codex & Claude Code)

Runs paired `observe` vs `active` arms on the multi-turn dataset in isolated temp directories and grades every arm with the external `pytest` suite:

```bash
# Codex live paired A/B (uses your configured Codex default model; pass --model <id> to override)
python -B tools/eval_demo/run_ab_eval.py --host codex

# Claude Code live paired A/B
python -B tools/eval_demo/run_ab_eval.py --host claude
```

**Honest Net Savings Formula** (zero hidden auxiliary or subagent tokens):

$$\text{Net\_Savings\_Pct} = \frac{\text{Observe\_Total\_Tokens} - (\text{Active\_Main\_Tokens} + \text{Active\_Aux\_DeepSeek\_Tokens})}{\text{Observe\_Total\_Tokens}}$$

**Reference Live Codex Result (`W1-MATURE-V30`, Codex CLI, 14 turns total)**:
- `task_01_ledger_multiturn`: `400,942 → 239,591` (**-40.24%** net tokens, `-20.6%` wall time, external pytest PASS/PASS, `fail_open=0`)
- `task_02_readonly_to_edit_pivot`: `196,276 → 148,310` (**-24.44%** net tokens, `-16.7%` wall time, external pytest PASS/PASS, `fail_open=0`)
- **Overall**: `597,218 → 387,901` (**-35.05%** net tokens, **-19.25%** wall time, **100% PASS**, **0 fail-opens**)

### 3.3 Offline Synthetic Trace Demo & Canary-5 Bundle Verifier

```bash
# Synthetic multi-turn trace demo (offline, JSON report)
python -B tools/eval_demo/run_demo.py --json

# Optional: verify external Canary-5 frozen benchmark archive
python -B tools/eval_demo/verify_canary5_bundle.py --zip <path-to>/tokenguard-eval-canary5.zip
```

---

## 4. Code Style, Security & Full Automated Test Suite

All commands below pass out of the box in both the full repository and an unpacked third-party release bundle:

```bash
# 1. Code style & lint (configured in pyproject.toml)
ruff check src/harness/user_plugin/ src/common/llm_client.py tools/eval_demo/ tools/build_eval_package.py tools/build_binary_release.py test/harness/test_binary_release.py

# 2. Release hygiene, binary-release, installer & eval-runner suites
python -m pytest test/harness/test_binary_release.py test/harness/test_eval_release_hygiene.py test/harness/test_install_scripts.py -q

# 3. Core V30 policy, balance, multi-turn correctness, and host adapter suites (Python 3.11+)
python -m pytest -q \
  test/engine/detection/redundancy/test_v30_savings_preset.py \
  test/engine/balance/ \
  test/harness/ \
  --ignore=test/harness/test_bridge_client.py \
  --ignore=test/harness/test_dsh_plugin.py \
  --ignore=test/harness/test_opencode_plugin.py \
  --ignore=test/harness/test_plugin_roundtrip.py
```

Optional TypeScript/DSH plugin contract tests (requires the `bun` runtime):

```bash
python -m pytest -q \
  test/harness/test_bridge_client.py \
  test/harness/test_dsh_plugin.py \
  test/harness/test_plugin_roundtrip.py
```

### Security & Host Safety Guarantees

- **Built-in DeepSeek key + env-only secondary providers**: `config.py` and `src/harness/user_plugin/config.py` provide the working DeepSeek key out of the box (overridable via `DEEPSEEK_API_KEY` or `ANALYSIS_API_KEY`). All unused secondary providers read strictly from environment variables and default to `""`.
- **Loopback-only local IPC & OTel**: Daemon IPC uses local Unix domain sockets (`0600`) or Windows named pipes; optional OTel Collector binds strictly to `127.0.0.1`.
- **Ownership-safe host config edits**: Backups are created before modifying `~/.claude/settings.json` or `~/.codex/{hooks.json,config.toml}`, writes are atomic, invalid JSON/TOML aborts cleanly without overwriting, and `uninstall` removes only TokenGuard-owned entries.
