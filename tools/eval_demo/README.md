# TokenGuard Third-Party Evaluation Suite (`tools/eval_demo/`)

This directory contains the self-contained third-party evaluation dataset, dual-host protocol E2E harness, live paired A/B runner (Codex & Claude Code), offline synthetic trace demo, and Canary-5 archive verifier.

## Contents

| Path | Purpose |
| :--- | :--- |
| `dataset/` | Self-contained multi-turn coding tasks (`manifest.json`, clean workspaces, and external `pytest` grading suites) |
| `run_ab_eval.py` | Unified evaluator: `--host protocol` (offline Claude+Codex E2E), `--host codex`, and `--host claude` (live paired A/B) |
| `run_demo.py` + `sample_trace.json` | Offline synthetic trace redundancy detection & online governance demo |
| `verify_canary5_bundle.py` + `CANARY5_BUNDLE.md` | Cross-platform SHA-256 verifier for the optional frozen Canary-5 benchmark bundle |
| `HONEST_AB_REPORT.md` | Archived pre-overhaul Canary-5/Subagent report and revised `W1-MATURE-V30` policy contract |
| `win_e2e_smoke.ps1` | Windows 3-host silent smoke test script |

## Quick Start

Run from the repository root (or an unpacked release bundle root) with Python 3.11+:

```bash
# 1. Offline dual-host protocol E2E (real UserPluginDaemon + hook_client.py for Claude Code & Codex)
python -B tools/eval_demo/run_ab_eval.py --host protocol

# 2. Offline synthetic trace demo (JSON)
python -B tools/eval_demo/run_demo.py --json

# 3. Live paired A/B evaluation on Codex (isolated temp CODEX_HOME, never touches ~/.codex)
python -B tools/eval_demo/run_ab_eval.py --host codex --model gpt-5.6-sol

# 4. Live paired A/B evaluation on Claude Code (isolated CLAUDE_CONFIG_DIR, never touches ~/.claude)
python -B tools/eval_demo/run_ab_eval.py --host claude
```

Append `--json` to `run_ab_eval.py` or `run_demo.py` for compact single-line JSON output suitable for CI.
