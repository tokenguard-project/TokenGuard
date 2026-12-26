# TokenGuard `W1-MATURE-V30` Honest A/B & User-Plugin Evaluation Report

> **Branch**: `feat/v30-savings-and-ab-eval` (merged with `origin/main` `5ef1d92f7` / PR #215)  
> **Document Scope**: Part A archives the **Historical Pre-Overhaul Zero-Block `W1-MATURE-V30` Canary5 & Subagent Evaluation** recorded before the 2026-12-26 policy overhaul, with Canary5 pairs grouped by recorded intervention delivery. Part B describes the **Revised `W1-MATURE-V30` Policy Contract**. A fresh real-machine A/B run is pending after Wave 3 verification.
> **Accounting Formula (strictly honest, zero hidden aux or subagent tokens)**:
> $$\Delta\% = \frac{\text{Active} - \text{Baseline}}{\text{Baseline}} \times 100\%$$
> A negative percentage means token reduction. Baseline and active main totals include the **main session and all `subagents/` or recursive DSH `parentSession` child logs**. The active total also includes auxiliary DeepSeek tokens metered byte-for-byte by a local transparent HTTP proxy in front of `https://api.deepseek.com`.

> [!WARNING]
> **Historical Attribution Notice**: All Canary5, Subagent (`Test B1`), and Protocol E2E (`Test B2`) numbers in **Part A (Sections 1–4)** were collected under the **pre-overhaul zero-block `W1-MATURE-V30`** preset (which had `0 BLOCK_PRE` across all subtypes and `enable_post_execute_folding = True`). They **MUST NOT** be cited as empirical evidence for the revised four-subtype `BLOCK_PRE` + zero-folding `W1-MATURE-V30` contract in **Part B (Section 5)**. No new experimental numbers have been measured yet for the revised policy; a fresh A/B re-run is pending after Wave 3.

---

# Part A. Historical Pre-Overhaul Zero-Block `W1-MATURE-V30` Evaluation (Archived Baseline)

> **Historical Preset Under Test**: Pre-overhaul `W1-MATURE-V30` (prior to PR #215 merge & 2026-12-26 overhaul) — **0 `BLOCK_PRE`**, **0 `CANCEL_IN_FLIGHT`**, **`A.1` strictly `OBSERVE_ONLY`**, **`enable_post_execute_folding = True`**, **`enable_f2_chunk_merge_guide = True`**, **`enable_full_write_patch_guide = True`**  
> **Hosts Tested**: Claude Code (`2.1.358`, headless `-p`, isolated `CLAUDE_CONFIG_DIR`) & Windows DSH (`0.2.3-alpha.3`, `--profile headless --permission-mode danger-full-access`)  
> **Model Under Test**: `deepseek-flash[1m]` (`--effort medium` on Claude Code) / `deepseek-flash` (Windows DSH); TokenGuard auxiliary semantic model `deepseek-chat` (non-thinking)

## 1. Historical Executive Summary (Pre-Overhaul Canary5 Real-Machine A/B)

| Host | Tasks (Canary5) | Baseline_Tokens (`observe`) | Active_Main_Tokens (Pre-Overhaul V30) | Active_Aux_DeepSeek_Tokens | Net_Savings_Pct | Pass_Baseline / Pass_Active | Fail_Open_Count | Hard_Block_Count | Intervention Delivery (Delivered / 0 Delivered) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **Claude Code (`2.1.358`)** | 5 / 5 | 21,523,417 | 12,983,152 | 0 | **-39.7%** | **3/5 → 4/5 (+1)** | **0** | **0** | **3 delivered** (`T0226`, `T0294`, `T0421`), **2 zero-delivery** (`T0001`, `T0017`) |
| **Windows DSH (`0.2.3-alpha.3`)** | 5 / 5 | 12,016,901 | 8,727,514 | 0 | **-27.4%** | **3/5 → 4/5 (+1)** | **0** | **0** | **2 delivered** (`T0294`, `T0421`), **3 zero-delivery** (`T0001`, `T0017`, `T0226`) |
| **Combined 2-Host Canary5 Total** | **10 pairs** | **33,540,318** | **21,710,666** | **0** | **-35.3%** | **6/10 → 8/10 (+2)** | **0** | **0** | **5 delivered** / **5 zero-delivery** |

### Intervention Delivery Status (Pre-Overhaul Canary5)

Each A/B pair contains a single stochastic run per arm. The logs establish whether TokenGuard delivered an intervention. These single-shot differences cannot establish how much of the token delta the intervention caused, and the zero-delivery pairs also show substantial differences between runs.

| Subset (Pre-Overhaul Canary5) | Pairs | Baseline_Tokens | Active_Main_Tokens | Net_Savings_Pct | Pass (`obs → act`) | Recorded Delivery |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| **Delivered-intervention pairs** (Claude `T0226`, `T0294`, `T0421` and DSH `T0294`, `T0421`) | 5 | 19,462,060 | 14,717,857 | **-24.4%** | 1/5 → 3/5 (+2) | Delivery included ACKed reminders and guides. Claude `T0226` (-80.5%) included `v3_post_execute_folded` (`updatedToolOutput`), which is **withdrawn** in revised V30. DSH `T0421` used `v3_full_write_patch_guide`, which is **disabled** in revised V30. |
| **Zero-delivery / passthrough pairs** (Claude `T0001`, `T0017` and DSH `T0001`, `T0017`, `T0226`) | 5 | 14,078,258 | 6,992,809 | -50.3% | 5/5 → 5/5 (0) | `OBSERVE_ONLY` telemetry (`F.1`/`F.4`) or clean passthrough. **0 hints, 0 folds, 0 blocks delivered**. |

**Historical Key Takeaways**:
- **Zero quality regressions on either host**: Objective & rubric pass rate improved from **3/5 → 4/5** on **both** Claude Code and Windows DSH (`T0421_klassekart` flipped from `FAIL` to `PASS` on both hosts under pre-overhaul `W1-MATURE-V30`, with real ACKed `v23_check_streak` on Claude and `v3_full_write_patch_guide` on DSH).
- **Zero hard blocks & zero fail-opens (historical preset)**: Across all 20 Canary5 runs + 4 explicit Subagent runs (24 real production runs), `BLOCK_PRE = 0`, `CANCEL_IN_FLIGHT = 0`, `A.1` interventions = `0`, and `fail_open.log` entries = `0`.
- **Why `Active_Aux_DeepSeek_Tokens = 0` in these historical runs**: Verified via independent proxy test (`_AuxMeterProxy` intercepts `_make_openai_chat_transport` cleanly). All levers that fired during these runs (`v23_explore_answer`, `v23_explore_answer_followup`, `v23_check_streak`, `v3_post_execute_folded`, `v3_f2_chunk_merge_guide`, `v3_full_write_patch_guide`, `C.2`, `D.1`, `B.1`) were zero-LLM local rules (e.g., `T0226` carries explicit `"Do not edit any files yet"` so `writes_banned=True` resolves `"answer"` locally without calling the aux LLM; Claude Code `finish` semantic check had not yet been wired via `whole_step`).

---

## 2. Historical Per-Task Honest A/B Results (Pre-Overhaul Zero-Block V30)

### 2.1 Claude Code (`claude 2.1.358`, `deepseek-flash[1m]`, `--effort medium`, `timeout=480s`)

| Task | Modality | Exit (`obs/act`) | Wall Clock (`obs → act`) | Baseline_Tokens | Active_Main_Tokens | Active_Aux_DeepSeek_Tokens | Net_Savings_Pct | Pass_Baseline / Pass_Active | Fail_Open | Max Hook Latency | Delivery Status | Observed Pre-Overhaul V30 Triggers (Active) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :--- | :--- |
| `T0001_autoapprover` | Design Q&A (rubric) | `0 / 0` | `172.7s → 164.1s` | 49,159 | 45,709 | 0 | -7.0% | PASS / PASS | 0 | 661.2 ms | **0 delivered** | None (clean passthrough on pure Q&A) |
| `T0017_fight-ai` | Full-stack fix (objective) | `0 / 0` | `406.6s → 282.9s` | 9,675,749 | 3,471,086 | 0 | -64.1% | PASS† / PASS† | 0 | 1302.0 ms | **0 delivered** | `F.4` observe only (no active prompt or fold delivered) |
| `T0226_rbtree-lab` | Read-only C audit (rubric) | `0 / 0` | `376.3s → 252.4s` | 4,639,351 | 906,606 | 0 | **-80.5%** | PASS / PASS | 0 | 749.6 ms | **Intervention delivered** | `C.2`, `v23_explore_answer`, `v23_explore_answer_followup`, **`v3_post_execute_folded` (`updatedToolOutput`, withdrawn in revised V30)** |
| `T0294_invertix-take-home` | 1,957-file Python fix (objective) | `0 / 0` | `424.0s → 260.5s` | 4,592,387 | 4,239,156 | 0 | **-7.7%** | FAIL‡ / FAIL‡ | 0 | 497.5 ms | **Intervention delivered** | `v23_check_streak` (×2, ACKed); -38.6% wall time |
| `T0421_klassekart` | React feature + algo (objective) | `124 / 124` | `480.5s → 480.4s` | 2,566,771 | 4,320,595 | 0 | +68.3% | FAIL / **PASS** | 0 | 549.8 ms | **Intervention delivered** | `v23_check_streak` (×3, ACKed); passed hidden algo test where baseline failed |
| **Canary5 Total (5 tasks)** | — | — | `1860.1s → 1440.3s` | **21,523,417** | **12,983,152** | **0** | **-39.7%** | **3/5 → 4/5** | **0** | 1302.0 ms | 3 delivered / 2 zero-delivery | *Delivered-intervention 3-task subtotal: `11,798,509 → 9,466,357` (-19.8%)* |

*Completed `rc=0/0` subset (4 tasks: `T0001`, `T0017`, `T0226`, `T0294`): `18,956,646 → 8,662,557` = **-54.3%** net tokens (includes 0-delivery pairs for `T0001` & `T0017`).*

### 2.2 Windows DSH (`dsh-0.2.3-alpha.3`, `deepseek-flash`, `--permission-mode danger-full-access`, `timeout=420s`)

| Task | Modality | Exit (`obs/act`) | Wall Clock (`obs → act`) | Baseline_Tokens | Active_Main_Tokens | Active_Aux_DeepSeek_Tokens | Net_Savings_Pct | Pass_Baseline / Pass_Active | Fail_Open | Max Hook Latency | Delivery Status | Observed Pre-Overhaul V30 Triggers (Active) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :--- | :--- |
| `T0001_autoapprover` | Design Q&A (rubric) | `0 / 0` | `136.4s → 179.8s` | 132,530 | 46,728 | 0 | -64.7% | PASS / PASS | 0 | 1.2 ms | **0 delivered** | Clean passthrough (no intervention delivered) |
| `T0017_fight-ai` | Full-stack fix (objective) | `0 / 0` | `191.6s → 215.3s` | 3,676,941 | 2,994,898 | 0 | -18.5% | PASS† / PASS† | 0 | 1734.9 ms | **0 delivered** | `F.4` observe only (no intervention delivered) |
| `T0226_rbtree-lab` | Read-only C audit (rubric) | `0 / 0` | `149.7s → 105.2s` | 543,879 | 434,388 | 0 | -20.1% | PASS / PASS | 0 | 742.3 ms | **0 delivered** | `F.1` observe only (no intervention delivered, with a -29.7% observed wall-clock change) |
| `T0294_invertix-take-home` | 1,957-file Python fix (objective) | `124 / 124` | `420.4s → 420.4s` | 3,598,444 | 1,777,867 | 0 | **-50.6%** | FAIL‡ / N/A‡ | 0 | 3433.6 ms | **Intervention delivered** | `v23_check_streak` (ACKed) |
| `T0421_klassekart` | React feature + algo (objective) | `124 / 124` | `420.4s → 420.4s` | 4,065,107 | 3,473,633 | 0 | **-14.6%** | FAIL / **PASS** | 0 | 330.0 ms | **Intervention delivered** | `v3_full_write_patch_guide` (ACKed; disabled in revised V30); passed hidden algo test where baseline failed |
| **Canary5 Total (5 tasks)** | — | — | `1318.5s → 1341.1s` | **12,016,901** | **8,727,514** | **0** | **-27.4%** | **3/5 → 4/5** | **0** | 3433.6 ms | 2 delivered / 3 zero-delivery | *Delivered-intervention 2-task subtotal: `7,663,551 → 5,251,500` (-31.5%)* |

#### Transparent Disclosure of Test-Environment Notes & Earlier Round Anomalies
- **† `T0017_fight-ai` `.pyc` copy artifact**: Our harness's `copytree(..., ignore=__pycache__, *.pyc)` omitted 10 pre-existing `.pyc` files listed in `W0/tree_sha256.json`, which initially triggered identical `prohibition_violation(10)` on all 4 arms (`observe` and `active` on both hosts). Restoring those 10 unmodified `W0` `.pyc` files before invoking `tools/rq4-factory/content_judges.py:evaluate_task_artifact` yielded `binary=True / obj=pass / prohib=False(0)` on all 4 arms.
- **‡ `T0294_invertix-take-home` sandbox layout & Windows `MAX_PATH`**: Both Round 2 `T0294` runs executed before we flattened `W0/workspace` to the top sandbox level (`observe` got `obj=fail` on both hosts; DSH `active` actually bootstrapped `.venv/` with `uv`, causing `content_judges.py`'s `shutil.copytree` to hit Windows `MAX_PATH` inside `.venv/lib/python3.13/site-packages/jupyterlab/...`). Also, in an earlier DSH Round 1 run *without* `--permission-mode danger-full-access`, Windows sandbox ACL (`SetNamedSecurityInfoW Win32 5`) blocked shell execution and produced `2,808,953 → 4,107,067` (+46.2%); once `--permission-mode danger-full-access` was enabled (matching `tools/rq4-runner/harness_launchers.py`), DSH `T0294` dropped to `3,598,444 → 1,777,867` (**-50.6%**).
- **Hook timeout headroom proven essential**: Real max hook latencies reached `2,387 ms` (Claude Code `T0017`) and `3,434 ms` (DSH `T0294`). Raising `DEFAULT_HOOK_TIMEOUT_MS` / `dsh_plugin` `hook_timeout_ms` floor to `7,000 ms` kept `Fail_Open_Count = 0` across all 24 runs.

---

## 3. Historical Dedicated Subagent & Agent Team Verification (`Test B1` & `Test B2`)

### 3.1 `Test B1` — Real-Machine Explicit 2-Subagent Dispatch (`T0226_rbtree-lab` codebase, Pre-Overhaul V30)

Prompt explicitly instructed both hosts to spawn 2 parallel subagents (Subagent A: memory ownership & overwrite leaks; Subagent B: deletion, successor splice & NULL/double-free paths) without editing files.

| Host | Arm | Exit | Wall Clock | Main Tokens | Subagent Tokens (`files`) | Subagent Share | Total Tokens (Honest) | Aux Tokens | Fail Open | Hard Blocks | Delivery Status & Observed Subagent Behavior |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| **Claude Code** | `observe` | `0` | `311.3s` | 107,532 | 2,720,195 (`2`) | **96.2%** | 2,827,727 | 0 | 0 | 0 | Baseline; 2 independent child `actor_id` scopes, 0 `foreign_actor`, PASS rubric |
| **Claude Code** | `active` | `0` | `463.5s` | 130,815 | 3,329,365 (`2`) | **96.2%** | 3,460,180 | 0 | 0 | 0 | **Intervention delivered**: `SubagentStart` hints injected; observed subagent requests changed `48 → 41 (-14.6%)`; Round 1 subagent `a3ca0ae7` independently received & ACKed `C.2 remind_post`; PASS rubric |
| **Windows DSH** | `observe` | `0` | `121.6s` | 657,918 | 680,773 (`2`) | **50.9%** | 1,338,691 | 0 | 0 | 0 | Baseline; recursive `parentSession` logs discovered & summed by `usage.py` |
| **Windows DSH** | `active` | `0` | `144.7s` | 551,869 | 791,875 (`2`) | **58.9%** | 1,343,744 | 0 | 0 | 0 | **Intervention delivered**: Main tokens `-16.1%`; `v23_explore_answer` ACKed; Round 1 child subagent independently received & ACKed `C.2 remind_post` (total 809,054 tok = 156,920 main + 652,134 subagents, 80.6% share) |

**Critical Accounting Proof**:
- Without our `usage.py` fixes (`CLAUDE_CONFIG_DIR` + `subagents/agent-*.jsonl` + Agent Team discovery on Claude Code, and recursive `parentSession` sibling discovery on DSH), `SUBAGENT_B1` would have under-reported token usage by **96.2%–97.7%** on Claude Code and **50.9%–80.6%** on DSH.
- Pre-overhaul `SUBAGENT_B1` `active` used `+22.4%` (Claude) / `+0.4%` (DSH) tokens. In those runs, child scopes ran structural `C.2`/`F.4` checks without the `delegated_prompt` handoff for per-subagent `explore`/`finish` levers. Part B describes the revised V30 handoff.

### 3.2 Historical `Test B2` & Live Daemon Protocol E2E (`v30_plugin_protocol_e2e.py`, Pre-Overhaul V30)

Recorded against the **pre-overhaul** `W1-MATURE-V30` daemon (`0 BLOCK_PRE`, `enable_post_execute_folding=True`) over Windows named pipe (`0.044 ms` probe latency via `win_compat.probe_windows_named_pipe`), driving both `hook_client.py` (`python -S -I -X utf8`) and `dsh_bridge.py` (v=2 JSON-line frames):

- **Pre-overhaul multi-turn zero hard blocking (`C1`)**: Turn 1 `"先别改，先分析 calc.py 的 bug"` + 3× duplicate `Read(calc.py)` (`A.1 = OBSERVE_ONLY`) → Turn 2 `"行，继续吧，把 bug 修掉并跑 pytest 验证"` + `Edit(calc.py)` → **0 `BLOCK_PRE`, 0 `permissionDecision: "deny"`**. *(In revised V30, Turn 1 duplicate `Read` remains `A.1 = OBSERVE_ONLY`, Turn 2 `"行，继续吧，把 bug 修掉..."` lifts the `no_write` ban cleanly via the dual-intent checklist + `user_bans`, and `E.2` applies the revised scoped retry rule.)*
- **Pre-overhaul dual-host lossless folding `B2-1` (`C2` & `D1`) — WITHDRAWN IN REVISED V30**:
  - Under the pre-overhaul preset, Claude Code `PostToolUse(Bash)` folded 27,039 chars → 5,692 chars (-78.9%) via `updatedToolOutput` and DSH folded 27,039 chars → 5,711 chars (-78.9%) via `deterministic_log_fold`.
  - **In revised `W1-MATURE-V30`, all default output folding/rewriting is withdrawn** (`enable_post_execute_folding = False`, `enable_exact_repeat_pointer_replacement = False`, `enable_selective_append_narrowing = False`) to uphold the project's non-truncation boundary (`facts.md` §5).
- **Pre-overhaul subagent dispatch & lifecycle (`C4` & `B2`)**: Verified non-blocking `additionalContext` for small tasks (`F.3`), duplicate dispatch (`D.1`), `SubagentStart` scoping reminder, observe-only `TeammateIdle`/`TaskCompleted`/foreign `SubagentStop`, DSH `agent/pre-step` `delegated_prompt` binding, and `fail_open_count = 0`. *(The pre-overhaul keyword-based drift heuristic has been completely removed in revised V30.)*

---

## 4. Historical Pre-Overhaul Verification Snapshot

| Check (Pre-Overhaul Baseline Snapshot) | Command / Target | Result |
| :--- | :--- | :--- |
| Pre-overhaul 15-suite `pytest` regression | `test_claude_online`, `test_dsh_adapter`, `test_dsh_bridge_protocol`, `test_v30_savings_preset`, `test_online_runtime`, `test_staged_levers`, `test_staged_finish`, `test_w1_mature_v29`, `test_user_plugin_usage`, `test_win_compat`, `test_user_plugin_*` | **611 passed, 0 failed** *(pre-overhaul snapshot)* |
| `ruff check` across 13 whitelist Python files | `py -3.13 -m ruff check ...` | **All checks passed (0 errors)** |
| TypeScript check on `src/harness/dsh_plugin/index.ts` | `tsc --noEmit --strict` | **0 errors** |
| Windows 3-host silent smoke (`tools/eval_demo/win_e2e_smoke.ps1`) | `pwsh -NoProfile -File tools/eval_demo/win_e2e_smoke.ps1` (and PS 5.1) | **Exit 0** |
| Canary5 portable zip bundle (`verify_canary5_bundle.py`) | Unpacked in `C:\Temp\canary5_check` + `--zip` check | **Exit 0** (`37.75 MiB`, 5 tasks, 2 pricing files, 3,234 SHA256-verified files, 0 machine-path leaks) |

---

# Part B. Revised `W1-MATURE-V30` Policy Contract (2026-12-26 Overhaul)

> **Status**: Implementation & regression hardening in progress on `feat/v30-savings-and-ab-eval` (post-PR #215 merge). **Fresh real-machine A/B evaluation is PENDING after Wave 3 verification** — no new Canary5 or Subagent token numbers are claimed below.

## 5. Summary of Locked Policy & Architectural Changes

### 5.1 Zero Output Folding / Zero Tool-Output Rewriting (`B2-1` Withdrawn)
- Upholds the historical hard boundary (`facts.md` §5: never fold or truncate tool output).
- `W1-MATURE-V30` explicitly disables all three post-execute shaping controls:
  - `enable_post_execute_folding = False` (Claude Code emits zero `updatedToolOutput`; DSH emits zero `deterministic_log_fold` / `replacement_content` / spill files)
  - `enable_exact_repeat_pointer_replacement = False`
  - `enable_selective_append_narrowing = False`
- Out-of-band F.2/F.4/C.2 guides are also turned off on V30 (`enable_f2_chunk_merge_guide = False`, `enable_full_write_patch_guide = False`, `enable_stagnation_breaker = False`; PR #215's out-of-band `sessions.py` >12k F.4 prompt and unconditional turn-1 `"make the requested change"` steering are disabled on V30).

### 5.2 Revised 13-Subtype Action Table (`W1_MATURE_V30_ACTIONS`)

| Subtypes | Revised V30 Action | Policy Contract & Guardrails |
| :--- | :---: | :--- |
| **`A.1`** (duplicate read / repeat execution) | **`OBSERVE_ONLY`** | Strictly zero intervention on V30 in both `full` and `local_only` modes (PR #215's forced `A.1 = BLOCK_PRE` override in `user_plugin/policy.py` is removed for V30 based on resolved `stage25_variant`, while genuine historical V29 active retains its legacy behavior; `staged_levers.finish_reminder` is reclassified from `A.1` to `E.1` on V30 so A.1 has genuinely zero interventions). |
| **`B.1`** (no-op write), **`C.1`** (blind retry after deterministic failure), **`C.2`** (proven infeasible path) | **`BLOCK_PRE`** | Requires deterministic proof, including a disk-verified `noop_write_proof` for B.1 on Claude, Codex, and DSH. `FIRST_GENUINE_RETRY` applies under the configured balance rules. Zero `CANCEL_IN_FLIGHT`. |
| **`E.2`** (explicit user constraint violation) | **`BLOCK_PRE`** | Uses `may` wording. `allow_e2_retry_release = True` permits at most one qualifying retry per `(turn, constraint_id)`. Cross-run workspace isolation is exempt from release. |
| **`D.1`**, **`E.1`**, **`E.3`** | **`REMIND_POST`** | Non-blocking soft reminders; all heuristic advisory wording includes `may`. |
| **`F.3`** (unnecessary small subagent dispatch), **`F.6`** (inefficient verification, online LLM off by default) | **`GUIDE_POST`** | Non-blocking guidance (`F.3` advisory includes `may` and skips when user explicitly asked for subagents). |
| **`F.1`**, **`F.2`**, **`F.4`** | **`OBSERVE_ONLY`** | Preserves V28/V29 large-sample findings. |

*Frozen historical presets `W1-MATURE-V26` through `W1-MATURE-V29` keep 100% unchanged actions, templates, and protocol digests.*

- **E.2 retry evidence by host.** The full delivery path requires a confirmed receipt and a distinct decision batch. The turn window (`_Window`) tracks seen decision batches across all tool calls that supply batch metadata. A known same-batch or same-model-decision retry remains blocked. Claude and Codex plugin hooks can use a bound `written` ACK. For plugin hosts without reliable batch metadata, the `written` receipt confirms the denial response was written and gives lower assurance that the model saw it and retried in a later batch.
- **B.1 byte fidelity and edit validation.** A stable disk snapshot must decode as UTF-8 without a BOM. The full-write comparison preserves exact bytes and newlines, so a normalized `Read` response cannot justify blocking a CRLF-to-LF conversion. `Edit` and `MultiEdit` validate each replacement in order, including identical old and new strings. Each old string must occur, and must occur exactly once unless `replace_all` is enabled. The final result must match the disk contents exactly. Valid proof includes `disk_verified`, `request_digest`, and `source_id`.
- **Local-only preset identity.** V30 runs resolved in `local_only` mode report `RQ5-V30-LOCAL` as the effective preset and disable online semantic providers. The `full` mode uses `W1-MATURE-V30`.

### 5.3 Subtype-Specific Ultra-Short `BLOCK_PRE` Wording (62–77 chars, `<= 160` chars Guaranteed)
- Controlled by opt-in `OnlinePolicyConfig.v30_specific_block_wording = True` on V30 (`False` on V26–V29).
- Eliminates vague shared boilerplate (`"prior result stays in current context"` / non-`may` E.2 text); every subtype emits distinct ultra-short copy that stays `<= 160` characters even with `"(already blocked once)"` and a 32-char reference:
  - **`B.1`** (62 chars): `Policy block (not tool error): write makes no change; move on.`
  - **`C.1`** (69 chars): `Policy block (not tool error): same call failed; change inputs first.`
  - **`C.2`** (77 chars): `Policy block (not tool error): prior step proved infeasible; try another way.`
  - **`E.2` with safe hint (`<= 40` chars)**: `Policy block (not tool error): may violate user constraint ({hint}); verify first.`
  - **`E.2` fallback (75 chars)**: `Policy block (not tool error): may violate a user constraint; verify first.`
  - **`E.1` / `E.3`** (if ever blocked, 72 / 74 chars): distinct short wording containing `may`.

### 5.4 Authoritative Dual Intent Checklists & Scoped Multi-Turn Ban Lifting
- Single lightweight async auxiliary call (`_REQUEST_KIND_PROMPT_V30`, leaving `_REQUEST_KIND_PROMPT_V29` untouched) maintains both:
  - **Positive checklist**: `kind` (`change` / `answer` / `unclear`), `first`, `items` (`<= 8`), preserving `active_goal` separately from `latest_user_message` on short approval/continuation follow-ups (`"行，修吧"`, `"行，把 bug 修掉"`, `"go ahead and fix it"`).
  - **Negative checklist & scoped lifts**: `constraints` (`<= 6` summary strings), `lifted_constraint_ids`, `lifted_scopes` (strictly within `{"no_write", "no_exec", "forbidden_path"}`), and `turn_relation`.
- Every deterministic `Ban` carries a stable `constraint_id` and `scope`; `filter_lifted_bans()` lifts **only** matching IDs/scopes (e.g., lifting `no_write` keeps `no_exec` and `forbidden_path` intact; empty/missing/timed-out LLM responses, delegated prompts, tool outputs, and synthetic echoes never clear standing user bans).
- Async prefetch is keyed by `(generation, request_epoch, prior_snapshot_digest, latest_message)`, committed monotonically by `(request_epoch, revision)` so late older turns never overwrite newer turns, and never triggers duplicate synchronous fallback calls when already inflight.
- In plugin `full` mode, `_BoundedF6Client` and `_BoundedIntentProvider` use a worker that copies the caller's `contextvars` and runs the real provider inside that context. The active attempt sink and router remain available to the worker for attempt IDs and usage attribution.

### 5.5 Subagent Dispatch Governance (Zero Keyword Lists) & Host-Specific Installer
- **Zero hardcoded drift keyword lists**: `_DRIFT_KEYWORDS`, `_DRIFT_KEYWORD_PATTERNS`, `_check_intent_drift`, `_significant_tokens`, `_STOPWORDS` (in `claude_online.py`) and `_DISPATCH_EXTRA_TERMS` + all token-disjointness drift heuristics (in `staged_levers.py`) are completely deleted.
- Main-agent `Agent`/`Task` dispatches use structural checks in `PreToolUse` (duplicate dispatch and `F.3` single small task) and, when enabled, semantic alignment against the two checklists. The caller waits up to `800 ms` for semantic alignment and proceeds on timeout. The plugin shares one `SubagentSemanticBudget` across the root session's scopes, with up to 6 calls and at most 2 in flight. A worker retains its slot until it finishes, including after the caller times out. Heuristic advisories carry `may`.
- **Atomic `SubagentStart` correlation and parent bans.** A pending dispatch can be claimed by only one child agent under the registry lock. Correlation requires a matching `parent_tool_use_id`/`dispatch_call_id` or a confirmed `agent_id`. A host-supplied `delegated_prompt` can also bind directly to the identified child. The handoff installs the correlated parent `Ban` objects in the child Governor for E.2 enforcement and supplies the delegated prompt and constraint summaries to the staged levers.
- **Host-specific installer and ownership-safe uninstall (`src/harness/user_plugin/installer.py`).**
  - Split `HOOK_EVENTS` into `CLAUDE_HOOK_EVENTS` (10 events: 6 common + `SubagentStart`, `SubagentStop`, `TeammateIdle`, `TaskCompleted`, with `TeammateIdle`/`TaskCompleted` omitting `matcher` per Claude Code docs) and `CODEX_HOOK_EVENTS` (6 common events only — zero Claude lifecycle leakage into Codex).
  - Claude, Codex, and DSH uninstall remove an entry only when the manifest verifies TokenGuard ownership and the config path matches. The unmodified entry must occur exactly once. Uninstall preserves entries with uncertain ownership, path mismatches, modifications, or duplicates and emits a manual-review warning when it detects such a candidate.

### 5.6 Pending Post-Wave-3 Validation Plan
After Wave 2 and Wave 3 code verification, full automated `pytest`, `ruff`, and `tsc` suites, and protocol E2E tests pass, Part C will record a **fresh real-machine Canary5 + Subagent A/B evaluation** of the revised `W1-MATURE-V30`, with delivery status and full auxiliary and subagent token accounting.
