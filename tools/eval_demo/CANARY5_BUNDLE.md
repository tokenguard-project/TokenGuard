# TokenGuard Canary-5 Evaluation Bundle (`tokenguard-eval-canary5.zip`)

Self-contained, cross-platform evaluation bundle containing the 5 frozen Canary-5 benchmark tasks, frozen pricing schedules, split lock metadata, and full SHA-256 checksums.

> **Do not commit the `.zip` archive to Git.** It is distributed out-of-band alongside this document and verified with [`tools/eval_demo/verify_canary5_bundle.py`](verify_canary5_bundle.py).

## Archive Integrity

| Field | Value |
| :--- | :--- |
| Archive filename | `tokenguard-eval-canary5.zip` |
| Schema version | `canary5-bundle-v1` |
| Zip size | `39,582,780` bytes (37.75 MiB) |
| Zip SHA-256 | `23ec73ddc668f50283e21f0f30d5b91fb10754641f11c6605c0f1d6bb3e9439f` |
| Files in archive | `3,235` (`3,234` listed in `SHA256SUMS.txt` + `SHA256SUMS.txt`) |
| Scrubbed metadata entries | `0` (source registry and task metadata JSONs contained zero machine-specific absolute paths; raw bytes preserved) |
| Build determinism | Fixed zip timestamp `(2026, 12, 25, 0, 0, 0)`, sorted POSIX entries, `ZIP_DEFLATED` level 6 |

## Bundle Directory Layout

Extracting `tokenguard-eval-canary5.zip` produces a flat bundle root (no extra wrapper directory):

```text
<bundle-dir>/
├── SHA256SUMS.txt                       # 3,234 entries, "<sha256>  <posix-rel-path>" (LF)
├── manifest.json                        # Bundle metadata, task inventory, scrubbed_entries
├── split_lock.json                      # Frozen split lock covering all 5 Canary-5 tasks
├── pricing/
│   ├── pricing_v2_ds_public_peak.json   # Frozen DeepSeek public peak pricing (v2_ds_public_peak)
│   └── pricing_v2_ds_public_offpeak.json# Frozen DeepSeek public off-peak pricing (v2_ds_public_offpeak)
└── tasks/
    ├── T0001_autoapprover/
    │   ├── W0/
    │   │   ├── prompt_R.md              # Task prompt (verified against judge_spec.prompt_r_sha256)
    │   │   ├── tree_sha256.json         # Per-file SHA-256 manifest for W0/workspace/
    │   │   ├── w0_manifest.json         # Task metadata and origin info
    │   │   └── workspace/               # Clean initial repository snapshot
    │   └── judge_pkg/
    │       ├── judge_spec.json          # Evaluation mode, prohibitions, prompt/commit hashes
    │       ├── four_mock_receipt.json   # Pre-verified 4-mock receipt (passed: true)
    │       ├── hidden_tests/            # Hidden evaluator bindings / checks
    │       └── mocks/
    │           ├── empty/
    │           ├── golden/
    │           ├── prohibition/
    │           └── wrong/
    ├── T0017_fight-ai/
    ├── T0226_rbtree-lab/
    ├── T0294_invertix-take-home/
    └── T0421_klassekart/
```

## Included Canary-5 Tasks & Sizes

| Task ID | Eval Mode | Artifact Modality | Total Files | `W0/` Files | `judge_pkg/` Files | Uncompressed Bytes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `T0001_autoapprover` | `rubric` | `final_response` | 20 | 4 | 16 | 13,743 |
| `T0017_fight-ai` | `objective` | `response_plus_diff` | 1,083 | 217 | 866 | 37,661,118 |
| `T0226_rbtree-lab` | `rubric` | `final_response` | 89 | 18 | 71 | 3,676,739 |
| `T0294_invertix-take-home` | `objective` | `code_diff` | 1,957 | 391 | 1,566 | 24,641,842 |
| `T0421_klassekart` | `objective` | `code_diff` | 81 | 16 | 65 | 594,612 |
| **Total (5 tasks)** | — | — | **3,230** | **646** | **2,584** | **66,588,054** |

Plus 4 top-level/pricing files (`manifest.json`, `split_lock.json`, `pricing/pricing_v2_ds_public_peak.json`, `pricing/pricing_v2_ds_public_offpeak.json`) and `SHA256SUMS.txt` (`3,235` archive entries total).

> **Note on bytecode cache files (`T0017_fight-ai`):** The exporter intentionally omits `__pycache__/` and `*.pyc` files for cross-platform portability (11 `.pyc` files from `W0/workspace/db/alembic/**/__pycache__/` and 44 matching copies inside `judge_pkg/mocks/*/workspace/`, 55 files total). `verify_canary5_bundle.py` allows those omitted cache paths when checking `W0/tree_sha256.json`, while strictly verifying every non-cache workspace file.

## Verification Commands

Requires Python 3.11+ (stdlib only, no third-party packages or API keys).

Verify the archive directly (safely extracts to a temporary directory, rejecting zip-slip, symlinks, and duplicate entries):

```bash
python -B tools/eval_demo/verify_canary5_bundle.py --zip <path-to>/tokenguard-eval-canary5.zip
```

Verify an already-extracted directory:

```bash
python -B tools/eval_demo/verify_canary5_bundle.py --bundle-dir <bundle-dir>
```

Append `--json` for compact single-line JSON output suitable for CI.

Both commands exit `0` when all checks pass and `1` otherwise. Verification checks:

1. `split_lock.json` is valid JSON and `canary_task_dirs` covers all 5 Canary-5 task IDs.
2. Both frozen pricing JSONs exist, match their expected `price_version`, and have non-empty `models`.
3. `manifest.json` exists and `task_ids` matches the 5 Canary-5 tasks.
4. For every task: `W0/` is non-empty, `prompt_R.md` matches `judge_spec.json["prompt_r_sha256"]`, `w0_manifest.json` and `judge_spec.json` and `four_mock_receipt.json` match `task_id`, `four_mock_receipt.json["passed"] is True` and matches `judge_spec_sha256`, every non-cache file in `W0/tree_sha256.json` matches its SHA-256, `hidden_tests/` is non-empty, and `mocks/{empty,golden,prohibition,wrong}` exist.
5. `SHA256SUMS.txt` is strictly formatted, contains no duplicate or unsafe paths, matches every listed file, and covers every regular file in the bundle (no unlisted extras).
6. No forbidden machine-specific absolute paths appear in root metadata, `pricing/`, `W0/` top-level metadata, or `judge_pkg/` outside `mocks/*/workspace/` (case-sensitive `/Users/` and `/home/` checks avoid false positives on REST API routes such as `/api/users/1`).

## Third-Party Usage Workflow

1. Check the zip SHA-256 against the table above (e.g., `sha256sum tokenguard-eval-canary5.zip` or `Get-FileHash -Algorithm SHA256 tokenguard-eval-canary5.zip`).
2. Run `verify_canary5_bundle.py --zip <path-to>/tokenguard-eval-canary5.zip` and confirm exit code `0`.
3. Extract the bundle into a fresh working directory (e.g., `<bundle-dir>`).
4. For each task `<task_id>`:
   - Copy **only** `tasks/<task_id>/W0/workspace/` into an isolated run directory — **do not** expose `judge_pkg/` to the agent under test (respect `isolation_prohibitions: ["no_judge_pkg_access"]`).
   - Run the agent with the exact prompt in `tasks/<task_id>/W0/prompt_R.md` and timeout `judge_spec.json["timeout_sec"]`.
   - Score artifacts after completion using `judge_pkg/judge_spec.json` and `judge_pkg/hidden_tests/`.
   - Compute USD cost with both frozen schedules under `pricing/` (`v2_ds_public_peak` and `v2_ds_public_offpeak`), reporting missing rates/logs as `null`.

## Re-Exporting the Bundle (Maintainers)

```bash
python -B tools/eval_demo/verify_canary5_bundle.py --export \
  --source-tasks-dir <tasks-dir> \
  --source-registry-dir <registry-dir> \
  --out-zip <output-zip-path>
```
