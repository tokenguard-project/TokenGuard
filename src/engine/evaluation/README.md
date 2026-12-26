# RQ1 offline evaluation

The evaluation CLI reads frozen traces and judges them at two timings: once
before each tool call runs, on the visible prefix only, and once after the
trace completes, on the complete graph. The counting unit is the union of tool
calls and model calls (one model call = one original Agent message). A unit
is detected when either timing flags it, and it is counted once. The CLI never
executes a recorded command and never loads author labels during
normalization or replay.

```powershell
py -3 -m src.engine.evaluation.cli prepare-current-profile `
  --old-profile-dir D:/work/benchmark-profile/20261010-eval-profile `
  --usage-csv D:/work/benchmark-profile/rescreen-1011/traces.csv `
  --out D:/work/benchmark-profile/rq1-current-profile

py -3 -m src.engine.evaluation.cli normalize `
  --profile-dir D:/work/benchmark-profile/rq1-current-profile `
  --out D:/work/benchmark-profile/20261016-rq1/batches/current-001/normalized

py -3 -m src.engine.evaluation.cli replay `
  --input D:/work/benchmark-profile/20261016-rq1/batches/current-001/normalized `
  --mode full `
  --out D:/work/benchmark-profile/20261016-rq1/batches/current-001/run-001

py -3 -m src.engine.evaluation.cli score `
  --input D:/work/benchmark-profile/20261016-rq1/batches/current-001/normalized `
  --predictions D:/work/benchmark-profile/20261016-rq1/batches/current-001/run-001/predictions.jsonl `
  --annotations D:/work/benchmark-profile/20261016-rq1/batches/current-001/annotations/final.jsonl `
  --out D:/work/benchmark-profile/20261016-rq1/batches/current-001/run-001
```

`normalize` consumes `traces.csv`, `calls.jsonl`, selected GitHub raw references,
and the APB source files under `input/apb/`. It writes an input manifest with
content hashes, ordered `events.jsonl`, `call_map.jsonl`, `unit_map.jsonl`,
`trace_index.jsonl`, coverage, and per-trace gaps. A blocked trace prevents
scoring. A partial source format remains usable when its ordered calls are
replayable; missing arguments, returns, and truncated results are listed per
call in `gaps.jsonl` and remain visible in coverage.

`unit_map.jsonl` has one row per unit. Tool rows keep the frozen `call_id`,
and their request node and result nodes belong to them. Model rows use
`message_id` (`model:<trace_id>:m<message index>`) as their `call_id`. Message
identity is the Claude `message.id`, the Codex run of assistant response items
between two model inputs, the SpecStory Agent turn, the APB message index, or
the Tau message index; text segments of one message map to one unit. An Agent
message holding only tool requests is still a unit; no text node is invented
for it (`unit_note`). Normalized inputs of schema 1 (tool calls only) are
rejected.

`replay --mode full` requires the configured analysis provider and an enabled
intent judge. Provider/model/timeout, the optional `ANALYSIS_THINKING` switch,
and prompt-logic fingerprints are recorded; the API key is never written.
`--mode structure-only` is a development check and cannot produce the main
table; it can be scored only with `TEST_ONLY` labels.

- `pre_predictions.jsonl`: one row per tool call, judged before it runs, with
  its prefix hash and request counts.
- `post_predictions.jsonl`: one row per trace. Every `tool_execution` and
  `llm_decision` node is a candidate (replayed nodes carry no costs).
  E.1 covers state-changing actions and proven user-visible Agent text
  (`visible_text`), skipping reads, checks and no-change calls without requests
  or escalation; C.2 (`E-r2:v1`) retains its separate three-question route.
  Each judgment sees only records before its node, and one intent model per trace
  cuts checklists at each candidate. Structural facts keyed on result nodes
  (`zero_info_repeat`) are kept as hits of their tool unit.
- `predictions.jsonl`: the merge, one row per unit, with every hit, both
  timings' verdicts, and a display category taken from the earliest hit.
- `run_stats.json`: per trace and timing, provider requests, time, and verdicts
  by layer.

A timeout remains a per-unit abstention; systemic provider/configuration errors
mark the run incomplete. An interrupted replay resumes under the same
fingerprint: complete pre rows and complete post traces are reused.
Long traces checkpoint every 200 new calls or 10 minutes when a new prediction arrives.
`replay --response-cache DIR` optionally reuses model answers for identical requests; the two consistency-check passes must not share a cache directory.

`score` accepts a complete full-mode run and one finalized annotation per unit.
Structure-only runs accept `TEST_ONLY` annotations for pipeline smoke checks.
Annotation rows use this contract:

```json
{"call_id":"trace-m0001c00","unit_kind":"tool","y":1,"finalized":true,"label_status":"author_Y","annotation_ref":"resolved_links.jsonl:8"}
{"call_id":"model:trace:m0002","unit_kind":"model","y":0,"finalized":true,"label_status":"author_Y","annotation_ref":"annotation_manifest.json"}
```

`author_Y` identifies an author's finalized labels; `model_Y` identifies finalized
model labels. Both are eligible for full-mode main tables, and metrics/reports
preserve the actual label source. `y` must be the corresponding binary unit-level label. Dataset `final_label`, step
feedback, and screening reasons are not substitutes for `y`. Abstentions remain
in the denominator and count as missed detections. Scoring writes `metrics.json`
(with a `by_unit_kind` breakdown), `report.md`, `fp_review.jsonl`, and
`fn_review.jsonl`; review rows carry both timings' evidence and start with
empty review fields that never change the original matrix.

To prepare model annotation materials and three link templates (this command does
not call a model):

```powershell
python tools/rq1/report_results.py annotations --input work/normalized --screening work/screening.jsonl --annotations-dir work/annotations --label-source model
```

Fill `model_pass1_links.jsonl`, `model_pass2_links.jsonl`, and
`model_final_links.jsonl` from the templates, then rerun the same command to
produce `final.jsonl`. The first two files represent independent readings: their
feedback IDs and row counts may differ from the materials; final links must match
the materials exactly. All link rows require a boolean `related`. Any `pending`
row blocks final labels and agreement; pre-discussion `unresolved` is a completed
empty judgment, while final `unresolved` blocks final labels.

Shared materials and templates extend when subsequent parts are supplied with
`--screening`; existing link files must also cover the added feedback. For traces
absent from existing materials, supply `--screening` even when no feedback was
found, so absence can be verified. With sub-batches, use `--out` for each part's
final labels and agreement. The default source remains `author`.

```powershell
python tools/rq1/report_results.py summarize --input work/normalized --run work/run --annotations-dir work/annotations --batch-id current-001 --out work/results
```

Summaries consume final labels only when the annotation manifest is `final` and
its `final_sha256` matches; otherwise they report Y incomplete. Redundancy types
use the merged prediction's `variant` and default to `tools/rq1/type_mapping.csv`
(扩充 2.1); `--type-mapping` can supply another CSV with columns
`variant,category,variant_name,basis`. Each detected unit counts once, including
TP and FP. Distinct contributing hit kinds count once each per unit in a separate
column; unmapped units are listed explicitly. `AgenticEscalation` has its own row.
`combine` accepts either finalized source and rejects selections mixing sources.

Each output directory is tied to a fingerprint. Re-running a completed matching
command is a no-op; a different input, mode, provider configuration, or score
annotation cannot replace it. Exit status 2 means inputs, provider
configuration, or the run are incomplete or invalid.

Focused checks:

```powershell
py -3 -m pytest test/engine/evaluation -q
py -3 -m pytest test/engine/balance -q
```
