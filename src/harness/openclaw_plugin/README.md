# OpenClaw plugin: TokenReduce intervention

A typed OpenClaw plugin that gives OpenClaw the same intervention the Claude
Code route has, through host hooks and one optional tool:

1. `before_tool_call` registers the call, forwards its tool facts and asks
   the backend's gate; the shared evaluator's answer is returned to the host
   verbatim (block, one-call approval, or context for the next prompt).
2. `after_tool_call` forwards the call's result facts; it never decides.
3. `before_prompt_build` appends the operator-selected context and, when the
   run was offered the supervised tool, the Claude route's standing guidance.
4. The optional `supervised_execute` tool runs commands through the
   existing supervised executor (MCP), so an operator can cancel a running
   redundant command and have the cancellation confirmed.

Every decision and every sentence comes from the backend's shared
Planner/Store/evaluator through the authenticated bridge; the plugin holds
no rules and writes no wording of its own.

## Requirements

- OpenClaw `>=2026.9.2 <2027` (verified against 2026.9.2, commit 3928bad;
  the plugin checks the configured `hostVersion` and fails fast otherwise).
- Node.js `>=24.16.0` with TypeScript type stripping. The host itself needs
  a Node its engine range accepts.
- One npm dependency, the official MCP SDK, pinned in `package-lock.json`:
  run `npm ci` in this directory before loading the plugin.
- For `supervised_execute`: the TokenReduce backend's Python environment and
  Git Bash on the same machine. Sandboxed runs get no supervised tool.

## Telemetry export (required)

The bridge learns about a session only from that session's own telemetry:
a session counts as OpenClaw's when it arrives via OTel
(`otel_raw`/`openclaw`), a tool call binds to its trace through the
`gen_ai.tool.call.id` attribute of exactly one `openclaw.tool.execution`
span, and the intervention ledger counts only bound calls. Without
telemetry export nothing activates, gates or injects — and nothing errors:
the analysis just stays "not ready".

1. **Receiver.** The backend receives OTLP/HTTP (protobuf) trace exports at
   `POST <bridgeUrl>/v1/traces` — same host and port as the bridge, path
   `/v1/traces`, no `/api` prefix.
2. **Host configuration.** The keys live under `diagnostics.otel` in
   `openclaw.json` (key names and semantics verified against the 2026.9.2
   schema, and exercised by the real host run behind
   `test/host-contract`):

   ```json
   "diagnostics": {
     "enabled": true,
     "otel": {
       "enabled": true,
       "endpoint": "http://127.0.0.1:8000",
       "protocol": "http/protobuf",
       "serviceName": "openclaw-gateway",
       "sampleRate": 1,
       "traces": true,
       "metrics": false,
       "logs": false
     }
   }
   ```

   `endpoint` is the collector base URL (the host appends the OTLP signal
   path itself — the real run pointed it at the bare bridge URL, and the
   export landed on `/v1/traces`); `protocol` accepts only
   `"http/protobuf"`. `diagnostics.otel.tracesEndpoint` exists to override
   the endpoint for trace export only.
3. **The exporter plugin.** Configuring `diagnostics.otel` is not enough:
   the export runs in the official `diagnostics-otel` plugin
   (`@openclaw/diagnostics-otel`, installable via npm or clawhub). It must
   be installed, allowed and enabled
   (`"plugins": { "allow": ["diagnostics-otel", ...],
   "entries": { "diagnostics-otel": { "enabled": true } } }`). Otherwise the
   host logs *"diagnostics.otel is enabled but the diagnostics-otel plugin
   is not installed or not enabled; this run exports no telemetry"* and
   exports nothing. The host also requires official install/trust records
   for the plugin before the exporter may subscribe to internal
   diagnostics.

**Verification boundary.** The two free host tests (`npm test`) seed the
session and one already-bound correlation directly in the bridge database;
they never exercise telemetry export. The export path itself is evidenced
by the unit tests and by one real capture from a 2026.9.2 host
(`test/engine/agent_adapters/fixtures/openclaw_2026_9_2_graph.json`).

## Install

1. `npm ci` in this directory.
2. Point the host at it and configure it in `~/.openclaw/openclaw.json`
   (merge these keys into your own config; nothing else is changed):

   ```json
   {
     "plugins": {
       "allow": ["tokenreduce-correlation"],
       "load": { "paths": ["<absolute path to this directory>"] },
       "entries": {
         "tokenreduce-correlation": {
           "enabled": true,
           "hooks": { "allowConversationAccess": true, "allowPromptInjection": true },
           "config": {
             "bridgeUrl": "http://127.0.0.1:8000",
             "token": "<TOKEN_TOOL_OPENCLAW_BRIDGE_TOKEN of the backend>",
             "hostVersion": "2026.9.2",
             "supervised": {
               "python": "<absolute path to the backend venv python>",
               "backendRoot": "<absolute path to the TokenReduce repository>",
               "dbUrl": "<the backend's database URL>",
               "bashPath": "C:\\Program Files\\Git\\bin\\bash.exe"
             }
           }
         }
       }
     },
     "tools": { "alsoAllow": ["supervised_execute"] }
   }
   ```

   - `timeoutMs` is optional (default 5000).
   - `supervised` is optional. Without it the plugin registers no tool.
   - `supervised_execute` is an optional tool: the host sends it to the
     model only when it is allow-listed (`tools.alsoAllow` above, or your
     existing `tools.allow`). Never configure a session id: each session's
     executor is started with the host's own session id and workspace.
3. Start the backend with the same token
   (`TOKEN_TOOL_OPENCLAW_BRIDGE_TOKEN=<token>`). Without a token the bridge
   answers 503; the plugin marks itself degraded and lets actions through.

## Operator: activate, refresh, disable

Nothing is enforced until the operator activates a selection of the
session's own findings. All calls use `Authorization: Bearer <token>` under
`/api/openclaw-bridge`; the model can reach none of them.

- **Activate** (replaces the whole configuration):

  ```text
  PUT /sessions/<session_id>/intervention
  {"schema_version": "openclaw-intervention-v1", "enabled": true,
   "finding_ids": ["<finding id>", ...], "policy_revision": "<current>",
   "level": "L1".."L5", "workspace_dir": null}
  ```

  The level is required (no implicit default). Findings must belong to the
  session and the analysis must be complete at that policy revision;
  otherwise nothing is written.
  Optionally add `"balance_followup": "observe"` with an absolute
  `"followup_state_path"` to observe the one call after each block (balance
  stages 2/3, observe only: nothing is ever delivered to the model). The
  session's state file is created at activation; each user message's run
  boundary then closes its window. A retry is recognised only when the
  calls carry the session workspace.
- **Read**: `GET /sessions/<session_id>/intervention` returns the
  configuration and its status: `none`, `disabled`, `not_ready`, `stale` or
  `active`.
- **Refresh**: when a new analysis moves the revision the status becomes
  `stale`; ordinary selections stop being enforced and no stale context is
  sent. Activate again with the new policy revision; new findings are never
  added implicitly. Confirmed cancellations stay in force.
- **Disable**: `PUT` with `"enabled": false`. The configuration and every
  confirmation are kept for audit; nothing is enforced.
- **Cancel a running supervised command**:

  ```text
  POST /sessions/<session_id>/supervised-cancel
  {"schema_version": "openclaw-supervised-cancel-v1", "tool_call_id": "<host call id>"}
  ```

  Allowed only while the configuration is active, for a call that started a
  supervised execution and whose command is one of the selected findings
  (and a kind that may be cancelled in flight). The executor terminates only
  that execution's own process tree; once termination is proven the
  cancellation is confirmed, and the next call repeating that command is
  blocked with the confirmed-cancel text. A native `exec` is never
  cancellable.

## What each hook does

- `before_tool_call`: `POST /correlations` (host session and call id only),
  pending health report, `POST /sessions/<id>/tool-events` (tool name,
  params, host order, workspace), then `POST /sessions/<id>/tool-check`.
  The reply is used verbatim: deny → `{block, blockReason}`; ask →
  `requireApproval` for this call only (allow-once/deny); annotate → the
  text is queued for the next prompt; allow/unsupported → no reply.
- `after_tool_call`: `POST /sessions/<id>/tool-events` with the before
  event's workspace facts (workspace, tool kind, input kind — repeated so
  the backend sees one identity per call) plus status, exit code, duration,
  output and error. Two refusals are expected, not errors: when the backend
  has no open correlation for the call (`OPENCLAW_TOOL_EVENT_CORRELATION_REQUIRED`,
  because the before hook's registration degraded) or only a terminal one
  (`OPENCLAW_TOOL_EVENT_CORRELATION_TERMINAL`, an expired or failed record),
  the hook counts it in `droppedAfterEvents()` (`count` in total, `recent`
  = the last 50 `{toolCallId, code}`) and moves on; any other 422 still
  fails fast as a protocol error.
- `before_prompt_build`: `GET /sessions/<id>/context`. `prompt` →
  `appendContext` (plus queued annotations); `not_ready`/`empty` → none;
  `error` → the hook throws with the backend's code. If the run was offered
  `supervised_execute`, the Claude route's standing guidance goes, verbatim,
  to `appendSystemContext`.
- `before_agent_run`: `POST /sessions/<id>/user-turns` with the session id
  only (no prompt or messages). It observes and never gates the run: a
  missing session id, a transient failure or a protocol error only marks
  the plugin degraded.
- `agent_end` / `session_end` / `gateway_stop` (only with `supervised`):
  close that session's (or every) supervised connection.

Transient backend failures (timeout, network error, 502/503/504) mark the
plugin degraded (`degradedReason()`) and let the agent continue. Protocol
errors (401, 422, unknown reply shape) and a missing host identity fail
fast with a coded `OpenClawPluginContractError`; they are never turned into
"allow".

## Host behaviour this relies on (observed on 2026.9.2)

- `requireApproval` is unavailable in non-interactive runs
  (`openclaw agent --local`): the tool does not run and the model gets the
  host's error. Use L3 only where an approval surface exists.
- Code-mode `exec` and `exec` on another host or directory are reported as
  unsupported; they are never gated as shell commands.
- The host calls the plugin's `register()` more than once per process; the
  supervised connections are therefore shared at module level.

## Correlation expiry

A pending call expires when its deadline passes, and the recorded events
set that deadline:

- **before** (and no after yet): the call is running, so its deadline
  becomes a 24-hour hard cap — a command that legitimately runs longer
  than 5 minutes is not dropped mid-run, and only a crashed host's record
  reaches the cap;
- **after**: the 5-minute binding window restarts from that moment;
- **no events**: the original 5-minute window from registration.

A bound call keeps its deadline.

## Tests

- `npm test`: every free test: offline unit tests plus the two real-host
  tests (`openclaw_intervention_host_contract`, `intervention_cycle`), which
  run the pinned host with a local scripted model and need
  `OPENCLAW_2026_9_2_ROOT` (a directory whose `node_modules` holds
  openclaw@2026.9.2 and the MCP SDK) and `OPENCLAW_NODE`; they fail loudly
  without them. `test:host-free` runs just those two.
- `test:host-contract` calls a real, paid model and is never part of
  `npm test`.

## Uninstall

Remove the `tokenreduce-correlation` entries (and `supervised_execute` from
your tool allow list) from `openclaw.json`, then delete this directory.
Closing a session or stopping the gateway ends the plugin's supervised
processes; the plugin never edits host configuration files itself.
