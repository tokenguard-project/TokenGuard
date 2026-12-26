import * as fs from "fs";
import * as path from "path";
import * as os from "os";

// ── OTel env presets (synced with src/engine/platform/api/settings.py) ──
// The OTLP endpoint varies by architecture: Collector port 4318 on
// x86/arm64, backend port 8000 on riscv64 where there is no Collector binary.

type EvidenceLevel = "basic" | "higher" | "highest";
const DEFAULT_OTEL_ENDPOINT = "http://localhost:4318";
export const LIVE_HOOK_MARKER = "token_reduce_live_observer_v1";

// Only these explicit TokReduce-owned env keys may be added, updated, or
// cleared when switching evidence levels. User-defined CLAUDE_CODE_* and
// OTEL_* keys (e.g. CLAUDE_CODE_USE_BEDROCK, OTEL_EXPORTER_OTLP_HEADERS)
// are never modified or deleted.
const MANAGED_CLAUDE_ENV_KEYS = new Set<string>([
  "CLAUDE_CODE_ENABLE_TELEMETRY",
  "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA",
  "OTEL_TRACES_EXPORTER",
  "OTEL_METRICS_EXPORTER",
  "OTEL_LOGS_EXPORTER",
  "OTEL_EXPORTER_OTLP_PROTOCOL",
  "OTEL_EXPORTER_OTLP_ENDPOINT",
  "OTEL_METRIC_EXPORT_INTERVAL",
  "OTEL_LOGS_EXPORT_INTERVAL",
  "OTEL_TRACES_EXPORT_INTERVAL",
  "OTEL_LOG_USER_PROMPTS",
  "OTEL_LOG_TOOL_DETAILS",
  "OTEL_LOG_TOOL_CONTENT",
  "OTEL_LOG_RAW_API_BODIES",
]);

export interface LiveHookConfig {
  enabled: boolean;
  backendUrl: string;
  runnerArgv: string[];
}

interface EvidencePreset {
  claudeEnv: Record<string, string>;
  openclawOtel: Record<string, unknown>;
}

function buildPreset(level: EvidenceLevel, otelEndpoint: string): EvidencePreset {
  const base: Record<string, string> = {
    CLAUDE_CODE_ENABLE_TELEMETRY: "1",
    CLAUDE_CODE_ENHANCED_TELEMETRY_BETA: "1",
    OTEL_TRACES_EXPORTER: "otlp",
    OTEL_METRICS_EXPORTER: "otlp",
    OTEL_LOGS_EXPORTER: "otlp",
    OTEL_EXPORTER_OTLP_PROTOCOL: "http/protobuf",
    OTEL_EXPORTER_OTLP_ENDPOINT: otelEndpoint,
    OTEL_METRIC_EXPORT_INTERVAL: "5000",
    OTEL_LOGS_EXPORT_INTERVAL: "1000",
    OTEL_TRACES_EXPORT_INTERVAL: "1000",
  };

  const extras: Record<EvidenceLevel, Record<string, string>> = {
    basic: { OTEL_LOG_USER_PROMPTS: "1", OTEL_LOG_TOOL_DETAILS: "1" },
    higher: { OTEL_LOG_USER_PROMPTS: "1", OTEL_LOG_TOOL_DETAILS: "1", OTEL_LOG_TOOL_CONTENT: "1" },
    highest: { OTEL_LOG_USER_PROMPTS: "1", OTEL_LOG_TOOL_DETAILS: "1", OTEL_LOG_TOOL_CONTENT: "1", OTEL_LOG_RAW_API_BODIES: "1" },
  };

  return {
    claudeEnv: { ...base, ...extras[level] },
    openclawOtel: { enabled: true, endpoint: otelEndpoint, protocol: "http/protobuf" },
  };
}

// ── Paths ──

function claudeSettingsPath(): string {
  return path.join(os.homedir(), ".claude", "settings.json");
}

function openclawConfigPath(): string {
  return path.join(os.homedir(), ".openclaw", "openclaw.json");
}

// ── Helpers ──

type ReadJsonResult =
  | { status: "missing" }
  | { status: "ok"; data: Record<string, unknown> }
  | { status: "invalid"; error: string };

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readExistingJson(filePath: string): ReadJsonResult {
  if (!fs.existsSync(filePath)) {
    return { status: "missing" };
  }
  try {
    const raw = fs.readFileSync(filePath, "utf-8");
    const parsed: unknown = JSON.parse(raw);
    if (!isPlainObject(parsed)) {
      return {
        status: "invalid",
        error: `existing JSON in ${filePath} is not an object; refusing to overwrite`,
      };
    }
    return { status: "ok", data: parsed };
  } catch (err) {
    return {
      status: "invalid",
      error: `failed to parse ${filePath}; refusing to overwrite (${err instanceof Error ? err.message : String(err)})`,
    };
  }
}

function backupTimestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, "");
}

function writeJsonAtomic(filePath: string, data: Record<string, unknown>): void {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  if (fs.existsSync(filePath)) {
    const backupPath = `${filePath}.${backupTimestamp()}.bak`;
    fs.copyFileSync(filePath, backupPath);
  }
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  const serialized = JSON.stringify(data, null, 2) + "\n";
  try {
    fs.writeFileSync(tmpPath, serialized, "utf-8");
    fs.renameSync(tmpPath, filePath);
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup error
    }
    throw err;
  }
}

// ── Claude Code ──

/**
 * Merge TokReduce-owned OTel env vars into ~/.claude/settings.json `env` field.
 * Preserves all user-defined env vars, including non-owned CLAUDE_CODE_* and OTEL_* keys.
 */
function shellQuote(value: string): string {
  const normalized = value.replace(/\\/g, "/");
  return `'${normalized.replace(/'/g, `'\\''`)}'`;
}

function isOwnedLiveHook(entry: unknown): boolean {
  return JSON.stringify(entry).includes(LIVE_HOOK_MARKER);
}

function mergeLiveHook(
  existing: Record<string, unknown>,
  config: LiveHookConfig,
): void {
  const hooks = isPlainObject(existing.hooks) ? existing.hooks : {};
  let ownedEntry: Record<string, unknown> | null = null;
  if (config.enabled) {
    if (!config.runnerArgv.length || !path.isAbsolute(config.runnerArgv[0])) {
      throw new Error("live hook runner must start with an absolute executable");
    }
    const command = [
      ...config.runnerArgv,
      "--backend-url",
      config.backendUrl,
    ].map(shellQuote).join(" ") + ` # ${LIVE_HOOK_MARKER}`;
    // The hook is a cold-start Python process (~1–1.5s on Windows) that then
    // POSTs synchronously so the backend can resolve its socket peer -> session
    // root. A 1s timeout cancels it before that completes, leaving the root
    // unbound (no live resource sampling). 5s comfortably covers start-up +
    // round-trip while still failing open if the hook truly hangs. Claude only
    // waits as long as the hook actually runs, so this adds no latency for the
    // common fast case beyond the start-up cost already incurred.
    ownedEntry = {
      matcher: "Bash|WorkspaceBash",
      hooks: [{ type: "command", command, timeout: 5 }],
    };
  }

  for (const eventName of ["PreToolUse", "PostToolUse"]) {
    const current = Array.isArray(hooks[eventName]) ? hooks[eventName] as unknown[] : [];
    const preserved = current.filter((entry) => !isOwnedLiveHook(entry));
    hooks[eventName] = ownedEntry ? [...preserved, ownedEntry] : preserved;
  }
  existing.hooks = hooks;
}

export function writeClaudeCodeOtelEnv(
  level: EvidenceLevel,
  otelEndpoint?: string,
  liveHook?: LiveHookConfig,
): { ok: boolean; path: string; error?: string } {
  const filePath = claudeSettingsPath();
  const endpoint = otelEndpoint || DEFAULT_OTEL_ENDPOINT;
  const presetEnv = buildPreset(level, endpoint).claudeEnv;

  try {
    const readResult = readExistingJson(filePath);
    if (readResult.status === "invalid") {
      return { ok: false, path: filePath, error: readResult.error };
    }
    const existing: Record<string, unknown> = readResult.status === "ok" ? readResult.data : {};
    if (existing.env !== undefined && !isPlainObject(existing.env)) {
      return {
        ok: false,
        path: filePath,
        error: `existing env field in ${filePath} is not an object; refusing to overwrite`,
      };
    }
    const existingEnv: Record<string, unknown> = isPlainObject(existing.env) ? { ...existing.env } : {};

    // Only clear explicit TokReduce-owned keys before applying the active preset.
    for (const key of MANAGED_CLAUDE_ENV_KEYS) {
      delete existingEnv[key];
    }

    // Merge the preset
    Object.assign(existingEnv, presetEnv);

    existing.env = existingEnv;
    if (liveHook) mergeLiveHook(existing, liveHook);
    writeJsonAtomic(filePath, existing);
    return { ok: true, path: filePath };
  } catch (err) {
    return { ok: false, path: filePath, error: err instanceof Error ? err.message : String(err) };
  }
}

// ── OpenClaw ──

/**
 * Merge OTel config into ~/.openclaw/openclaw.json `diagnostics.otel` section.
 * Preserves all other settings.
 */
export function writeOpenClawOtelConfig(level: EvidenceLevel, otelEndpoint?: string): { ok: boolean; path: string; error?: string } {
  const filePath = openclawConfigPath();
  const endpoint = otelEndpoint || DEFAULT_OTEL_ENDPOINT;
  const presetOtel = buildPreset(level, endpoint).openclawOtel;

  try {
    const readResult = readExistingJson(filePath);
    if (readResult.status === "invalid") {
      return { ok: false, path: filePath, error: readResult.error };
    }
    const existing: Record<string, unknown> = readResult.status === "ok" ? readResult.data : {};
    if (existing.diagnostics !== undefined && !isPlainObject(existing.diagnostics)) {
      return {
        ok: false,
        path: filePath,
        error: `existing diagnostics field in ${filePath} is not an object; refusing to overwrite`,
      };
    }

    // Ensure diagnostics section exists
    const diagnostics: Record<string, unknown> = isPlainObject(existing.diagnostics)
      ? { ...existing.diagnostics }
      : {};
    diagnostics.enabled = true;
    diagnostics.otel = presetOtel;
    existing.diagnostics = diagnostics;

    writeJsonAtomic(filePath, existing);
    return { ok: true, path: filePath };
  } catch (err) {
    return { ok: false, path: filePath, error: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Write OTel config to both Claude Code settings.json and OpenClaw openclaw.json.
 * Returns per-file results.
 */
export function applyOtelConfig(
  level: EvidenceLevel,
  otelEndpoint?: string,
  liveHook?: LiveHookConfig,
): {
  claude: { ok: boolean; path: string; error?: string };
  openclaw: { ok: boolean; path: string; error?: string };
} {
  return {
    claude: writeClaudeCodeOtelEnv(level, otelEndpoint, liveHook),
    openclaw: writeOpenClawOtelConfig(level, otelEndpoint),
  };
}
