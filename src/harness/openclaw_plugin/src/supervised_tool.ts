// The supervised_execute agent tool for OpenClaw (OC-5c).
//
// A synchronous factory returns the tool with exactly the Claude route's
// name, description and parameter schema; the asynchronous execute runs it
// through the session's supervised MCP connection. Ownership comes only
// from the trusted factory context (sessionId, workspaceDir) and the host's
// own toolCallId and abort signal; the model's arguments cannot name a
// session, call or workspace. MCP content is handed to the model as-is, the
// same way the host projects its native MCP tools; details only carry the
// execution facts after_tool_call reports (status, exit code, output).
// Sandboxed runs get no tool: they cannot give the local executor the same
// working directory and process ownership.

import { getDefaultEnvironment } from "@modelcontextprotocol/sdk/client/stdio.js";

import { OpenClawPluginContractError } from "./bridge_client.ts";
import type {
  SupervisedClientPool,
  SupervisedLaunch,
  SupervisedSession,
  SupervisedToolResult,
} from "./supervised_client.ts";
import { SUPERVISED_TOOL_DEFINITION } from "./supervised_client.ts";

// Exactly the Claude route's standing guidance (supervised_server.B2_STANDING_GUIDANCE).
export const SUPERVISED_STANDING_GUIDANCE =
  "执行任何外部命令时，一律使用受监督执行工具（supervised_execute）；" +
  "不要用 Bash 执行外部命令。";

export interface SupervisedConfig {
  readonly python: string;
  readonly backendRoot: string;
  readonly dbUrl: string;
  readonly bashPath: string;
}

export interface SupervisedToolContext {
  readonly sessionId?: unknown;
  readonly workspaceDir?: unknown;
  readonly sandboxed?: unknown;
}

export interface SupervisedAgentTool {
  readonly name: string;
  readonly label: string;
  readonly description: string;
  readonly parameters: typeof SUPERVISED_TOOL_DEFINITION.inputSchema;
  execute(
    toolCallId: string,
    params: unknown,
    signal?: AbortSignal,
  ): Promise<{ content: unknown[]; details: Record<string, unknown> }>;
}

const CONFIG_KEYS = ["python", "backendRoot", "dbUrl", "bashPath"] as const;

function isNonblankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

/** `undefined` leaves the tool unconfigured; anything else must be complete. */
export function readSupervisedConfig(raw: unknown): SupervisedConfig | null {
  if (raw === undefined) return null;
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new OpenClawPluginContractError(
      "OPENCLAW_PLUGIN_CONFIG_INVALID",
      "supervised must be an object",
    );
  }
  const record = raw as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (!(CONFIG_KEYS as readonly string[]).includes(key)) {
      throw new OpenClawPluginContractError(
        "OPENCLAW_PLUGIN_CONFIG_INVALID",
        `unknown supervised config field ${key}`,
      );
    }
  }
  for (const key of CONFIG_KEYS) {
    if (!isNonblankString(record[key])) {
      throw new OpenClawPluginContractError(
        "OPENCLAW_PLUGIN_CONFIG_INVALID",
        `supervised.${key} is required`,
      );
    }
  }
  return {
    python: record.python as string,
    backendRoot: record.backendRoot as string,
    dbUrl: record.dbUrl as string,
    bashPath: record.bashPath as string,
  };
}

/** The backend's explicit OpenClaw route, bound to one trusted session. */
export function supervisedLaunch(
  config: SupervisedConfig,
  session: SupervisedSession,
): SupervisedLaunch {
  return {
    command: config.python,
    args: [
      `${config.backendRoot}/src/app/backend/run_backend.py`,
      "--mcp-supervised-execute",
      "--route", "openclaw/default",
      "--db-url", config.dbUrl,
      "--session-id", session.sessionId,
      "--cwd", session.workspaceDir,
      "--bash-path", config.bashPath,
    ],
    cwd: config.backendRoot,
    env: { ...getDefaultEnvironment(), PYTHONIOENCODING: "utf-8" },
  };
}

function executionDetails(result: SupervisedToolResult): Record<string, unknown> {
  const first = result.content[0] as { type?: unknown; text?: unknown } | undefined;
  let payload: Record<string, unknown> | null = null;
  if (first?.type === "text" && typeof first.text === "string") {
    try {
      const parsed = JSON.parse(first.text);
      if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
        payload = parsed as Record<string, unknown>;
      }
    } catch {
      payload = null;
    }
  }
  if (payload === null || typeof payload.status !== "string") {
    return result.isError === true ? { status: "error" } : {};
  }
  const output = [payload.stdout, payload.stderr]
    .filter((part) => typeof part === "string" && part.length > 0)
    .join("\n");
  return {
    status: payload.status,
    ...(typeof payload.exit_code === "number" ? { exitCode: payload.exit_code } : {}),
    aggregated: output,
  };
}

export function createSupervisedToolFactory(
  pool: SupervisedClientPool,
): (ctx: SupervisedToolContext) => SupervisedAgentTool | null {
  return (ctx) => {
    if (ctx.sandboxed === true) return null;
    if (!isNonblankString(ctx.sessionId) || !isNonblankString(ctx.workspaceDir)) return null;
    const session = { sessionId: ctx.sessionId, workspaceDir: ctx.workspaceDir };
    return {
      name: SUPERVISED_TOOL_DEFINITION.name,
      label: SUPERVISED_TOOL_DEFINITION.name,
      description: SUPERVISED_TOOL_DEFINITION.description,
      parameters: SUPERVISED_TOOL_DEFINITION.inputSchema,
      async execute(toolCallId, params, signal) {
        const result = await pool.call(session, toolCallId, params, signal);
        return { content: result.content, details: executionDetails(result) };
      },
    };
  };
}
