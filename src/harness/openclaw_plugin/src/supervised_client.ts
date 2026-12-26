// Per-session connection to the supervised_execute MCP server (OC-5b).
//
// One stdio connection per trusted OpenClaw session, opened lazily with the
// official MCP SDK client. The first call runs initialize and tools/list and
// checks the served tool against SUPERVISED_TOOL_DEFINITION before any
// command is sent; an incompatible server is refused, never worked around.
// The real host call id travels only in the tools/call `_meta`; the model's
// arguments carry nothing but the command and its timeout. Parallel calls
// share the connection under distinct request ids, aborting one call's
// signal cancels only that request, and a failed call is never re-sent.

import { isDeepStrictEqual } from "node:util";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

import { OpenClawPluginContractError } from "./bridge_client.ts";

export const HOST_CALL_META_KEY = "tokenreduce/host-tool-call-id";

// Exactly the tool the Claude route serves (supervised_server.TOOL_DEFINITIONS).
export const SUPERVISED_TOOL_DEFINITION = {
  name: "supervised_execute",
  description:
    "Run an external shell command under redundancy supervision. " +
    "Always use this tool instead of Bash to run external shell commands. " +
    "A running command may be cancelled by the harness when it is a " +
    "redundant repeat; a cancelled call returns " +
    "status=cancelled_by_user_cleanup (historical literal). " +
    "Cancellation is a normal outcome and does not mean the command " +
    "itself was invalid. A cancelled command will not yield new " +
    "information: do not re-run it; continue from what you already " +
    "observed.",
  inputSchema: {
    type: "object",
    properties: {
      command: {
        type: "string",
        description: "Command to execute through Git Bash.",
      },
      timeout_seconds: {
        type: "number",
        default: 600,
        exclusiveMinimum: 0,
        description: "Maximum execution time in seconds.",
      },
    },
    required: ["command"],
    additionalProperties: false,
  },
} as const;

export interface SupervisedSession {
  readonly sessionId: string;
  readonly workspaceDir: string;
}

export interface SupervisedLaunch {
  readonly command: string;
  readonly args: string[];
  readonly cwd?: string;
  readonly env?: Record<string, string>;
}

export interface SupervisedToolResult {
  readonly content: unknown[];
  readonly isError?: boolean;
}

const DEFAULT_TIMEOUT_SECONDS = 600;
// The server enforces timeout_seconds itself; the margin covers cleanup.
const RESPONSE_MARGIN_MS = 120_000;

function contractError(code: string, detail = ""): OpenClawPluginContractError {
  return new OpenClawPluginContractError(code, detail);
}

function isNonblankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function readArguments(raw: unknown): { command: string; timeout_seconds?: number } {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw contractError("SUPERVISED_ARGUMENTS_INVALID", "arguments must be an object");
  }
  const record = raw as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (key !== "command" && key !== "timeout_seconds") {
      throw contractError("SUPERVISED_ARGUMENTS_INVALID", `unexpected argument ${key}`);
    }
  }
  if (!isNonblankString(record.command)) {
    throw contractError("SUPERVISED_ARGUMENTS_INVALID", "command must be nonblank");
  }
  const timeout = record.timeout_seconds;
  if (timeout === undefined) return { command: record.command };
  if (typeof timeout !== "number" || !Number.isFinite(timeout) || timeout <= 0) {
    throw contractError("SUPERVISED_ARGUMENTS_INVALID", "timeout_seconds must be positive");
  }
  return { command: record.command, timeout_seconds: timeout };
}

class SessionConnection {
  readonly session: SupervisedSession;
  readonly #launch: SupervisedLaunch;
  #ready: Promise<Client> | null = null;

  constructor(session: SupervisedSession, launch: SupervisedLaunch) {
    this.session = session;
    this.#launch = launch;
  }

  async call(
    hostCallId: string,
    args: { command: string; timeout_seconds?: number },
    signal: AbortSignal | undefined,
  ): Promise<SupervisedToolResult> {
    const client = await this.#connect();
    const timeoutSeconds = args.timeout_seconds ?? DEFAULT_TIMEOUT_SECONDS;
    try {
      return (await client.callTool(
        {
          name: SUPERVISED_TOOL_DEFINITION.name,
          arguments: args,
          _meta: { [HOST_CALL_META_KEY]: hostCallId },
        },
        undefined,
        { signal, timeout: timeoutSeconds * 1000 + RESPONSE_MARGIN_MS },
      )) as SupervisedToolResult;
    } catch (error) {
      if (signal?.aborted) throw error;
      throw contractError("SUPERVISED_CALL_FAILED", String(error));
    }
  }

  async close(): Promise<void> {
    const ready = this.#ready;
    this.#ready = null;
    if (ready === null) return;
    try {
      await (await ready).close();
    } catch {
      // A connection that never opened has nothing to close.
    }
  }

  #connect(): Promise<Client> {
    if (this.#ready === null) {
      const opening = this.#open();
      this.#ready = opening;
      opening.catch(() => {
        if (this.#ready === opening) this.#ready = null;
      });
    }
    return this.#ready;
  }

  async #open(): Promise<Client> {
    const transport = new StdioClientTransport({ ...this.#launch, stderr: "inherit" });
    const client = new Client({ name: "tokenreduce-openclaw", version: "0.1.0" });
    // Everything between connect and a proven-compatible tool runs inside
    // one guard: any failure closes the client, whose transport ends the
    // child's stdin, so a half-opened handshake never leaks the backend
    // process for the lifetime of the host.
    try {
      await client.connect(transport);
      const { tools } = await client.listTools();
      const served = tools.find((tool) => tool.name === SUPERVISED_TOOL_DEFINITION.name);
      const actual = served && {
        name: served.name,
        description: served.description,
        inputSchema: served.inputSchema,
      };
      if (!isDeepStrictEqual(JSON.parse(JSON.stringify(actual ?? null)),
                             JSON.parse(JSON.stringify(SUPERVISED_TOOL_DEFINITION)))) {
        throw contractError(
          "SUPERVISED_TOOL_INCOMPATIBLE",
          "the server's supervised_execute differs from the Claude route's tool",
        );
      }
    } catch (error) {
      await client.close().catch(() => undefined);
      if (error instanceof OpenClawPluginContractError &&
          error.code === "SUPERVISED_TOOL_INCOMPATIBLE") {
        throw error;
      }
      throw contractError("SUPERVISED_INITIALIZE_FAILED", String(error));
    }
    const opened = this.#ready;
    client.onclose = () => {
      // A dead connection is reopened by the next call, never by a resend.
      if (this.#ready === opened) this.#ready = null;
    };
    return client;
  }
}

export class SupervisedClientPool {
  readonly #launchFor: (session: SupervisedSession) => SupervisedLaunch;
  readonly #connections = new Map<string, SessionConnection>();

  constructor(launchFor: (session: SupervisedSession) => SupervisedLaunch) {
    this.#launchFor = launchFor;
  }

  call(
    session: SupervisedSession,
    hostCallId: string,
    rawArguments: unknown,
    signal?: AbortSignal,
  ): Promise<SupervisedToolResult> {
    if (!isNonblankString(session.sessionId) || !isNonblankString(session.workspaceDir)) {
      throw contractError("SUPERVISED_SESSION_INVALID", "sessionId and workspaceDir are required");
    }
    if (!isNonblankString(hostCallId)) {
      throw contractError("SUPERVISED_CALL_ID_INVALID", "the host tool call id is required");
    }
    const args = readArguments(rawArguments);
    let connection = this.#connections.get(session.sessionId);
    if (connection && connection.session.workspaceDir !== session.workspaceDir) {
      throw contractError(
        "SUPERVISED_SESSION_WORKSPACE_MISMATCH",
        "a session's supervised connection is bound to one workspace",
      );
    }
    if (connection === undefined) {
      connection = new SessionConnection(
        { sessionId: session.sessionId, workspaceDir: session.workspaceDir },
        this.#launchFor(session),
      );
      this.#connections.set(session.sessionId, connection);
    }
    return connection.call(hostCallId, args, signal);
  }

  async closeSession(sessionId: string): Promise<void> {
    const connection = this.#connections.get(sessionId);
    this.#connections.delete(sessionId);
    await connection?.close();
  }

  async closeAll(): Promise<void> {
    const connections = [...this.#connections.values()];
    this.#connections.clear();
    await Promise.all(connections.map((connection) => connection.close()));
  }
}
