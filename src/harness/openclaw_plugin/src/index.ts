// OpenClaw SDK entry (phase 8): glue only.
//
// This module is the only place that touches the host SDK surface. It reads
// the plugin config the host provides, builds the correlation transport, and
// registers the phase 8 identity hooks. When the operator configured the
// supervised executor it also registers the optional supervised_execute tool
// and closes that tool's session connections when a run, a session or the
// gateway ends. No network at import time, no second hook.
//
// The one piece of module state is the supervised executor's: the pinned
// host calls register() more than once per process and takes the tool
// factory from one registration and the hooks from another, so the session
// connections and the "offered this run" marks must be shared by every
// registration with the same launch config.

import { OpenClawBridgeClient, readPluginConfig } from "./bridge_client.ts";
import { registerOpenClawHooks } from "./hooks.ts";
import { SupervisedClientPool } from "./supervised_client.ts";
import type { SupervisedConfig } from "./supervised_tool.ts";
import {
  SUPERVISED_STANDING_GUIDANCE,
  createSupervisedToolFactory,
  readSupervisedConfig,
  supervisedLaunch,
} from "./supervised_tool.ts";

interface SupervisedState {
  readonly pool: SupervisedClientPool;
  /** Sessions whose current run was offered the tool. */
  readonly offered: Set<string>;
}

const supervisedStates = new Map<string, SupervisedState>();

function supervisedState(config: SupervisedConfig): SupervisedState {
  const key = JSON.stringify(config);
  let state = supervisedStates.get(key);
  if (state === undefined) {
    state = {
      pool: new SupervisedClientPool((session) => supervisedLaunch(config, session)),
      offered: new Set<string>(),
    };
    supervisedStates.set(key, state);
  }
  return state;
}

export default function register(api: {
  pluginConfig?: unknown;
  on(name: string, handler: (event: unknown, ctx: unknown) => unknown): void;
  registerTool(tool: unknown, opts?: { name?: string; optional?: boolean }): void;
}): ReturnType<typeof registerOpenClawHooks> {
  const raw = api.pluginConfig;
  const record = typeof raw === "object" && raw !== null && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
  const { supervised, ...bridgeConfig } = record ?? {};
  const client = new OpenClawBridgeClient(readPluginConfig(record === null ? raw : bridgeConfig));
  const supervisedConfig = readSupervisedConfig(supervised);
  if (supervisedConfig === null) return registerOpenClawHooks(api, client);

  // The host runs the factory only for an allow-listed tool, before the
  // prompt is built; that marks the session for the standing guidance.
  const { pool, offered } = supervisedState(supervisedConfig);
  const handle = registerOpenClawHooks(api, client, {
    standingGuidance: (sessionId) =>
      offered.has(sessionId) ? SUPERVISED_STANDING_GUIDANCE : null,
  });
  const factory = createSupervisedToolFactory(pool);
  api.registerTool((ctx: Parameters<typeof factory>[0]) => {
    const tool = factory(ctx);
    if (tool !== null) offered.add(ctx.sessionId as string);
    return tool;
  }, {
    name: "supervised_execute",
    optional: true,
  });
  const closeSession = async (ctx: unknown) => {
    const sessionId = (ctx as { sessionId?: unknown } | null)?.sessionId;
    if (typeof sessionId !== "string") return;
    offered.delete(sessionId);
    await pool.closeSession(sessionId);
  };
  // A one-shot CLI run must release its server before the command exits.
  api.on("agent_end", (_event, ctx) => closeSession(ctx));
  api.on("session_end", (event) => closeSession(event));
  api.on("gateway_stop", () => pool.closeAll());
  return handle;
}
