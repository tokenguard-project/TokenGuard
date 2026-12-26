import { app, dialog, ipcMain, safeStorage } from "electron";
import * as path from "path";
import * as fs from "fs";
import * as net from "net";
import { loadConfig, DesktopConfig } from "./config";
import {
  checkDesktopV2Backend,
  waitForDesktopV2Backend,
} from "./health";
import { ManagedProcess } from "./process-manager";
import { ManagedServiceWatchdog } from "./service-watchdog";
import { downloadOtelCollector, DownloadProgress } from "./otel-downloader";
import { applyOtelConfig, LiveHookConfig } from "./otel-config-writer";
import { createTray, destroyTray } from "./tray";
import {
  createFloatingWindow,
  expandFloatingWindow,
  collapseFloatingWindow,
  destroyFloatingWindow,
  hideFloatingWindow,
  moveFloatingWindowBy,
  setFloatingPanelMode,
  setFloatingWindowOpacity,
  showFloatingWindow,
} from "./floating-window";
import {
  analyzeFloatingRedundancy,
  executeFloatingCurrentState,
  fetchFloatingDetail,
  FloatingConstraintLevel,
  FloatingPanelMode,
  previewFloatingCurrentState,
  recordHookBlock,
  requestJson,
  saveConstraintAssist,
} from "./floating-summary";
import { createBackendLiveDataSource } from "./live-consumption-source";
import { createWriteActionCoordinator, ExecutionFlow, WriteActionLiveAction } from "./write-actions";
import { createRecordingDemoMode } from "./recording-demo";
import { EnterpriseCredentialStore } from "./enterprise-credential-store";
import { buildEnterpriseBackendEnvironment } from "./enterprise-backend-environment";
import { provisionTraceEnrollmentFromEnvironment } from "./enterprise-trace-enrollment";
import { HermesLanBridge, startHermesLanBridge } from "./hermes-lan-bridge";
import { deployMarklongPlugin } from "./marklong-plugin-deployment";

let isQuitting = false;

// Initialized in app.whenReady() after app state is available.
let cfg: DesktopConfig;
let otelcolProcess: ManagedProcess;
let backendProcess: ManagedProcess;
let enterpriseCredentialStore: EnterpriseCredentialStore;
let backendWatchdogTimer: NodeJS.Timeout | null = null;
let hermesLanBridge: HermesLanBridge | null = null;
const recordingDemo = process.argv.includes("--recording-demo") ? createRecordingDemoMode() : null;
const pluginMaintenanceRequested = process.argv.includes("--repair-marklong-plugin");
const pluginMaintenanceIdleConfirmed = process.argv.includes("--confirm-longwork-idle");

function buildManagedBackendEnvironment(): Record<string, string> {
  return {
    TOKEN_TOOL_DATABASE_URL: `sqlite:///${cfg.dbPath.replace(/\\/g, "/")}`,
    TOKEN_TOOL_FLAVOR: cfg.flavor,
    TOKEN_TOOL_DATA_DIR: cfg.dataDir,
    // 码客龙每一轮都把同一批交付物重读一遍，文件事实的比对范围必须放宽到整局，
    // 跨轮的重复读才看得见（见 structural_facts._session_wide_file_scope_enabled，默认关）。
    REDUNDANCY_FILE_SCOPE_SESSION_WIDE: "1",
    ...buildEnterpriseBackendEnvironment(enterpriseCredentialStore, {
      traceOutboxDir: path.join(app.getPath("userData"), "enterprise-trace-outbox"),
    }),
  };
}

// ---- Backend live source (plan-16 T3.3): 非 demo 模式的 v2 文档供给 ----
// cfg 在 app ready 阶段才赋值，因此数据源只能在首次 get-detail 时懒创建。
let liveInterventionLevel: string | null = null;
let backendLiveSource: ReturnType<typeof createBackendLiveDataSource> | null = null;
let backendLiveSourceInitialization: Promise<void> | null = null;

async function refreshInterventionLevel(): Promise<void> {
  try {
    const settings = await requestJson<{ intervention_level?: string }>(
      `${cfg.backendUrl}/api/settings`,
      {},
      5000,
    );
    liveInterventionLevel = settings.intervention_level || null;
  } catch {
    // 后端暂不可达时保留上一次已知档位，档位缺失时映射为默认"均衡"。
  }
}

function getOrCreateBackendLiveSource(): ReturnType<typeof createBackendLiveDataSource> {
  if (backendLiveSource) return backendLiveSource;
  backendLiveSource = createBackendLiveDataSource({
    backendUrl: cfg.backendUrl,
    getFlavor: () => cfg.flavor,
    fetchJson: (url, timeoutMs) => requestJson(url, {}, timeoutMs),
    readInjectionRecords: () => [],
    getSettings: () => ({ orbVariant: "rate", interventionLevel: liveInterventionLevel }),
    // 编排器要到首次 preview 才创建，在那之前不可能有执行结果——惰性取用即可，
    // 不必让数据源与编排器互相持有。
    getExecutionFlow: () => (writeActions ? writeActions.getStickyExecutionFlow() : null),
  });
  void refreshInterventionLevel();
  setInterval(() => {
    void refreshInterventionLevel();
  }, 30_000);
  const source = backendLiveSource;
  backendLiveSourceInitialization = (async () => {
    await source.tickFast().catch(() => undefined);
    await source.tickSlow().catch(() => undefined);
    source.start();
  })();
  return backendLiveSource;
}

async function ensureBackendLiveSource(): Promise<ReturnType<typeof createBackendLiveDataSource>> {
  const source = getOrCreateBackendLiveSource();
  if (backendLiveSourceInitialization) {
    await backendLiveSourceInitialization;
  }
  return source;
}

// ---- 写操作编排（plan-17 阶段 A）：跨会话扇出与复合票据 ----
let writeActions: ReturnType<typeof createWriteActionCoordinator> | null = null;

function ensureWriteActions(
  source: ReturnType<typeof createBackendLiveDataSource>,
): ReturnType<typeof createWriteActionCoordinator> {
  if (writeActions) return writeActions;
  writeActions = createWriteActionCoordinator({
    getLiveActions: () => {
      const document = source.getDocument() as {
        live?: { redundant_actions?: WriteActionLiveAction[] };
      };
      return (document.live && document.live.redundant_actions) || [];
    },
    previewSession: (sessionId, findingIds, policyRevision?: string) =>
      // IPC 层只透传编排器给出的策略修订号，不在这里生成或改写（Phase 11 §1.1）。
      previewFloatingCurrentState(cfg.backendUrl, sessionId, findingIds, policyRevision!),
    executeSession: (sessionId, previewId) =>
      executeFloatingCurrentState(cfg.backendUrl, sessionId, previewId),
    saveInterventionLevel: async (level) => {
      // PUT /api/settings 是 partial update（exclude_unset），只送这一个字段
      // 不会误伤其他设置；随即刷新本地档位，不必等 30s 轮询。
      await requestJson(`${cfg.backendUrl}/api/settings`, {
        method: "PUT",
        body: { intervention_level: level },
      });
      await refreshInterventionLevel();
    },
  });
  return writeActions;
}

export function createSingleFlightInitialization<T>(
  existing: Promise<T> | null,
  initialize: () => T | Promise<T>,
): Promise<T> {
  return existing ?? Promise.resolve().then(initialize);
}

function textField(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function findingSelection(value: unknown): string[] | null {
  if (!Array.isArray(value) || value.length === 0 || !value.every(textField)) return null;
  const unique = [...new Set(value)];
  return unique.length === value.length ? unique : null;
}

function normalizeFloatingAction(raw: unknown): FloatingActionCommand | null {
  if (!raw || typeof raw !== "object") return null;
  const action = raw as Record<string, unknown>;
  const normalized: FloatingActionCommand = { kind: typeof action.kind === "string" ? action.kind : "" };
  for (const key of ["session_id", "finding_ids", "preview_id", "intervention_level", "opacity", "enabled"] as const) {
    if (key in action) (normalized as unknown as Record<string, unknown>)[key] = action[key];
  }
  return normalized;
}

function actionFailure(code: string, error: string, status: number | null = null): FloatingActionResult {
  return { ok: false, status, code, error };
}

type FloatingActionKind =
  | "analyze-redundancy"
  | "preview-current"
  | "execute-current"
  | "hook-block-current"
  | "set-constraint-assist"
  | "save-intervention-level"
  | "set-opacity"
  | "minimize-to-tray";

interface FloatingActionCommand {
  kind: FloatingActionKind | string;
  session_id?: string;
  finding_ids?: string[];
  preview_id?: string;
  level?: FloatingConstraintLevel;
  intervention_level?: string;
  opacity?: number;
  enabled?: boolean;
}

type FloatingActionResult =
  | { ok: true; kind: "preview"; preview: unknown }
  | { ok: true; kind: "execution"; execution_flow: ExecutionFlow }
  | { ok: true; kind: "intervention-level-saved"; message: string }
  | { ok: true; kind: "analyzed"; state: unknown }
  | { ok: true; kind: "hook-blocked"; recorded: number; id: string }
  | { ok: true; kind: "constraint-assist-saved"; enabled: boolean }
  | { ok: true; routed_to?: string }
  | { ok: false; status: number | null; code: string; error: string };

const CONSTRAINT_LEVELS = new Set<FloatingConstraintLevel>(["L1", "L2", "L3", "L4", "L5"]);

function resolveExecutablePath(command: string): string | null {
  const trimmed = command.trim();
  if (!trimmed) return null;

  // Only resolve relative paths when the command explicitly contains a path
  // separator; bare executable names (e.g. "python3") must be looked up on PATH.
  if (path.isAbsolute(trimmed) || trimmed.includes("/") || trimmed.includes("\\")) {
    const resolved = path.resolve(trimmed);
    return fs.existsSync(resolved) ? resolved : null;
  }

  const pathEnv = process.env.PATH || "";
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  const exts = process.platform === "win32"
    ? (path.extname(trimmed) ? [""] : (process.env.PATHEXT || ".EXE;.CMD;.BAT;.COM").split(";").filter(Boolean))
    : [""];

  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = path.join(dir, `${trimmed}${ext}`);
      try {
        if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
          return path.resolve(candidate);
        }
      } catch {
        // continue searching PATH
      }
    }
  }
  return null;
}

function liveHookConfig(): LiveHookConfig | undefined {
  const resolvedExe = resolveExecutablePath(cfg.backendExe);
  if (!resolvedExe) {
    process.stderr.write(
      `[main] Skipping live hook registration: could not resolve executable '${cfg.backendExe}'\n`,
    );
    return undefined;
  }
  if (cfg.packaged) {
    return {
      enabled: true,
      backendUrl: cfg.backendUrl,
      runnerArgv: [resolvedExe, "--hook-register-live"],
    };
  }
  const runBackendPath = path.resolve(cfg.repoRoot, "src", "app", "backend", "run_backend.py");
  if (!fs.existsSync(runBackendPath)) {
    process.stderr.write(
      `[main] Skipping live hook registration: backend entry not found at '${runBackendPath}'\n`,
    );
    return undefined;
  }
  return {
    enabled: true,
    backendUrl: cfg.backendUrl,
    runnerArgv: [resolvedExe, runBackendPath, "--hook-register-live"],
  };
}

async function performFloatingAction(raw: unknown): Promise<FloatingActionResult> {
  const action = normalizeFloatingAction(raw);
  if (!action) return actionFailure("INVALID_FLOATING_ACTION", "floating action must be an object");
  try {
    switch (action.kind) {
      case "analyze-redundancy":
        if (!textField(action.session_id)) return actionFailure("INVALID_FLOATING_ACTION", "session_id is required");
        return { ok: true, kind: "analyzed", state: await analyzeFloatingRedundancy(cfg.backendUrl, action.session_id) };
      case "preview-current": {
        // renderer 同时传 item_keys 与 finding_ids（同值）；item_key 就是 finding_id。
        const findingIds = findingSelection(action.finding_ids);
        if (!findingIds) return actionFailure("INVALID_FLOATING_ACTION", "请先选择要清理的内容");
        const liveSource = await ensureBackendLiveSource();
        const result = await ensureWriteActions(liveSource).preview(findingIds);
        return result.ok ? result : actionFailure("PREVIEW_FAILED", result.error);
      }
      case "execute-current": {
        // preview_id 是主进程发的复合票据，不是后端票；跨会话执行在编排器里展开。
        if (!textField(action.preview_id)) {
          return actionFailure("INVALID_FLOATING_ACTION", "缺少清理凭据，请重新预览");
        }
        const liveSource = await ensureBackendLiveSource();
        const result = await ensureWriteActions(liveSource).execute(action.preview_id);
        return result.ok ? result : actionFailure("EXECUTION_FAILED", result.error);
      }
      case "hook-block-current": {
        if (!textField(action.session_id)) return actionFailure("INVALID_FLOATING_ACTION", "session_id is required");
        const findingIds = findingSelection(action.finding_ids);
        if (!findingIds) return actionFailure("INVALID_FLOATING_ACTION", "请先选择要省下的内容");
        const summary = await recordHookBlock(cfg.backendUrl, action.session_id, findingIds);
        const recorded = summary.result && Array.isArray(summary.result.targets) ? summary.result.targets.length : 0;
        return { ok: true, kind: "hook-blocked", recorded, id: summary.id };
      }
      case "set-constraint-assist": {
        if (typeof action.enabled !== "boolean") {
          return actionFailure("INVALID_FLOATING_ACTION", "enabled must be a boolean");
        }
        // 后端返回的是落盘后的真实位置，不是我们请求的那个——以它为准。
        const enabled = await saveConstraintAssist(cfg.backendUrl, action.enabled);
        return { ok: true, kind: "constraint-assist-saved", enabled };
      }
      case "save-intervention-level": {
        if (!CONSTRAINT_LEVELS.has(action.intervention_level as FloatingConstraintLevel)) {
          return actionFailure("INVALID_FLOATING_ACTION", "intervention_level must be L1-L5");
        }
        const source = await ensureBackendLiveSource();
        const result = await ensureWriteActions(source).saveConstraints(action.intervention_level!);
        return result.ok
          ? { ok: true, kind: "intervention-level-saved", message: "省资源力度已保存" }
          : actionFailure("SAVE_CONSTRAINTS_FAILED", result.error);
      }
      case "set-opacity":
        if (typeof action.opacity !== "number" || action.opacity < 0.2 || action.opacity > 1) {
          return actionFailure("INVALID_FLOATING_ACTION", "opacity must be between 0.2 and 1");
        }
        setFloatingWindowOpacity(action.opacity);
        return { ok: true };
      case "minimize-to-tray":
        hideFloatingWindow();
        return { ok: true };
      default:
        return actionFailure("INVALID_FLOATING_ACTION", `unknown floating action: ${action.kind}`);
    }
  } catch (error) {
    const status = typeof error === "object" && error !== null && "status" in error && typeof error.status === "number"
      ? error.status
      : null;
    const code = typeof error === "object" && error !== null && "code" in error && typeof error.code === "string"
      ? error.code
      : "IPC_UNAVAILABLE";
    return actionFailure(code, error instanceof Error ? error.message : "Floating action failed", status);
  }
}

// --------------- IPC Handlers ---------------
function registerIpcHandlers(): void {
  // ---- Floating window IPC ----
  ipcMain.handle("desktop:floating:ready-to-show", () => {
    process.stdout.write("[main] Floating renderer signaled ready — showing window\n");
    showFloatingWindow();
    return { ok: true };
  });

  ipcMain.handle("desktop:floating:get-detail", async () => {
    if (recordingDemo) return recordingDemo.getDetail();
    const liveSource = await ensureBackendLiveSource();
    return liveSource.getDocument();
  });

  ipcMain.handle("desktop:floating:perform-action", async (_event, action: unknown) => {
    return recordingDemo ? recordingDemo.performAction(action as any) : performFloatingAction(action);
  });

  ipcMain.handle("desktop:floating:set-expanded", (_event, expand: boolean) => {
    if (expand) {
      expandFloatingWindow();
    } else {
      collapseFloatingWindow();
    }
    return { ok: true };
  });

  ipcMain.handle("desktop:floating:set-panel-mode", (_event, mode: FloatingPanelMode) => {
    if (mode === "orb" || mode === "left-panel" || mode === "right-menu") {
      setFloatingPanelMode(mode);
    }
    return { ok: true };
  });

  ipcMain.handle("desktop:floating:set-opacity", (_event, opacity: number) => {
    setFloatingWindowOpacity(opacity);
    return { ok: true };
  });

  ipcMain.handle("desktop:floating:minimize-to-tray", () => {
    hideFloatingWindow();
    return { ok: true };
  });

  ipcMain.handle("desktop:floating:move-by", (_event, deltaX: number, deltaY: number) => {
    moveFloatingWindowBy(deltaX, deltaY);
    return { ok: true };
  });
}

// --------------- Startup Sequence ---------------

function checkPort(port: number, timeoutMs: number = 2000): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = new net.Socket();
    socket.setTimeout(timeoutMs);
    socket.once("connect", () => { socket.destroy(); resolve(true); });
    socket.once("error", () => { socket.destroy(); resolve(false); });
    socket.once("timeout", () => { socket.destroy(); resolve(false); });
    socket.connect(port, "127.0.0.1");
  });
}

async function performStartup(): Promise<void> {
  // 录制演示模式只跑浮动面板，跳过 OTel / 后端 / 前端启动
  if (recordingDemo) {
    process.stdout.write("[main] 录制演示模式 — 跳过基础设施启动，仅运行浮动面板\n");
    return;
  }

  process.stdout.write(`[main] Backend URL: ${cfg.backendUrl}\n`);

  // 0. OTel Collector: auto-download if missing, then start.
  //    On architectures without prebuilt binaries (riscv64), skip and let the
  //    backend handle OTLP ingestion directly.
  if (cfg.flavor === "marklong") {
    process.stdout.write("[main] Marklong delivery build: OTel Collector stays off, backend ingests OTLP directly\n");
  } else if (cfg.skipOtelCollector) {
    process.stdout.write(`[main] OTel Collector not supported on ${process.arch}, backend handles OTLP at ${cfg.otelOtlpEndpoint}\n`);
  } else if (!fs.existsSync(cfg.otelcolExe)) {
    process.stdout.write(`[main] OTel Collector not found, downloading to ${cfg.otelcolExe}...\n`);
    try {
      const destDir = path.dirname(cfg.otelcolExe);
      await downloadOtelCollector(destDir, (prog: DownloadProgress) => {
        if (prog.phase === "downloading" && prog.totalBytes > 0) {
          const pct = Math.round((prog.bytesDownloaded / prog.totalBytes) * 100);
          process.stdout.write(`[main] OTel Collector download: ${pct}% (${(prog.bytesDownloaded / 1048576).toFixed(1)} MB / ${(prog.totalBytes / 1048576).toFixed(1)} MB)\n`);
        } else if (prog.phase === "extracting") {
          process.stdout.write("[main] OTel Collector extracting...\n");
        }
      });
      process.stdout.write("[main] OTel Collector download complete\n");
    } catch (err) {
      process.stdout.write(`[main] OTel Collector download failed: ${err instanceof Error ? err.message : String(err)}, skipping\n`);
    }
  }

  if (!cfg.skipOtelCollector && fs.existsSync(cfg.otelcolExe)) {
    const collectorAlreadyRunning = await checkPort(cfg.otelcolHttpPort);
    if (collectorAlreadyRunning) {
      process.stdout.write("[main] OTel Collector already running on port " + cfg.otelcolHttpPort + ", reusing\n");
      otelcolProcess.markExternalHealthy(true);
    } else {
      process.stdout.write("[main] Starting OTel Collector...\n");
      const otelcolResult = otelcolProcess.start();
      if (otelcolResult.ok) {
        process.stdout.write("[main] OTel Collector started (PID " + otelcolResult.pid + ")\n");
      } else {
        process.stdout.write("[main] OTel Collector failed to start: " + otelcolResult.error + "\n");
      }
    }
  }

  // 1. Backend: only reuse or supervise a service that advertises the desktop v2 contract.
  let backendCompatible = false;
  const existingBackend = await checkDesktopV2Backend(cfg.backendUrl);
  if (existingBackend.compatible) {
    process.stdout.write(
      `[main] ${cfg.backendManaged ? "Backend port" : "Remote backend"} already has compatible v2 service, reusing\n`,
    );
    backendProcess.markExternalHealthy(true);
    backendCompatible = true;
  } else if (!cfg.backendManaged) {
    process.stderr.write(
      `[main] V2_BACKEND_UNAVAILABLE url=${cfg.backendUrl} ` +
      `status=${existingBackend.statusCode ?? "none"} error=${existingBackend.error ?? "unreachable"}\n`,
    );
  } else if (existingBackend.reason === "incompatible" || await checkPort(cfg.backendPort, 500)) {
    process.stderr.write(
      `[main] V2_BACKEND_INCOMPATIBLE port=${cfg.backendPort} ` +
      `status=${existingBackend.statusCode ?? "none"} error=${existingBackend.error ?? "unknown"}\n`,
    );
  } else {
    process.stdout.write("[main] Starting backend...\n");
    const started = backendProcess.start();
    if (!started.ok) {
      process.stderr.write(`[main] Backend failed to start: ${started.error ?? "unknown"}\n`);
    } else {
      const backendReady = await waitForDesktopV2Backend(
        cfg.backendUrl,
        cfg.startupTimeoutMs,
        cfg.healthPollIntervalMs,
      );
      if (backendReady.compatible) {
        process.stdout.write("[main] Backend v2 is ready\n");
        backendCompatible = true;
      } else if (backendReady.reason === "incompatible") {
        process.stderr.write(
          `[main] V2_BACKEND_INCOMPATIBLE status=${backendReady.statusCode ?? "none"} ` +
          `error=${backendReady.error ?? "unknown"}\n`,
        );
      } else {
        process.stderr.write(`[main] Backend startup timeout: ${backendReady.error ?? "unreachable"}\n`);
      }
    }
  }

  if (backendCompatible) {
    if (cfg.backendManaged) {
      try {
        hermesLanBridge = await startHermesLanBridge({ backendPort: cfg.backendPort });
        if (hermesLanBridge) {
          process.stdout.write(`[main] Hermes LAN bridge ready at ${hermesLanBridge.url}\n`);
        } else {
          process.stdout.write("[main] Hermes LAN bridge skipped: no LAN IPv4 available\n");
        }
      } catch {
        // The floating product keeps working locally when LAN deployment is unavailable.
        process.stderr.write("[main] Hermes LAN bridge unavailable; continuing locally\n");
      }
    }
    startBackendWatchdog();
  }

  // 2. Auto-configure OTel env vars on first startup (idempotent — won't break existing configs)
  //    交付形态绝不碰客户机的 ~/.claude/settings.json 与 ~/.openclaw/config.json。
  if (cfg.flavor === "marklong") {
    process.stdout.write("[main] Marklong delivery build: leaving the local agent configs untouched\n");
  } else {
    try {
      process.stdout.write(`[main] Auto-configuring OTel environment (level: higher, endpoint: ${cfg.otelOtlpEndpoint})...\n`);
      const otelConfigResult = applyOtelConfig(
        "higher",
        cfg.otelOtlpEndpoint,
        liveHookConfig(),
      );
      process.stdout.write(
        `[main] Claude Code settings: ${otelConfigResult.claude.ok ? "configured" : "skipped — " + otelConfigResult.claude.error}\n`,
      );
      process.stdout.write(
        `[main] OpenClaw config: ${otelConfigResult.openclaw.ok ? "configured" : "skipped — " + otelConfigResult.openclaw.error}\n`,
      );
    } catch (err) {
      process.stdout.write(`[main] OTel auto-config failed (non-fatal): ${err instanceof Error ? err.message : String(err)}\n`);
    }
  }

}

function startBackendWatchdog(): void {
  if (!cfg.backendManaged || backendWatchdogTimer) return;
  const watchdog = new ManagedServiceWatchdog({
    failureThreshold: 3,
    checkHealth: async () => (await checkDesktopV2Backend(cfg.backendUrl, 1500)).compatible,
    restart: async () => {
      if (isQuitting) return;
      const status = backendProcess.status();
      process.stderr.write(
        `[main] Backend health failed repeatedly; restarting managed service ` +
        `(pid=${status.pid ?? "none"}, running=${status.running})\n`,
      );

      if (status.running) {
        backendProcess.stop();
        await new Promise((resolve) => setTimeout(resolve, 400));
      } else {
        backendProcess.markExternalHealthy(false);
        if (await checkPort(cfg.backendPort, 500)) {
          throw new Error(`port ${cfg.backendPort} is occupied by an unhealthy external service`);
        }
      }

      const started = backendProcess.start();
      if (!started.ok) throw new Error(started.error || "backend restart failed");
      const ready = await waitForDesktopV2Backend(
        cfg.backendUrl,
        cfg.startupTimeoutMs,
        cfg.healthPollIntervalMs,
      );
      if (!ready.compatible) throw new Error(ready.error || "backend did not become v2 compatible");
      process.stdout.write("[main] Backend watchdog restart succeeded\n");
    },
  });

  backendWatchdogTimer = setInterval(() => {
    void watchdog.checkOnce().then((result) => {
      if (result.kind === "degraded") {
        process.stderr.write(
          `[main] Backend health check failed (${result.consecutiveFailures}/3)\n`,
        );
      } else if (result.kind === "restart_failed") {
        process.stderr.write(`[main] Backend watchdog restart failed: ${result.error}\n`);
      }
    });
  }, 5000);
}

function stopBackendWatchdog(): void {
  if (!backendWatchdogTimer) return;
  clearInterval(backendWatchdogTimer);
  backendWatchdogTimer = null;
}

function marklongPluginBundleDirectory(): string {
  return app.isPackaged
    ? path.join(process.resourcesPath, "marklong-plugin")
    : path.join(cfg.repoRoot, "src", "app", "backend", "dist", "marklong-bridge-riscv64");
}

/**
 * Runs only when an installer or support technician explicitly requested a
 * repair and attested that LongWork has no active task. It has no renderer or
 * tray surface, so normal desktop startup never writes to the shared box.
 */
async function runMarklongPluginMaintenance(): Promise<void> {
  if (!pluginMaintenanceRequested) return;
  if (!hermesLanBridge) {
    throw new Error("Hermes LAN bridge is unavailable; plugin repair cannot continue");
  }
  const result = await deployMarklongPlugin({
    bundleDirectory: marklongPluginBundleDirectory(),
    bridgeUrl: hermesLanBridge.url,
    bridgeToken: enterpriseCredentialStore.getOrCreateBridgeToken(),
    idleConfirmed: pluginMaintenanceIdleConfirmed,
    adbPath: process.env.TOKEN_TOOL_MARKLONG_ADB_PATH?.trim() || "adb",
    adbSerial: process.env.TOKEN_TOOL_MARKLONG_ADB_SERIAL,
  });
  process.stdout.write(`[main] Marklong plugin repair completed for ${result.serial}\n`);
}

// --------------- Clean Shutdown ---------------
async function shutdown(): Promise<void> {
  if (isQuitting) return;
  isQuitting = true;
  stopBackendWatchdog();
  if (hermesLanBridge) {
    await hermesLanBridge.close();
    hermesLanBridge = null;
  }
  process.stdout.write("[main] Shutting down managed child processes...\n");
  destroyFloatingWindow();
  // OTel Collector persists across app restarts — do NOT stop it here
  if (cfg.backendManaged) backendProcess.stop();
}

// --------------- App Lifecycle ---------------
// P2 fix: allow overriding userData via env var so the single-instance lock
// can succeed on machines where %APPDATA%/tokreduce-desktop is not writable.
// Must be set BEFORE requestSingleInstanceLock() — Electron reads userData
// to create the lock file at startup.
const _userDataOverride =
  process.env.TOKEN_TOOL_USER_DATA_DIR || process.env.TOKEN_TOOL_DATA_DIR;
if (_userDataOverride) {
  app.setPath("userData", _userDataOverride);
  // requestSingleInstanceLock() writes a lock file inside userData,
  // but app.setPath() does not create the directory.
  if (!fs.existsSync(_userDataOverride)) {
    fs.mkdirSync(_userDataOverride, { recursive: true });
  }
}

const gotSingleInstanceLock = app.requestSingleInstanceLock();

if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    showFloatingWindow();
    expandFloatingWindow();
  });

  app.whenReady().then(async () => {
    // Load config now that app state is available
    cfg = loadConfig(app.isPackaged, app.getPath("userData"));

    // Only register login autostart when explicitly opted in via environment variable.
    if (process.env.TOKEN_TOOL_OPEN_AT_LOGIN === "1") {
      app.setLoginItemSettings({ openAtLogin: true });
    }

    // Ensure data directory exists
    const fs = await import("fs");
    if (!fs.existsSync(cfg.dataDir)) {
      fs.mkdirSync(cfg.dataDir, { recursive: true });
    }

    // Create managed processes
    otelcolProcess = new ManagedProcess({
      name: "otelcol",
      cwd: cfg.repoRoot,
      command: cfg.otelcolExe,
      args: cfg.otelcolArgs,
    });

    enterpriseCredentialStore = new EnterpriseCredentialStore(
      path.join(app.getPath("userData"), "enterprise-secrets.json"),
      safeStorage,
    );
    try {
      await provisionTraceEnrollmentFromEnvironment(enterpriseCredentialStore, {
        configPath: path.join(app.getPath("userData"), "enterprise-trace.json"),
      });
    } catch {
      // Trace must never hold up the local product or LongWork task execution.
      process.stderr.write("[main] Trace enrollment unavailable; continuing without Trace\n");
    } finally {
      delete process.env.TOKENREDUCE_TRACE_ENROLLMENT_SECRET;
    }
    backendProcess = new ManagedProcess({
      name: "backend",
      cwd: cfg.backendDir,
      command: cfg.backendExe,
      args: cfg.backendExeArgs,
      env: buildManagedBackendEnvironment(),
    });

    registerIpcHandlers();

    if (!pluginMaintenanceRequested) {
      // Create floating ball window
      const floatingPreloadPath = path.join(__dirname, "floating-preload.js");
      createFloatingWindow(floatingPreloadPath);
      process.stdout.write("[main] Floating ball window created\n");
      createTray({
        showFloatingWindow: () => {
          showFloatingWindow();
          expandFloatingWindow();
        },
        hideFloatingWindow,
      });

      // Handle quit from tray
      app.on("tokreduce:quit-from-tray" as any, async () => {
        await shutdown();
        destroyTray();
        app.quit();
      });
    }

    await performStartup();
    if (pluginMaintenanceRequested) {
      try {
        await runMarklongPluginMaintenance();
      } catch (error) {
        const message = error instanceof Error ? error.message : "plugin repair failed";
        process.stderr.write(`[main] Marklong plugin repair failed: ${message}\n`);
        process.exitCode = 1;
      } finally {
        await shutdown();
        app.quit();
      }
    }
  });

  app.on("window-all-closed", () => {
    // On Windows, tray keeps app alive; do not quit
  });

  app.on("before-quit", async () => {
    await shutdown();
    destroyTray();
  });

  app.on("activate", () => {
    if (pluginMaintenanceRequested) return;
    showFloatingWindow();
    expandFloatingWindow();
  });
}

process.on("uncaughtException", (err) => {
  process.stderr.write(`[main:uncaught] ${err.stack || err.message}\n`);
});
