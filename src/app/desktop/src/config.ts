import * as path from "path";
import * as fs from "fs";

export type DesktopFlavor = "full" | "marklong";

export interface DesktopConfig {
  backendPort: number;
  otelcolGrpcPort: number;
  otelcolHttpPort: number;
  backendHost: string;
  backendUrl: string;
  backendManaged: boolean;
  backendDir: string;
  repoRoot: string;
  backendExe: string;
  backendExeArgs: string[];
  otelcolExe: string;
  otelcolArgs: string[];
  otelOtlpEndpoint: string;
  skipOtelCollector: boolean;
  startupTimeoutMs: number;
  healthPollIntervalMs: number;
  debug: boolean;
  production: boolean;
  packaged: boolean;
  flavor: DesktopFlavor;
  dataDir: string;
  dbPath: string;
  otelcolConfigPath: string;
}

function readPackagedFlavor(): string | undefined {
  // 打包产物里 electron-builder 会往 package.json 注入 tokenReduceFlavor；
  // 开发态这个字段不存在，读不到就当没有。
  try {
    const manifestPath = path.resolve(__dirname, "..", "package.json");
    const parsed = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
      tokenReduceFlavor?: unknown;
    };
    return typeof parsed.tokenReduceFlavor === "string"
      ? parsed.tokenReduceFlavor.trim().toLowerCase()
      : undefined;
  } catch {
    return undefined;
  }
}

function resolveFlavor(): DesktopFlavor {
  // 环境变量优先，其次打包时注入的清单字段，都没有就是完整形态。
  for (const candidate of [
    process.env.TOKEN_TOOL_FLAVOR?.trim().toLowerCase(),
    readPackagedFlavor(),
  ]) {
    if (candidate === "marklong" || candidate === "full") return candidate;
  }
  return "full";
}

function isCollectorSupported(): boolean {
  // No prebuilt OTel Collector binary for RISC-V. The backend handles
  // OTLP ingestion natively on these architectures.
  if (process.arch === "riscv64") return false;
  return true;
}

function otelEndpoint(backendPort: number, collectorSkipped: boolean): string {
  if (collectorSkipped) return `http://localhost:${backendPort}`;
  return `http://localhost:4318`;
}

function otelcolBinaryName(): string {
  return process.platform === "win32" ? "otelcol-contrib.exe" : "otelcol-contrib";
}

function backendBinaryName(): string {
  return process.platform === "win32" ? "backend.exe" : "backend";
}

function isLoopbackHost(hostname: string): boolean {
  const normalized = hostname.replace(/^\[|\]$/g, "").toLowerCase();
  return normalized === "localhost" || normalized === "127.0.0.1" || normalized === "::1";
}

function readPersistedBackendUrl(dataDir: string): string | undefined {
  const configuredPath = process.env.TOKEN_TOOL_BACKEND_CONFIG?.trim();
  const configPath = configuredPath || path.join(dataDir, "backend-config.json");
  if (!fs.existsSync(configPath)) return undefined;

  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(configPath, "utf8"));
  } catch {
    throw new Error(`TOKEN_TOOL_BACKEND_CONFIG is not valid JSON: ${configPath}`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`TOKEN_TOOL_BACKEND_CONFIG must contain an object: ${configPath}`);
  }
  const backendUrl = (parsed as { backendUrl?: unknown }).backendUrl;
  if (typeof backendUrl !== "string" || !backendUrl.trim()) {
    throw new Error(`TOKEN_TOOL_BACKEND_CONFIG must define backendUrl: ${configPath}`);
  }
  return backendUrl.trim();
}

function parseBackendAddress(defaultPort: number, dataDir: string): {
  url: string;
  host: string;
  port: number;
  managed: boolean;
} {
  const configured = process.env.TOKEN_TOOL_BACKEND_URL?.trim() || readPersistedBackendUrl(dataDir);
  const rawUrl = configured || `http://127.0.0.1:${defaultPort}`;
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error("TOKEN_TOOL_BACKEND_URL must be an absolute http(s) URL");
  }
  if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname) {
    throw new Error("TOKEN_TOOL_BACKEND_URL must be an absolute http(s) URL");
  }

  const port = parsed.port
    ? Number.parseInt(parsed.port, 10)
    : parsed.protocol === "https:"
      ? 443
      : 80;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error("TOKEN_TOOL_BACKEND_URL must use a valid port");
  }

  const url = parsed.toString().replace(/\/+$/, "");
  const managed = isLoopbackHost(parsed.hostname) && process.env.TOKEN_TOOL_BACKEND_MANAGED !== "0";
  return { url, host: parsed.hostname, port, managed };
}

function pythonCommand(): string {
  if (process.env.TOKEN_TOOL_PYTHON) return process.env.TOKEN_TOOL_PYTHON;
  const venvPython = process.platform === "win32"
    ? path.resolve(__dirname, "..", "..", "..", "..", "src", "app", "backend", ".venv", "Scripts", "python.exe")
    : path.resolve(__dirname, "..", "..", "..", "..", "src", "app", "backend", ".venv", "bin", "python3");
  try {
    if (fs.existsSync(venvPython)) return venvPython;
  } catch { /* fall through */ }
  if (process.platform === "win32") return "py";
  return "python3";
}

export function loadConfig(isPackaged: boolean, dataDir?: string): DesktopConfig {
  const repoRoot = path.resolve(__dirname, "..", "..", "..", "..");
  const resourcesDir = isPackaged ? process.resourcesPath! : repoRoot;

  const backendPort = parseInt(process.env.TOKEN_TOOL_BACKEND_PORT || "8000", 10);
  const production = process.env.TOKEN_TOOL_PRODUCTION === "1";
  const flavor = resolveFlavor();
  // 交付形态不装 OTel Collector：它只服务本机 Claude Code / OpenClaw。
  const skipOtelCollector = !isCollectorSupported() || flavor === "marklong";
  const debug = process.env.TOKEN_TOOL_DESKTOP_DEBUG === "1";
  const resolvedDataDir = dataDir || process.env.TOKEN_TOOL_DATA_DIR || path.join(process.cwd(), "data");

  const backendAddress = parseBackendAddress(backendPort, resolvedDataDir);

  // ---- backend ----
  // Packaged mode: use the PyInstaller-built backend binary in resourcesDir.
  // Dev mode: use the backend entry point so platform event-loop policy is
  // configured before Uvicorn creates its server loop.
  const backendExe = isPackaged
    ? path.join(resourcesDir, "backend", backendBinaryName())
    : pythonCommand();

  const backendDir = isPackaged
    ? path.join(resourcesDir, "backend")
    : path.join(repoRoot, "src", "app", "backend");

  const backendExeArgs = isPackaged
    ? ["--host", "127.0.0.1", "--port", String(backendPort)]
    : [path.join(repoRoot, "src", "app", "backend", "run_backend.py"), "--host", "127.0.0.1", "--port", String(backendPort)];

  // ---- data directories ----
  // ---- OTel Collector ----
  const otelcolHttpPort = parseInt(process.env.TOKEN_TOOL_OTELCOL_HTTP_PORT || "4318", 10);
  const otelcolGrpcPort = parseInt(process.env.TOKEN_TOOL_OTELCOL_GRPC_PORT || "4317", 10);
  const otelcolConfigPath = path.join(resourcesDir, "otel", "otelcol.yaml");
  const otelcolBinary = otelcolBinaryName();
  const otelcolExe = isPackaged
    ? path.join(resourcesDir, "otel", otelcolBinary)
    : path.join(repoRoot, "otel", otelcolBinary);
  const otelcolArgs = ["--config", otelcolConfigPath];

  return {
    backendPort,
    otelcolGrpcPort,
    otelcolHttpPort,
    backendHost: backendAddress.host,
    backendUrl: backendAddress.url,
    backendManaged: backendAddress.managed,
    backendDir,
    repoRoot,
    backendExe,
    backendExeArgs,
    otelcolExe,
    otelcolArgs,
    otelOtlpEndpoint: otelEndpoint(backendPort, skipOtelCollector),
    skipOtelCollector,
    startupTimeoutMs: parseInt(process.env.TOKEN_TOOL_STARTUP_TIMEOUT || "60000", 10),
    healthPollIntervalMs: 800,
    debug,
    production,
    packaged: isPackaged,
    flavor,
    dataDir: resolvedDataDir,
    dbPath: path.join(resolvedDataDir, "token_tool.db"),
    otelcolConfigPath,
  };
}
