import * as http from "http";
import * as net from "net";
import * as os from "os";

const HERMES_ROUTE_PREFIX = "/api/hermes-bridge";
const MAX_REQUEST_BYTES = 8 * 1024 * 1024;
const FORWARD_TIMEOUT_MS = 10_000;

export interface HermesLanBridge {
  url: string;
  close(): Promise<void>;
}

export interface HermesLanBridgeOptions {
  backendPort: number;
  listenHost?: string;
  listenPort?: number;
  networkInterfaces?: () => NodeJS.Dict<os.NetworkInterfaceInfo[]>;
}

export class HermesLanBridgeError extends Error {
  constructor(readonly code: "INVALID_LISTEN_HOST" | "LISTEN_FAILED") {
    super(code);
    this.name = "HermesLanBridgeError";
  }
}

/**
 * Chooses one real IPv4 address for the narrow Hermes LAN listener.
 * An explicit deployment value is preferable when a host has several adapters.
 */
export function selectHermesLanHost(
  interfaces: NodeJS.Dict<os.NetworkInterfaceInfo[]>,
  configuredHost?: string,
): string | null {
  if (configuredHost?.trim()) {
    const host = configuredHost.trim();
    if (!isLanIpv4(host)) throw new HermesLanBridgeError("INVALID_LISTEN_HOST");
    return host;
  }

  const candidates = Object.entries(interfaces)
    .flatMap(([name, entries]) => (entries ?? []).map((entry) => ({ name, entry })))
    .filter(({ entry }) => isLanIpv4(entry.address) && !entry.internal && isIpv4(entry.family))
    .sort((left, right) => interfacePriority(left.name) - interfacePriority(right.name) || left.name.localeCompare(right.name));
  return candidates[0]?.entry.address ?? null;
}

/**
 * Exposes only the authenticated Hermes bridge routes on a selected LAN IPv4.
 * The product backend itself remains bound to loopback.
 */
export async function startHermesLanBridge(
  options: HermesLanBridgeOptions,
): Promise<HermesLanBridge | null> {
  const listenHost = options.listenHost ?? selectHermesLanHost(
    (options.networkInterfaces ?? os.networkInterfaces)(),
    process.env.TOKEN_TOOL_HERMES_LAN_HOST,
  );
  if (listenHost === null) return null;
  // Explicit loopback is useful for isolated tests only. Automatic production
  // selection remains LAN-only through selectHermesLanHost above.
  if (!isLanIpv4(listenHost) && listenHost !== "127.0.0.1") {
    throw new HermesLanBridgeError("INVALID_LISTEN_HOST");
  }
  if (!Number.isInteger(options.backendPort) || options.backendPort < 1 || options.backendPort > 65535) {
    throw new HermesLanBridgeError("LISTEN_FAILED");
  }

  const server = http.createServer((request, response) => {
    forwardHermesRequest(request, response, options.backendPort);
  });
  server.requestTimeout = FORWARD_TIMEOUT_MS;
  server.headersTimeout = FORWARD_TIMEOUT_MS;

  const port = options.listenPort ?? options.backendPort;
  try {
    await listen(server, listenHost, port);
  } catch {
    server.close();
    throw new HermesLanBridgeError("LISTEN_FAILED");
  }
  const address = server.address();
  if (!address || typeof address === "string") {
    await closeServer(server);
    throw new HermesLanBridgeError("LISTEN_FAILED");
  }
  return {
    url: `http://${listenHost}:${address.port}`,
    close: () => closeServer(server),
  };
}

function forwardHermesRequest(
  request: http.IncomingMessage,
  response: http.ServerResponse,
  backendPort: number,
): void {
  const method = request.method ?? "GET";
  const requestPath = request.url ?? "/";
  if (!isAllowedRoute(requestPath)) {
    reject(response, 404, "not found");
    request.resume();
    return;
  }
  if (method !== "GET" && method !== "POST") {
    reject(response, 405, "method not allowed");
    request.resume();
    return;
  }
  if (declaredContentLengthExceedsLimit(request.headers["content-length"])) {
    reject(response, 413, "payload too large");
    request.resume();
    return;
  }

  let rejected = false;
  let receivedBytes = 0;
  const upstream = http.request({
    host: "127.0.0.1",
    port: backendPort,
    path: requestPath,
    method,
    headers: selectedHeaders(request.headers),
  }, (upstreamResponse) => {
    if (rejected) {
      upstreamResponse.resume();
      return;
    }
    response.writeHead(upstreamResponse.statusCode ?? 502, upstreamResponse.headers);
    upstreamResponse.pipe(response);
  });
  upstream.setTimeout(FORWARD_TIMEOUT_MS, () => upstream.destroy(new Error("upstream timeout")));
  upstream.once("error", () => {
    if (!rejected && !response.headersSent) reject(response, 502, "bridge unavailable");
  });
  request.on("data", (chunk: Buffer) => {
    receivedBytes += chunk.length;
    if (receivedBytes <= MAX_REQUEST_BYTES || rejected) return;
    rejected = true;
    request.unpipe(upstream);
    upstream.destroy();
    reject(response, 413, "payload too large");
    request.resume();
  });
  request.pipe(upstream);
}

function isAllowedRoute(requestPath: string): boolean {
  try {
    const pathname = new URL(requestPath, "http://bridge.invalid").pathname;
    return pathname === HERMES_ROUTE_PREFIX || pathname.startsWith(`${HERMES_ROUTE_PREFIX}/`);
  } catch {
    return false;
  }
}

function selectedHeaders(headers: http.IncomingHttpHeaders): http.OutgoingHttpHeaders {
  const forwarded: http.OutgoingHttpHeaders = {};
  for (const name of ["authorization", "accept", "content-type", "content-length"]) {
    const value = headers[name];
    if (typeof value === "string") forwarded[name] = value;
  }
  return forwarded;
}

function declaredContentLengthExceedsLimit(value: string | string[] | undefined): boolean {
  if (value === undefined) return false;
  if (Array.isArray(value) || !/^\d+$/.test(value)) return true;
  const parsed = Number(value);
  return !Number.isSafeInteger(parsed) || parsed > MAX_REQUEST_BYTES;
}

function reject(response: http.ServerResponse, statusCode: number, message: string): void {
  if (response.headersSent || response.writableEnded) return;
  response.writeHead(statusCode, { "content-type": "application/json" });
  response.end(JSON.stringify({ detail: message }));
}

function listen(server: http.Server, host: string, port: number): Promise<void> {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => {
      server.off("error", reject);
      resolve();
    });
  });
}

function closeServer(server: http.Server): Promise<void> {
  return new Promise((resolve) => server.close(() => resolve()));
}

function isIpv4(family: string | number): boolean {
  return family === "IPv4" || family === 4;
}

function isLanIpv4(address: string): boolean {
  if (net.isIP(address) !== 4) return false;
  const [first, second] = address.split(".").map(Number);
  return first !== 0 && first !== 127 && !(first === 169 && second === 254);
}

function interfacePriority(name: string): number {
  return /wi-?fi|wlan|wireless/i.test(name) ? 0 : 1;
}
