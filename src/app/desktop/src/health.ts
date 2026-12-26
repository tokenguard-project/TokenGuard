import * as http from "http";

export interface HealthResult {
  ok: boolean;
  statusCode?: number;
  latencyMs: number;
  error?: string;
  body?: string;
}

export type DesktopV2BackendReason = "compatible" | "incompatible" | "unreachable";

export interface DesktopV2BackendResult extends HealthResult {
  compatible: boolean;
  reason: DesktopV2BackendReason;
}

const DESKTOP_LIVE_V2_CAPABILITY = "desktop_live_v2";

function checkUrlWithBody(url: string, timeoutMs: number = 5000): Promise<HealthResult> {
  return new Promise((resolve) => {
    const startedAt = Date.now();
    const req = http.get(
      url,
      { timeout: timeoutMs, agent: false },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk: string) => {
          body += chunk;
        });
        res.on("end", () => {
          resolve({
            ok: res.statusCode !== undefined && res.statusCode >= 200 && res.statusCode < 400,
            statusCode: res.statusCode,
            latencyMs: Date.now() - startedAt,
            body: body.slice(0, 400),
          });
        });
      },
    );

    req.on("timeout", () => {
      req.destroy();
      resolve({ ok: false, error: `timeout after ${timeoutMs}ms`, latencyMs: Date.now() - startedAt });
    });

    req.on("error", (err: NodeJS.ErrnoException) => {
      resolve({ ok: false, error: err.message, latencyMs: Date.now() - startedAt });
    });
  });
}

export async function checkDesktopV2Backend(
  backendUrl: string,
  timeoutMs: number = 5000,
): Promise<DesktopV2BackendResult> {
  const health = await checkUrlWithBody(`${backendUrl}/health`, timeoutMs);
  const successfulStatus = health.statusCode !== undefined
    && health.statusCode >= 200
    && health.statusCode < 300;

  if (!successfulStatus) {
    return {
      ...health,
      ok: false,
      compatible: false,
      reason: "unreachable",
    };
  }

  try {
    const payload = JSON.parse(health.body ?? "") as {
      capabilities?: unknown;
    };
    const compatible = Array.isArray(payload.capabilities)
      && payload.capabilities.includes(DESKTOP_LIVE_V2_CAPABILITY);
    return {
      ...health,
      ok: true,
      compatible,
      reason: compatible ? "compatible" : "incompatible",
      error: compatible ? undefined : `missing ${DESKTOP_LIVE_V2_CAPABILITY} capability`,
    };
  } catch {
    return {
      ...health,
      ok: true,
      compatible: false,
      reason: "incompatible",
      error: "invalid backend health response",
    };
  }
}

export async function waitForDesktopV2Backend(
  backendUrl: string,
  timeoutMs: number,
  pollIntervalMs: number,
): Promise<DesktopV2BackendResult> {
  const deadline = Date.now() + timeoutMs;
  let lastResult: DesktopV2BackendResult = {
    ok: false,
    compatible: false,
    reason: "unreachable",
    latencyMs: 0,
  };

  while (Date.now() < deadline) {
    lastResult = await checkDesktopV2Backend(backendUrl, 5000);
    if (lastResult.compatible || lastResult.reason === "incompatible") {
      return lastResult;
    }
    await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
  }
  return lastResult;
}
