import * as fs from "fs";
import { EnterpriseCredentialStore, TraceEnrollment } from "./enterprise-credential-store";

type TraceEnrollmentEnvironment = Record<string, string | undefined>;

type TraceEnrollmentRequest = {
  method: "POST";
  headers: Record<string, string>;
  body: string;
};

type TraceEnrollmentResponse = {
  ok: boolean;
  status: number;
  json(): Promise<unknown>;
};

export type TraceEnrollmentFetch = (
  url: string,
  request: TraceEnrollmentRequest,
) => Promise<TraceEnrollmentResponse>;

export class TraceEnrollmentProvisioningError extends Error {
  constructor(
    readonly code:
      | "INCOMPLETE_CONFIGURATION"
      | "INVALID_CONFIGURATION"
      | "ENROLLMENT_UNAVAILABLE"
      | "ENROLLMENT_REJECTED"
      | "INVALID_ENROLLMENT_RESPONSE",
  ) {
    super(code);
    this.name = "TraceEnrollmentProvisioningError";
  }
}

type ProvisioningOptions = {
  environment?: TraceEnrollmentEnvironment;
  fetchImpl?: TraceEnrollmentFetch;
  /** Deployment file consulted for any value the environment does not supply. */
  configPath?: string;
};

/**
 * Enroll one installation using deployment-only environment variables.
 * The one-time enrollment secret is never persisted or given to the backend.
 */
export async function provisionTraceEnrollmentFromEnvironment(
  credentials: EnterpriseCredentialStore,
  options: ProvisioningOptions = {},
): Promise<Pick<TraceEnrollment, "endpoint" | "tenantId" | "deviceId"> | null> {
  const environment = options.environment ?? process.env;
  const fileValues = readEnrollmentConfigFile(options.configPath);
  const resolve = (key: (typeof ENROLLMENT_KEYS)[number]): string | undefined =>
    environment[key]?.trim() || fileValues[key]?.trim() || undefined;
  const endpoint = resolve("TOKENREDUCE_TRACE_ENDPOINT");
  const tenantId = resolve("TOKENREDUCE_TRACE_TENANT_ID");
  const enrollmentSecret = resolve("TOKENREDUCE_TRACE_ENROLLMENT_SECRET");
  const configuredValues = [endpoint, tenantId, enrollmentSecret].filter(Boolean);
  if (configuredValues.length === 0) return null;
  if (configuredValues.length !== 3) {
    throw new TraceEnrollmentProvisioningError("INCOMPLETE_CONFIGURATION");
  }

  const traceEndpoint = normalizeTraceBatchEndpoint(endpoint!);
  if (!isIdentifier(tenantId!)) {
    throw new TraceEnrollmentProvisioningError("INVALID_CONFIGURATION");
  }
  const request: TraceEnrollmentRequest = {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ tenant_id: tenantId, enrollment_secret: enrollmentSecret }),
  };

  let response: TraceEnrollmentResponse;
  try {
    response = await (options.fetchImpl ?? defaultFetch)(
      new URL("/v1/device-enroll", traceEndpoint).toString(),
      request,
    );
  } catch {
    throw new TraceEnrollmentProvisioningError("ENROLLMENT_UNAVAILABLE");
  }
  if (response.status !== 201 || !response.ok) {
    throw new TraceEnrollmentProvisioningError("ENROLLMENT_REJECTED");
  }

  let responseBody: unknown;
  try {
    responseBody = await response.json();
  } catch {
    throw new TraceEnrollmentProvisioningError("INVALID_ENROLLMENT_RESPONSE");
  }
  const enrollment = normalizeEnrollmentResponse(responseBody, traceEndpoint, tenantId!);
  credentials.saveTraceEnrollment(enrollment);
  return {
    endpoint: enrollment.endpoint,
    tenantId: enrollment.tenantId,
    deviceId: enrollment.deviceId,
  };
}

function defaultFetch(url: string, request: TraceEnrollmentRequest): Promise<TraceEnrollmentResponse> {
  return globalThis.fetch(url, request) as Promise<TraceEnrollmentResponse>;
}

function normalizeTraceBatchEndpoint(value: string): string {
  let endpoint: URL;
  try {
    endpoint = new URL(value);
  } catch {
    throw new TraceEnrollmentProvisioningError("INVALID_CONFIGURATION");
  }
  if (
    endpoint.protocol !== "https:"
    || endpoint.username
    || endpoint.password
    || endpoint.pathname.replace(/\/+$/, "") !== "/v1/trace-batches"
  ) {
    throw new TraceEnrollmentProvisioningError("INVALID_CONFIGURATION");
  }
  endpoint.hash = "";
  return endpoint.toString();
}

function normalizeEnrollmentResponse(
  value: unknown,
  endpoint: string,
  expectedTenantId: string,
): TraceEnrollment {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new TraceEnrollmentProvisioningError("INVALID_ENROLLMENT_RESPONSE");
  }
  const record = value as Record<string, unknown>;
  const fields = ["tenant_id", "device_id", "device_credential"];
  if (Object.keys(record).length !== fields.length || !fields.every((field) => typeof record[field] === "string")) {
    throw new TraceEnrollmentProvisioningError("INVALID_ENROLLMENT_RESPONSE");
  }
  const tenantId = String(record.tenant_id).trim();
  const deviceId = String(record.device_id).trim();
  const deviceCredential = String(record.device_credential).trim();
  if (tenantId !== expectedTenantId || !isIdentifier(deviceId) || !deviceCredential) {
    throw new TraceEnrollmentProvisioningError("INVALID_ENROLLMENT_RESPONSE");
  }
  return { endpoint, tenantId, deviceId, deviceCredential };
}

const ENROLLMENT_KEYS = [
  "TOKENREDUCE_TRACE_ENDPOINT",
  "TOKENREDUCE_TRACE_TENANT_ID",
  "TOKENREDUCE_TRACE_ENROLLMENT_SECRET",
] as const;

/**
 * Read deployment enrollment values from a JSON file.
 *
 * A missing or malformed file simply means "not configured here": Trace must
 * never be the reason the product fails to start, and the caller already treats
 * an absent configuration as a no-op.
 */
function readEnrollmentConfigFile(configPath: string | undefined): TraceEnrollmentEnvironment {
  if (!configPath || !fs.existsSync(configPath)) return {};

  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(configPath, "utf8"));
  } catch {
    return {};
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};

  const record = parsed as Record<string, unknown>;
  const values: TraceEnrollmentEnvironment = {};
  for (const key of ENROLLMENT_KEYS) {
    const value = record[key];
    if (typeof value === "string") values[key] = value;
  }
  return values;
}

function isIdentifier(value: string): boolean {
  return /^[A-Za-z0-9._-]{1,96}$/.test(value);
}
