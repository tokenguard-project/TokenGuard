import { EnterpriseCredentialStore } from "./enterprise-credential-store";

const FULL_DIAGNOSTIC_MAX_WINDOW_MS = 2 * 60 * 60 * 1000;
const DISABLED_FULL_DIAGNOSTIC_UNTIL = "1970-01-01T00:00:00.000Z";

type EnterpriseBackendEnvironmentOptions = {
  traceOutboxDir: string;
  /** Deployment-only controls; never sourced from renderer IPC. */
  deploymentEnvironment?: Record<string, string | undefined>;
  /** Injectable only to make the bounded-window contract deterministic. */
  now?: Date;
};

/**
 * Builds the only secret-bearing environment passed to the managed backend.
 * This is intentionally main-process-only: callers must not serialize this
 * object into floating-panel detail or action responses.
 */
export function buildEnterpriseBackendEnvironment(
  credentials: EnterpriseCredentialStore,
  options: EnterpriseBackendEnvironmentOptions,
): Record<string, string> {
  const model = credentials.getModelApiKeySummary();
  const environment: Record<string, string> = {
    TOKEN_TOOL_HERMES_BRIDGE_TOKEN: credentials.getOrCreateBridgeToken(),
    // An explicit empty value prevents a terminal or legacy repo config from
    // silently supplying an unapproved API key to an enterprise deployment.
    ANALYSIS_API_KEY: credentials.getModelApiKeyForBackend() ?? "",
    ANALYSIS_API_BASE: model.endpoint,
    ANALYSIS_MODEL: model.model,
    TOKEN_TOOL_ENTERPRISE_TRACE_ENABLED: "0",
    // Managed children inherit their parent environment.  Always override the
    // backend-prefixed settings so only the deployment-only TOKENREDUCE_*
    // controls below can request a temporary full diagnostic session.
    TOKEN_TOOL_ENTERPRISE_TRACE_FULL_NEXT_SESSION: "0",
    TOKEN_TOOL_ENTERPRISE_TRACE_FULL_UNTIL_UTC: DISABLED_FULL_DIAGNOSTIC_UNTIL,
  };
  const trace = credentials.getTraceEnrollmentForBackend();
  if (trace === null) return environment;

  return {
    ...environment,
    TOKEN_TOOL_ENTERPRISE_TRACE_ENABLED: "1",
    TOKEN_TOOL_ENTERPRISE_TRACE_ENDPOINT: trace.endpoint,
    TOKEN_TOOL_ENTERPRISE_TRACE_TENANT_ID: trace.tenantId,
    TOKEN_TOOL_ENTERPRISE_TRACE_DEVICE_ID: trace.deviceId,
    TOKEN_TOOL_ENTERPRISE_TRACE_DEVICE_CREDENTIAL: trace.deviceCredential,
    TOKEN_TOOL_ENTERPRISE_TRACE_OUTBOX_DIR: options.traceOutboxDir,
    ...buildFullDiagnosticEnvironment(options),
  };
}

function buildFullDiagnosticEnvironment(
  options: EnterpriseBackendEnvironmentOptions,
): Record<string, string> {
  const environment = options.deploymentEnvironment ?? process.env;
  if (environment.TOKENREDUCE_TRACE_FULL_NEXT_SESSION !== "1") return {};

  const untilText = environment.TOKENREDUCE_TRACE_FULL_UNTIL_UTC?.trim();
  if (!untilText || !untilText.endsWith("Z")) return {};
  const until = new Date(untilText);
  const now = options.now ?? new Date();
  if (Number.isNaN(until.getTime()) || until <= now) return {};
  if (until.getTime() - now.getTime() > FULL_DIAGNOSTIC_MAX_WINDOW_MS) return {};

  return {
    TOKEN_TOOL_ENTERPRISE_TRACE_FULL_NEXT_SESSION: "1",
    TOKEN_TOOL_ENTERPRISE_TRACE_FULL_UNTIL_UTC: until.toISOString(),
  };
}
