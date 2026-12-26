import * as crypto from "crypto";
import * as fs from "fs";
import * as path from "path";

/** Electron safeStorage-compatible boundary kept out of renderer code. */
export interface SafeStorageAdapter {
  isEncryptionAvailable(): boolean;
  encryptString(value: string): Buffer;
  decryptString(value: Buffer): string;
}

export const DEFAULT_MODEL_CONNECTION = Object.freeze({
  endpoint: "https://api.deepseek.com/v1",
  model: "deepseek-chat",
});

export type ModelApiKeySummary = {
  configured: boolean;
  masked: string | null;
  endpoint: string;
  model: string;
};

export type TraceEnrollment = {
  endpoint: string;
  tenantId: string;
  deviceId: string;
  deviceCredential: string;
};

type SecretField = "model_api_key" | "bridge_token" | "trace_device_credential" | "trace_enrollment";

type PersistedCredentialRecord = {
  version: 1;
  model_api_key?: string;
  bridge_token?: string;
  trace_device_credential?: string;
  trace_enrollment?: string;
};

const EMPTY_RECORD: PersistedCredentialRecord = { version: 1 };

export class EnterpriseCredentialStoreError extends Error {
  constructor(
    readonly code: "SECRET_STORAGE_UNAVAILABLE" | "SECRET_STORAGE_FAILED" | "SECRET_STORE_CORRUPT" | "INVALID_SECRET",
  ) {
    super(code);
    this.name = "EnterpriseCredentialStoreError";
  }
}

/**
 * Main-process-only credential persistence.  Callers must never forward the
 * return values of the `ForBackend` methods over IPC to a renderer.
 */
export class EnterpriseCredentialStore {
  constructor(
    private readonly storagePath: string,
    private readonly safeStorage: SafeStorageAdapter,
  ) {}

  getModelApiKeySummary(): ModelApiKeySummary {
    const record = this.readRecord();
    return {
      configured: Boolean(record.model_api_key),
      masked: record.model_api_key ? "••••••••" : null,
      endpoint: DEFAULT_MODEL_CONNECTION.endpoint,
      model: DEFAULT_MODEL_CONNECTION.model,
    };
  }

  saveModelApiKey(apiKey: string): void {
    const record = this.readRecord();
    record.model_api_key = this.encrypt(this.requireSecret(apiKey));
    this.writeRecord(record);
  }

  getModelApiKeyForBackend(): string | null {
    return this.readSecret("model_api_key");
  }

  getOrCreateBridgeToken(): string {
    const existing = this.readSecret("bridge_token");
    if (existing) return existing;

    const record = this.readRecord();
    const token = crypto.randomBytes(32).toString("base64url");
    record.bridge_token = this.encrypt(token);
    this.writeRecord(record);
    return token;
  }

  saveTraceDeviceCredential(credential: string): void {
    const record = this.readRecord();
    record.trace_device_credential = this.encrypt(this.requireSecret(credential));
    this.writeRecord(record);
  }

  getTraceDeviceCredentialForBackend(): string | null {
    return this.readSecret("trace_device_credential");
  }

  saveTraceEnrollment(enrollment: TraceEnrollment): void {
    const normalized = normalizeTraceEnrollment(enrollment);
    const record = this.readRecord();
    record.trace_enrollment = this.encrypt(JSON.stringify(normalized));
    this.writeRecord(record);
  }

  getTraceEnrollmentForBackend(): TraceEnrollment | null {
    const serialized = this.readSecret("trace_enrollment");
    if (serialized === null) return null;
    try {
      return normalizeTraceEnrollment(JSON.parse(serialized));
    } catch {
      throw new EnterpriseCredentialStoreError("SECRET_STORE_CORRUPT");
    }
  }

  private requireSecret(value: string): string {
    if (typeof value !== "string" || value.trim().length === 0) {
      throw new EnterpriseCredentialStoreError("INVALID_SECRET");
    }
    return value.trim();
  }

  private readSecret(field: SecretField): string | null {
    const encrypted = this.readRecord()[field];
    if (!encrypted) return null;
    this.assertEncryptionAvailable();
    try {
      const value = this.safeStorage.decryptString(Buffer.from(encrypted, "base64"));
      if (typeof value !== "string" || value.length === 0) {
        throw new Error("empty decrypted value");
      }
      return value;
    } catch (error) {
      if (error instanceof EnterpriseCredentialStoreError) throw error;
      throw new EnterpriseCredentialStoreError("SECRET_STORAGE_FAILED");
    }
  }

  private encrypt(value: string): string {
    this.assertEncryptionAvailable();
    try {
      return this.safeStorage.encryptString(value).toString("base64");
    } catch {
      throw new EnterpriseCredentialStoreError("SECRET_STORAGE_FAILED");
    }
  }

  private assertEncryptionAvailable(): void {
    if (!this.safeStorage.isEncryptionAvailable()) {
      throw new EnterpriseCredentialStoreError("SECRET_STORAGE_UNAVAILABLE");
    }
  }

  private readRecord(): PersistedCredentialRecord {
    if (!fs.existsSync(this.storagePath)) return { ...EMPTY_RECORD };
    try {
      const parsed: unknown = JSON.parse(fs.readFileSync(this.storagePath, "utf8"));
      if (!isPersistedCredentialRecord(parsed)) {
        throw new Error("invalid credential record");
      }
      return { ...parsed };
    } catch {
      throw new EnterpriseCredentialStoreError("SECRET_STORE_CORRUPT");
    }
  }

  private writeRecord(record: PersistedCredentialRecord): void {
    const directory = path.dirname(this.storagePath);
    fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
    const temporaryPath = `${this.storagePath}.${process.pid}.${crypto.randomUUID()}.tmp`;
    try {
      fs.writeFileSync(temporaryPath, JSON.stringify(record), { encoding: "utf8", mode: 0o600 });
      fs.renameSync(temporaryPath, this.storagePath);
    } catch {
      try {
        fs.rmSync(temporaryPath, { force: true });
      } catch {
        // The credential contents are encrypted and a failed cleanup must not hide the original error.
      }
      throw new EnterpriseCredentialStoreError("SECRET_STORAGE_FAILED");
    }
  }
}

function isPersistedCredentialRecord(value: unknown): value is PersistedCredentialRecord {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  if (record.version !== 1) return false;
  return ["model_api_key", "bridge_token", "trace_device_credential", "trace_enrollment"].every(
    (field) => record[field] === undefined || (typeof record[field] === "string" && record[field].length > 0),
  );
}

function normalizeTraceEnrollment(value: unknown): TraceEnrollment {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("invalid Trace enrollment");
  }
  const record = value as Record<string, unknown>;
  const required = ["endpoint", "tenantId", "deviceId", "deviceCredential"] as const;
  if (Object.keys(record).length !== required.length) {
    throw new Error("invalid Trace enrollment");
  }
  for (const field of required) {
    if (typeof record[field] !== "string" || record[field].trim().length === 0) {
      throw new Error("invalid Trace enrollment");
    }
  }
  const endpoint = new URL(String(record.endpoint).trim());
  if (endpoint.protocol !== "https:" || endpoint.username || endpoint.password) {
    throw new Error("invalid Trace endpoint");
  }
  const identifier = /^[A-Za-z0-9._-]{1,96}$/;
  const tenantId = String(record.tenantId).trim();
  const deviceId = String(record.deviceId).trim();
  if (!identifier.test(tenantId) || !identifier.test(deviceId)) {
    throw new Error("invalid Trace identity");
  }
  return {
    endpoint: String(record.endpoint).trim(),
    tenantId,
    deviceId,
    deviceCredential: String(record.deviceCredential).trim(),
  };
}
