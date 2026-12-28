// Shared generation-aware NDJSON request client for the OpenCode V2 and DSH
// plugin hosts (C39 / AD26 / AD27).
//
// The plugin host owns one local bridge child process.  Every request carries
// an epoch (the transport generation) and a unique request_id; replies are
// matched by that pair, never by arrival order.  Business identity -- seq and
// event_id -- is copied unchanged from the caller's Frame, so a retransmission
// keeps its business identity while gaining a fresh request_id.
//
// A line, stream error, child exit, short write or timeout is bound to the
// child and epoch that observed it.  Only waiters of that generation are
// settled; callbacks from an older generation are dropped, so a late exit of
// a timed-out child can never reset its successor.  Nothing here decides an
// event: a local transport failure resolves ``ok:false`` with a stable
// error_code and never fabricates an allow.

import { spawn } from "node:child_process";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { accessSync, constants as fsConstants, statSync } from "node:fs";
import { delimiter, isAbsolute, resolve } from "node:path";
import { createInterface } from "node:readline";
import type { Interface } from "node:readline";

export const PROTOCOL_VERSION = 2;

export type BridgeModule =
  | "src.harness.opencode_v2_bridge"
  | "src.harness.dsh_bridge";

const ALLOWED_MODULES: readonly BridgeModule[] = [
  "src.harness.opencode_v2_bridge",
  "src.harness.dsh_bridge",
];

const BRIDGE_ARGS = (module: BridgeModule): readonly string[] => [
  "-B",
  "-X",
  "utf8",
  "-m",
  module,
];

export const BRIDGE_INVALID_OPTIONS = "BRIDGE_INVALID_OPTIONS";
export const BRIDGE_INVALID_FRAME = "BRIDGE_INVALID_FRAME";
export const BRIDGE_SPAWN_FAILED = "BRIDGE_SPAWN_FAILED";
export const BRIDGE_BAD_FRAME = "BRIDGE_BAD_FRAME";
export const BRIDGE_UNKNOWN_ID = "BRIDGE_UNKNOWN_ID";
export const BRIDGE_TIMEOUT = "BRIDGE_TIMEOUT";
export const BRIDGE_WRITE_FAILED = "BRIDGE_WRITE_FAILED";
export const BRIDGE_STREAM_ERROR = "BRIDGE_STREAM_ERROR";
export const BRIDGE_EXIT = "BRIDGE_EXIT";
export const BRIDGE_RESET = "BRIDGE_RESET";
export const BRIDGE_CLOSED = "BRIDGE_CLOSED";

/** The business frame as defined by the C35 private v=2 protocol. */
export interface Frame {
  readonly seq: number;
  readonly event_id: string;
  readonly scope: Record<string, unknown>;
  readonly event: Record<string, unknown>;
}

/** The correlated reply; a local transport failure is also a Reply. */
export interface Reply {
  readonly v: 2;
  readonly epoch: number;
  readonly request_id: string;
  readonly ok: boolean;
  readonly result?: Record<string, unknown>;
  readonly delivery_ids?: readonly string[];
  readonly error_code?: string;
  readonly error?: string;
}

/** One in-flight request; keyed in ``pending`` by ``epoch:request_id``. */
export interface Waiter {
  readonly key: string;
  readonly epoch: number;
  readonly request_id: string;
  readonly child: ChildProcessWithoutNullStreams;
  timer: ReturnType<typeof setTimeout> | null;
  readonly resolve: (reply: Reply) => void;
}

/** A recorded transport gap; gaps are never reported as host deliveries. */
export interface BridgeGap {
  readonly epoch: number;
  readonly error_code: string;
  readonly reason: string;
  readonly request_id?: string;
}

export interface BridgeClientOptions {
  readonly python: string;
  readonly root: string;
  readonly module: BridgeModule;
  readonly timeoutMs: number;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly spawnFn?: typeof spawn;
}

/** Raised synchronously when the launch options cannot form a valid bridge. */
export class BridgeClientConfigError extends Error {
  readonly code = BRIDGE_INVALID_OPTIONS;

  constructor(message: string) {
    super(message);
    this.name = "BridgeClientConfigError";
  }
}

function failConfig(message: string): never {
  throw new BridgeClientConfigError(message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function normalizePathForCompare(value: string): string {
  const resolved = resolve(value);
  return process.platform === "win32" ? resolved.toLowerCase() : resolved;
}

function buildChildEnv(
  baseEnv: Readonly<Record<string, string | undefined>>,
  extraEnv: Readonly<Record<string, string | undefined>> | undefined,
  root: string,
): NodeJS.ProcessEnv {
  const childEnv: NodeJS.ProcessEnv = { ...baseEnv };
  if (extraEnv !== undefined) {
    for (const [key, value] of Object.entries(extraEnv)) {
      if (value === undefined) {
        delete childEnv[key];
      } else {
        childEnv[key] = value;
      }
    }
  }
  const pythonPathKeys = Object.keys(childEnv).filter(
    (key) => key.toLowerCase() === "pythonpath",
  );
  let existingPythonPath = "";
  if (
    typeof childEnv.PYTHONPATH === "string" &&
    childEnv.PYTHONPATH.trim().length > 0
  ) {
    existingPythonPath = childEnv.PYTHONPATH;
  } else {
    for (const key of pythonPathKeys) {
      const candidate = childEnv[key];
      if (typeof candidate === "string" && candidate.trim().length > 0) {
        existingPythonPath = candidate;
        break;
      }
    }
  }
  for (const key of pythonPathKeys) {
    delete childEnv[key];
  }
  const existingEntries = existingPythonPath
    .split(delimiter)
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0);
  const targetKey = normalizePathForCompare(root);
  const alreadyPresent = existingEntries.some(
    (entry) => normalizePathForCompare(entry) === targetKey,
  );
  const mergedEntries = alreadyPresent
    ? existingEntries
    : [root, ...existingEntries];
  childEnv.PYTHONPATH = mergedEntries.join(delimiter);
  childEnv.PYTHONSAFEPATH = "1";
  return childEnv;
}

function localFailure(
  epoch: number,
  requestId: string,
  code: string,
  reason: string,
): Reply {
  return {
    v: PROTOCOL_VERSION,
    epoch,
    request_id: requestId,
    ok: false,
    error_code: code,
    error: reason,
  };
}

function resetCode(reason: string): string {
  switch (reason) {
    case "timeout":
      return BRIDGE_TIMEOUT;
    case "write_failed":
    case "short_write":
      return BRIDGE_WRITE_FAILED;
    case "exit":
      return BRIDGE_EXIT;
    case "stream_error":
      return BRIDGE_STREAM_ERROR;
    case "spawn_failed":
      return BRIDGE_SPAWN_FAILED;
    default:
      return BRIDGE_RESET;
  }
}

function validatePython(python: unknown): string {
  if (typeof python !== "string" || python.trim().length === 0) {
    failConfig("python must name one absolute interpreter path");
  }
  if (!isAbsolute(python)) {
    failConfig("python must be an absolute path, not a bare command");
  }
  let stats;
  try {
    stats = statSync(python);
  } catch {
    failConfig("python path does not exist");
  }
  if (!stats.isFile()) {
    failConfig("python path is not a regular file");
  }
  try {
    accessSync(
      python,
      process.platform === "win32" ? fsConstants.F_OK : fsConstants.X_OK,
    );
  } catch {
    failConfig("python path is not executable");
  }
  return python;
}

function validateRoot(root: unknown): string {
  if (typeof root !== "string" || root.trim().length === 0) {
    failConfig("root must name one absolute directory");
  }
  if (!isAbsolute(root)) {
    failConfig("root must be an absolute path");
  }
  let stats;
  try {
    stats = statSync(root);
  } catch {
    failConfig("root directory does not exist");
  }
  if (!stats.isDirectory()) {
    failConfig("root is not a directory");
  }
  return root;
}

function validateModule(module: unknown): BridgeModule {
  if (
    typeof module !== "string" ||
    !ALLOWED_MODULES.includes(module as BridgeModule)
  ) {
    failConfig("module must name one of the two approved bridges");
  }
  return module as BridgeModule;
}

function validateTimeout(timeoutMs: unknown): number {
  if (!Number.isSafeInteger(timeoutMs) || (timeoutMs as number) <= 0) {
    failConfig("timeoutMs must be a positive integer");
  }
  return timeoutMs as number;
}

function invalidFrameReason(frame: Frame): string | null {
  if (!isRecord(frame)) return "frame must be an object";
  if (!Number.isSafeInteger(frame.seq) || frame.seq <= 0) {
    return "seq must be a positive integer";
  }
  if (typeof frame.event_id !== "string" || frame.event_id.trim() === "") {
    return "event_id must be a non-empty string";
  }
  if (!isRecord(frame.scope)) return "scope must be an object";
  if (!isRecord(frame.event)) return "event must be an object";
  return null;
}

/**
 * One plugin-owned bridge child with per-transport epochs and request ids.
 *
 * Constructing validates the launch options synchronously; nothing is spawned
 * until the first ``request``.  Call ``close`` once the host session ends.
 */
export class BridgeClient {
  /** In-flight requests, keyed by ``epoch:request_id``. */
  readonly pending = new Map<string, Waiter>();
  /** Recorded generation gaps; used for diagnostics and never for delivery. */
  readonly gaps: BridgeGap[] = [];

  readonly #python: string;
  readonly #root: string;
  readonly #module: BridgeModule;
  readonly #timeoutMs: number;
  readonly #env: Readonly<Record<string, string | undefined>> | undefined;
  readonly #spawnFn: typeof spawn;
  #child: ChildProcessWithoutNullStreams | null = null;
  #reader: Interface | null = null;
  #epoch = 0;
  #requestCounter = 0;
  #closed = false;
  #closePromise: Promise<void> | null = null;

  constructor(options: BridgeClientOptions) {
    if (!isRecord(options)) {
      failConfig("options must be an object");
    }
    this.#python = validatePython(options.python);
    this.#root = validateRoot(options.root);
    this.#module = validateModule(options.module);
    this.#timeoutMs = validateTimeout(options.timeoutMs);
    if (options.spawnFn !== undefined && typeof options.spawnFn !== "function") {
      failConfig("spawnFn must be a function when provided");
    }
    if (options.env !== undefined) {
      if (!isRecord(options.env)) {
        failConfig("env must be an object when provided");
      }
      for (const [key, value] of Object.entries(options.env)) {
        if (value !== undefined && typeof value !== "string") {
          failConfig(`env.${key} must be a string or undefined`);
        }
      }
      this.#env = { ...options.env };
    } else {
      this.#env = undefined;
    }
    this.#spawnFn = options.spawnFn ?? spawn;
  }

  /** The current transport generation; zero until the first spawn. */
  get currentEpoch(): number {
    return this.#epoch;
  }

  /** The configured launch module, so a host can assert its own bridge. */
  get module(): BridgeModule {
    return this.#module;
  }

  /** The configured default request timeout in milliseconds. */
  get timeoutMs(): number {
    return this.#timeoutMs;
  }

  /**
   * Send one business frame and resolve with its correlated reply.
   *
   * A local transport failure resolves ``ok:false`` with a stable
   * ``error_code``; it never rejects and never fabricates an allow.
   */
  request(frame: Frame, deadlineMs: number): Promise<Reply> {
    const requestId = `r-${++this.#requestCounter}`;
    const frameProblem = invalidFrameReason(frame);
    if (frameProblem !== null) {
      return Promise.resolve(
        localFailure(this.#epoch, requestId, BRIDGE_INVALID_FRAME, frameProblem),
      );
    }
    if (this.#closed) {
      return Promise.resolve(
        localFailure(
          this.#epoch,
          requestId,
          BRIDGE_CLOSED,
          "bridge client is closed",
        ),
      );
    }
    const timeout =
      Number.isSafeInteger(deadlineMs) && deadlineMs > 0
        ? deadlineMs
        : this.#timeoutMs;
    const child = this.#ensureChild();
    if (child === null) {
      return Promise.resolve(
        localFailure(
          this.#epoch,
          requestId,
          BRIDGE_SPAWN_FAILED,
          "bridge process did not start",
        ),
      );
    }
    const epoch = this.#epoch;
    const key = `${epoch}:${requestId}`;
    let text: string;
    try {
      text =
        JSON.stringify({
          v: PROTOCOL_VERSION,
          epoch,
          request_id: requestId,
          seq: frame.seq,
          event_id: frame.event_id,
          scope: frame.scope,
          event: frame.event,
          deadline_ms: timeout,
        }) + "\n";
    } catch {
      return Promise.resolve(
        localFailure(
          epoch,
          requestId,
          BRIDGE_INVALID_FRAME,
          "frame is not JSON serialisable",
        ),
      );
    }

    return new Promise<Reply>((resolve) => {
      const waiter: Waiter = {
        key,
        epoch,
        request_id: requestId,
        child,
        timer: null,
        resolve,
      };
      this.pending.set(key, waiter);
      this.#syncRef();
      waiter.timer = setTimeout(() => {
        if (this.pending.get(key) !== waiter) return;
        this.reset(child, epoch, "timeout");
      }, timeout);
      try {
        child.stdin.write(text, (error?: Error | null) => {
          if (error) this.reset(child, epoch, "write_failed");
        });
      } catch {
        this.reset(child, epoch, "write_failed");
      }
    });
  }

  /**
   * Settle every waiter that still belongs to ``epoch`` and, when the child is
   * still current, tear that generation down.  Older callbacks are dropped:
   * they can neither settle nor kill a successor generation.
   */
  reset(
    child: ChildProcessWithoutNullStreams,
    epoch: number,
    reason: string,
  ): void {
    const code = resetCode(reason);
    for (const [key, waiter] of [...this.pending]) {
      if (waiter.epoch !== epoch) continue;
      this.pending.delete(key);
      if (waiter.timer !== null) {
        clearTimeout(waiter.timer);
        waiter.timer = null;
      }
      waiter.resolve(
        localFailure(epoch, waiter.request_id, code, `bridge reset: ${reason}`),
      );
    }
    if (this.#child !== child || this.#epoch !== epoch) {
      return;
    }
    this.#recordGap(epoch, code, reason);
    const reader = this.#reader;
    this.#reader = null;
    this.#child = null;
    if (reader !== null) {
      try {
        reader.close();
      } catch {
        // Already closed.
      }
    }
    try {
      child.stdin.end();
    } catch {
      // The pipe is already gone.
    }
    if (!child.killed) {
      try {
        child.kill();
      } catch {
        // The process is already gone.
      }
    }
  }

  /**
   * Stop receiving, settle or invalidate every waiter, release the reader,
   * timers and the controlled bridge.  Calling it twice returns the same
   * promise; afterwards ``request`` fails with ``BRIDGE_CLOSED``.
   */
  close(): Promise<void> {
    if (this.#closePromise !== null) return this.#closePromise;
    this.#closed = true;
    const child = this.#child;
    const epoch = this.#epoch;
    for (const [key, waiter] of [...this.pending]) {
      this.pending.delete(key);
      if (waiter.timer !== null) {
        clearTimeout(waiter.timer);
        waiter.timer = null;
      }
      waiter.resolve(
        localFailure(
          epoch,
          waiter.request_id,
          BRIDGE_CLOSED,
          "bridge client closed",
        ),
      );
    }
    const reader = this.#reader;
    this.#reader = null;
    this.#child = null;
    this.#closePromise = Promise.resolve().then(() => {
      if (reader !== null) {
        try {
          reader.close();
        } catch {
          // Already closed.
        }
      }
      if (child !== null) {
        try {
          child.stdin.end();
        } catch {
          // The pipe is already gone.
        }
        if (!child.killed) {
          try {
            child.kill();
          } catch {
            // The process is already gone.
          }
        }
      }
    });
    return this.#closePromise;
  }

  #ensureChild(): ChildProcessWithoutNullStreams | null {
    if (this.#closed) return null;
    if (this.#child !== null) return this.#child;
    const epoch = this.#epoch + 1;
    let child: ChildProcessWithoutNullStreams;
    try {
      child = this.#spawnFn(
        this.#python,
        [...BRIDGE_ARGS(this.#module)],
        {
          cwd: this.#root,
          stdio: "pipe",
          windowsHide: true,
          shell: false,
          env: buildChildEnv(process.env, this.#env, this.#root),
        },
      ) as ChildProcessWithoutNullStreams;
    } catch {
      this.#recordGap(epoch, BRIDGE_SPAWN_FAILED, "spawn threw");
      return null;
    }
    if (child === null || child === undefined) {
      this.#recordGap(epoch, BRIDGE_SPAWN_FAILED, "spawn returned no child");
      return null;
    }
    this.#epoch = epoch;
    this.#child = child;
    try {
      child.stdout.setEncoding("utf8");
    } catch {
      // A non-text stream is still framed by readline below.
    }
    const reader = createInterface({ input: child.stdout, crlfDelay: Infinity });
    this.#reader = reader;
    reader.on("line", (line) => this.#onLine(child, epoch, line));
    reader.on("error", () =>
      this.#generationEvent(child, epoch, "stream_error"),
    );
    try {
      child.stderr.setEncoding("utf8");
    } catch {
      // Stderr is only drained, never parsed.
    }
    child.stderr.on("data", () => undefined);
    child.stderr.on("error", () => undefined);
    child.stdin.on("error", () =>
      this.#generationEvent(child, epoch, "write_failed"),
    );
    child.stdout.on("error", () =>
      this.#generationEvent(child, epoch, "stream_error"),
    );
    child.on("error", () =>
      this.#generationEvent(child, epoch, "spawn_failed"),
    );
    child.on("exit", () => this.#generationEvent(child, epoch, "exit"));
    this.#syncRef();
    return child;
  }

  #syncRef(): void {
    const child = this.#child;
    if (child === null) return;
    const method = this.pending.size > 0 && !this.#closed ? "ref" : "unref";
    for (const target of [
      child as unknown as { ref?: () => void; unref?: () => void },
      child.stdin as unknown as { ref?: () => void; unref?: () => void } | null,
      child.stdout as unknown as { ref?: () => void; unref?: () => void } | null,
      child.stderr as unknown as { ref?: () => void; unref?: () => void } | null,
    ]) {
      if (target && typeof target[method] === "function") {
        target[method]!();
      }
    }
  }

  #generationEvent(
    child: ChildProcessWithoutNullStreams,
    epoch: number,
    reason: string,
  ): void {
    if (this.#closed) return;
    if (this.#child !== child || this.#epoch !== epoch) return;
    this.reset(child, epoch, reason);
  }

  #onLine(
    child: ChildProcessWithoutNullStreams,
    epoch: number,
    line: string,
  ): void {
    if (this.#closed || this.#child !== child || this.#epoch !== epoch) {
      return;
    }
    const trimmed = line.trim();
    if (trimmed.length === 0) return;
    let payload: unknown;
    try {
      payload = JSON.parse(trimmed);
    } catch {
      this.#recordGap(epoch, BRIDGE_BAD_FRAME, "line is not JSON");
      return;
    }
    if (!isRecord(payload)) {
      this.#recordGap(epoch, BRIDGE_BAD_FRAME, "line is not a JSON object");
      return;
    }
    if (payload.v !== PROTOCOL_VERSION) {
      this.#recordGap(epoch, BRIDGE_BAD_FRAME, "unknown protocol version");
      return;
    }
    const rawEpoch = payload.epoch;
    if (
      !Number.isSafeInteger(rawEpoch) ||
      (rawEpoch as number) <= 0 ||
      rawEpoch !== epoch
    ) {
      this.#recordGap(epoch, BRIDGE_BAD_FRAME, "reply epoch does not match");
      return;
    }
    const requestId = payload.request_id;
    if (typeof requestId !== "string" || requestId.length === 0) {
      this.#recordGap(epoch, BRIDGE_BAD_FRAME, "reply has no request id");
      return;
    }
    const key = `${epoch}:${requestId}`;
    const waiter = this.pending.get(key);
    if (waiter === undefined) {
      this.#recordGap(
        epoch,
        BRIDGE_UNKNOWN_ID,
        "reply does not match an in-flight request",
        requestId,
      );
      return;
    }
    if (payload.ok === true) {
      const result = payload.result;
      const delivery = payload.delivery_ids;
      if (
        !isRecord(result) ||
        !Array.isArray(delivery) ||
        !delivery.every((item) => typeof item === "string")
      ) {
        this.#settle(
          waiter,
          localFailure(
            epoch,
            requestId,
            BRIDGE_BAD_FRAME,
            "malformed success reply",
          ),
        );
        this.#recordGap(
          epoch,
          BRIDGE_BAD_FRAME,
          "malformed success reply",
          requestId,
        );
        return;
      }
      this.#settle(waiter, {
        v: PROTOCOL_VERSION,
        epoch,
        request_id: requestId,
        ok: true,
        result,
        delivery_ids: [...delivery],
      });
      return;
    }
    if (payload.ok === false) {
      const code = payload.error_code;
      if (typeof code !== "string" || code.trim().length === 0) {
        this.#settle(
          waiter,
          localFailure(
            epoch,
            requestId,
            BRIDGE_BAD_FRAME,
            "error reply has no stable code",
          ),
        );
        this.#recordGap(
          epoch,
          BRIDGE_BAD_FRAME,
          "error reply has no stable code",
          requestId,
        );
        return;
      }
      this.#settle(waiter, {
        v: PROTOCOL_VERSION,
        epoch,
        request_id: requestId,
        ok: false,
        error_code: code,
        error: typeof payload.error === "string" ? payload.error : "",
      });
      return;
    }
    this.#settle(
      waiter,
      localFailure(epoch, requestId, BRIDGE_BAD_FRAME, "reply has no ok flag"),
    );
    this.#recordGap(epoch, BRIDGE_BAD_FRAME, "reply has no ok flag", requestId);
  }

  #settle(waiter: Waiter, reply: Reply): void {
    if (this.pending.get(waiter.key) !== waiter) return;
    this.pending.delete(waiter.key);
    if (waiter.timer !== null) {
      clearTimeout(waiter.timer);
      waiter.timer = null;
    }
    this.#syncRef();
    waiter.resolve(reply);
  }

  #recordGap(
    epoch: number,
    code: string,
    reason: string,
    requestId?: string,
  ): void {
    const gap: BridgeGap =
      requestId === undefined
        ? { epoch, error_code: code, reason }
        : { epoch, error_code: code, reason, request_id: requestId };
    this.gaps.push(gap);
  }
}
