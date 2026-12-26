export type WatchdogCheckResult =
  | { kind: "healthy" }
  | { kind: "degraded"; consecutiveFailures: number }
  | { kind: "restarted" }
  | { kind: "restart_failed"; error: string }
  | { kind: "check_in_progress" };

export interface ManagedServiceWatchdogOptions {
  failureThreshold: number;
  checkHealth: () => Promise<boolean>;
  restart: () => Promise<void>;
}

/**
 * Health-based supervision for a managed service.
 *
 * A child process can remain alive after its HTTP listener has disappeared,
 * especially when Python background threads survive the server loop. Process
 * existence is therefore not a sufficient liveness check.
 */
export class ManagedServiceWatchdog {
  private readonly failureThreshold: number;
  private readonly checkHealth: () => Promise<boolean>;
  private readonly restart: () => Promise<void>;
  private checking = false;
  private failures = 0;

  constructor(options: ManagedServiceWatchdogOptions) {
    if (!Number.isInteger(options.failureThreshold) || options.failureThreshold < 1) {
      throw new Error("failureThreshold must be a positive integer");
    }
    this.failureThreshold = options.failureThreshold;
    this.checkHealth = options.checkHealth;
    this.restart = options.restart;
  }

  get consecutiveFailures(): number {
    return this.failures;
  }

  async checkOnce(): Promise<WatchdogCheckResult> {
    if (this.checking) return { kind: "check_in_progress" };
    this.checking = true;
    try {
      let healthy = false;
      try {
        healthy = await this.checkHealth();
      } catch {
        healthy = false;
      }
      if (healthy) {
        this.failures = 0;
        return { kind: "healthy" };
      }

      this.failures += 1;
      if (this.failures < this.failureThreshold) {
        return { kind: "degraded", consecutiveFailures: this.failures };
      }

      try {
        await this.restart();
        this.failures = 0;
        return { kind: "restarted" };
      } catch (error) {
        return {
          kind: "restart_failed",
          error: error instanceof Error ? error.message : String(error),
        };
      }
    } finally {
      this.checking = false;
    }
  }
}
