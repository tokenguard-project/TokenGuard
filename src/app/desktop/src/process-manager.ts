import { spawn, spawnSync, ChildProcess } from "child_process";

const MAX_LOG_LINES = 200;

export interface LogEntry {
  at: string;
  stream: "stdout" | "stderr" | "system";
  line: string;
}

export interface ProcessStatus {
  name: string;
  command: string;
  args: string[];
  cwd: string;
  running: boolean;
  externalHealthy: boolean;
  pid: number | null;
  startedAt: string | null;
  lastExit: { code: number | null; signal: string | null; at: string } | null;
  logs: LogEntry[];
}

export interface ManagedProcessOptions {
  name: string;
  cwd: string;
  command: string;
  args: string[];
  env?: Record<string, string>;
}

export class ManagedProcess {
  name: string;
  private cwd: string;
  private command: string;
  private args: string[];
  private env: Record<string, string>;
  private child: ChildProcess | null = null;
  private logs: LogEntry[] = [];
  lastExit: { code: number | null; signal: string | null; at: string } | null = null;
  startedAt: string | null = null;
  externalHealthy = false;

  constructor(opts: ManagedProcessOptions) {
    this.name = opts.name;
    this.cwd = opts.cwd;
    this.command = opts.command;
    this.args = opts.args;
    this.env = opts.env || {};
  }

  markExternalHealthy(healthy: boolean): void {
    this.externalHealthy = healthy;
  }

  /**
   * Replaces the environment reserved for the next managed child start.
   * Existing children retain their process environment so credential saves
   * cannot interrupt an in-flight LongWork task.
   */
  replaceEnvironment(env: Record<string, string>): void {
    this.env = { ...env };
  }

  start(): { ok: boolean; pid?: number; alreadyRunning?: boolean; alreadyRunningExternally?: boolean; error?: string } {
    if (this.child) {
      return { ok: true, alreadyRunning: true, pid: this.child.pid ?? undefined };
    }

    if (this.externalHealthy) {
      this.appendLog("system", "端口上已有兼容服务运行，跳过启动");
      return { ok: true, alreadyRunningExternally: true };
    }

    this.lastExit = null;
    this.startedAt = new Date().toISOString();
    this.appendLog("system", `启动: ${this.command} ${this.args.join(" ")}`);

    try {
      const spawnOpts: any = {
        cwd: this.cwd,
        env: { ...process.env, ...this.env },
      };
      if (process.platform === "win32") {
        spawnOpts.windowsHide = true;
      }
      this.child = spawn(this.command, this.args, spawnOpts);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      this.child = null;
      this.lastExit = { code: null, signal: null, at: new Date().toISOString() };
      this.appendLog("system", `启动失败: ${message}`);
      return { ok: false, error: message };
    }

    this.appendLog("system", `PID ${this.child.pid}`);

    this.child.stdout?.on("data", (data: Buffer) => {
      this.appendLog("stdout", data.toString());
    });

    this.child.stderr?.on("data", (data: Buffer) => {
      this.appendLog("stderr", data.toString());
    });

    this.child.on("error", (err) => {
      this.appendLog("system", `进程错误: ${err.message}`);
    });

    this.child.on("exit", (code, signal) => {
      this.lastExit = { code: code ?? null, signal: signal ?? null, at: new Date().toISOString() };
      this.appendLog("system", `进程退出 code=${code ?? "null"} signal=${signal ?? "null"}`);
      this.child = null;
    });

    return { ok: true, pid: this.child.pid ?? undefined };
  }

  stop(): { ok: boolean; pid?: number; alreadyStopped?: boolean } {
    if (!this.child) {
      return { ok: true, alreadyStopped: true };
    }

    const pid = this.child.pid;
    this.appendLog("system", `停止 PID ${pid}`);

    if (process.platform === "win32" && pid) {
      const result = spawnSync("taskkill", ["/pid", String(pid), "/t", "/f"], {
        windowsHide: true,
        encoding: "utf8",
      });
      if (result.error) {
        this.appendLog("system", `taskkill 失败: ${result.error.message}`);
      } else if (result.status !== 0) {
        const output = [result.stdout, result.stderr].filter(Boolean).join(" ").trim();
        this.appendLog("system", `taskkill 退出码 ${result.status}${output ? `: ${output}` : ""}`);
      }
      this.child = null;
    } else {
      this.child.kill("SIGTERM");
      setTimeout(() => {
        if (this.child && this.child.exitCode === null) {
          this.child.kill("SIGKILL");
        }
      }, 3000);
    }

    return { ok: true, pid: pid ?? undefined };
  }

  status(): ProcessStatus {
    return {
      name: this.name,
      command: this.command,
      args: this.args,
      cwd: this.cwd,
      running: this.child !== null,
      externalHealthy: this.externalHealthy,
      pid: this.child?.pid ?? null,
      startedAt: this.startedAt,
      lastExit: this.lastExit,
      logs: this.logs.slice(-80),
    };
  }

  private appendLog(stream: "stdout" | "stderr" | "system", text: string): void {
    const lines = text
      .replace(/\r\n/g, "\n")
      .split("\n")
      .filter((line) => line.trim().length > 0);

    for (const line of lines) {
      this.logs.push({ at: new Date().toISOString(), stream, line });
    }

    if (this.logs.length > MAX_LOG_LINES) {
      this.logs.splice(0, this.logs.length - MAX_LOG_LINES);
    }

    // Echo every captured line. Printing only the last few lines of each
    // arbitrary stream chunk hid the actual OperationalError/traceback header.
    const prefix = stream === "stderr" ? "err" : stream === "stdout" ? "out" : "sys";
    if (lines.length > 0) {
      process.stdout.write(`[${this.name}:${prefix}] ${lines.join("\n")}\n`);
    }
  }
}
