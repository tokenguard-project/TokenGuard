import * as childProcess from "child_process";
import { createHash } from "crypto";
import * as fs from "fs/promises";
import * as net from "net";
import * as os from "os";
import * as path from "path";
import { promisify } from "util";

const execFile = promisify(childProcess.execFile);

const DEFAULT_DEVICE_USER = "bianbu";
const DEFAULT_REMOTE_RUNTIME_DIR = "/run/user/1000";
const DEFAULT_REMOTE_REPO_ROOT = "/home/bianbu/apps/riscv_claw";
const DEFAULT_HERMES_EXECUTABLE = "/home/bianbu/.venv-hermes-riscv/bin/hermes";

export type MarklongPluginDeploymentErrorCode =
  | "LONGWORK_IDLE_CONFIRMATION_REQUIRED"
  | "INVALID_PLUGIN_BUNDLE"
  | "INVALID_BRIDGE_URL"
  | "INVALID_BRIDGE_TOKEN"
  | "INVALID_DEVICE_USER"
  | "DEVICE_NOT_FOUND"
  | "ADB_COMMAND_FAILED"
  | "PLUGIN_HASH_MISMATCH"
  | "SERVICE_RESTART_FAILED";

export class MarklongPluginDeploymentError extends Error {
  constructor(readonly code: MarklongPluginDeploymentErrorCode) {
    super(code);
    this.name = "MarklongPluginDeploymentError";
  }
}

export type AdbRunner = (file: string, args: string[]) => Promise<string>;

export interface MarklongPluginDeploymentOptions {
  bundleDirectory: string;
  bridgeUrl: string;
  bridgeToken: string;
  idleConfirmed: boolean;
  adbPath?: string;
  adbSerial?: string;
  deviceUser?: string;
  remoteRuntimeDir?: string;
  remoteRepoRoot?: string;
  hermesExecutable?: string;
  tempDirectory?: string;
  runAdb?: AdbRunner;
}

export interface MarklongPluginDeploymentResult {
  serial: string;
  bridgeUrl: string;
  targets: readonly [string, string];
}

interface DeploymentFile {
  name: string;
  path: string;
  sha256: string;
}

/**
 * Installs the compiled bridge plugin into LongWork's two observed plugin
 * load paths. This is deliberately an explicit maintenance action: a caller
 * must attest that LongWork has no active task before we write or restart it.
 */
export async function deployMarklongPlugin(
  options: MarklongPluginDeploymentOptions,
): Promise<MarklongPluginDeploymentResult> {
  if (!options.idleConfirmed) {
    throw new MarklongPluginDeploymentError("LONGWORK_IDLE_CONFIRMATION_REQUIRED");
  }
  const bridgeUrl = validateBridgeUrl(options.bridgeUrl);
  validateBridgeToken(options.bridgeToken);
  const deviceUser = options.deviceUser ?? DEFAULT_DEVICE_USER;
  if (!/^[a-z_][a-z0-9_-]*$/i.test(deviceUser)) {
    throw new MarklongPluginDeploymentError("INVALID_DEVICE_USER");
  }
  const remoteHome = `/home/${deviceUser}/.marklong`;
  const remoteEnv = `${remoteHome}/.marklong-bridge.env`;
  const remoteDotEnv = `${remoteHome}/.env`;
  const remoteRepoRoot = options.remoteRepoRoot ?? DEFAULT_REMOTE_REPO_ROOT;
  const remoteRuntimeDir = options.remoteRuntimeDir ?? DEFAULT_REMOTE_RUNTIME_DIR;
  const hermesExecutable = options.hermesExecutable ?? DEFAULT_HERMES_EXECUTABLE;
  const targets: [string, string] = [
    `${remoteHome}/plugins/marklong-bridge`,
    `${remoteRepoRoot}/resources/gateway/plugins/marklong-bridge`,
  ];
  const files = await readCompiledPluginBundle(options.bundleDirectory);
  const runner = options.runAdb ?? createAdbRunner();
  const adbPath = options.adbPath ?? "adb";
  const serial = options.adbSerial?.trim() || await selectAuthorizedDevice(runner, adbPath);
  const adb = (args: string[]) => runAdb(runner, adbPath, serial, args);

  for (const target of targets) {
    await adb(["shell", "mkdir", "-p", target]);
    for (const file of files) {
      await adb(["push", file.path, `${target}/${file.name}`]);
    }
    await adb(["shell", "rm", "-f", `${target}/__init__.py`]);
  }
  const owner = `${deviceUser}:${deviceUser}`;
  await adb(["exec-out", "chown", "-R", owner, ...targets]);
  await assertRemoteParity(adb, targets, files);

  await writeBridgeEnvironment({
    adb,
    bridgeUrl,
    bridgeToken: options.bridgeToken,
    remoteHome,
    remoteEnv,
    tempDirectory: options.tempDirectory,
  });
  await adb(["exec-out", "chown", owner, remoteEnv]);
  await adb(["shell", "chmod", "600", remoteEnv]);

  const asDeviceUser = (command: string) =>
    adb(["exec-out", `su - ${deviceUser} -c ${shellQuote(command)}`]);
  const environmentPrefix = [
    `export XDG_RUNTIME_DIR=${shellQuote(remoteRuntimeDir)}`,
    `export PATH=${shellQuote(`/home/${deviceUser}/.venv-hermes-riscv/bin`)}:$PATH`,
  ].join("; ") + "; ";
  await syncApplicationEnvironment(asDeviceUser, remoteEnv, remoteDotEnv);
  await adb(["exec-out", "chown", owner, remoteDotEnv]);
  await adb(["shell", "chmod", "600", remoteDotEnv]);
  await asDeviceUser(
    `${environmentPrefix}set -a; . ${shellQuote(remoteEnv)}; ` +
    "systemctl --user import-environment TOKEN_TOOL_HERMES_BRIDGE_URL TOKEN_TOOL_HERMES_BRIDGE_TOKEN",
  );
  await asDeviceUser(
    `${environmentPrefix}HERMES_HOME=${shellQuote(remoteHome)} ${shellQuote(hermesExecutable)} plugins enable marklong-bridge`,
  );
  await asDeviceUser(`${environmentPrefix}systemctl --user restart riscv-claw.service </dev/null`);
  const status = (await asDeviceUser(`${environmentPrefix}systemctl --user is-active riscv-claw.service </dev/null`)).trim();
  if (status !== "active") {
    throw new MarklongPluginDeploymentError("SERVICE_RESTART_FAILED");
  }

  return { serial, bridgeUrl, targets };
}

async function readCompiledPluginBundle(bundleDirectory: string): Promise<DeploymentFile[]> {
  let entries: string[];
  try {
    entries = await fs.readdir(bundleDirectory);
  } catch {
    throw new MarklongPluginDeploymentError("INVALID_PLUGIN_BUNDLE");
  }
  const sourceFiles = entries.filter((name) => name.endsWith(".py"));
  const moduleFiles = entries.filter((name) => /^__init__[^/\\]*\.so$/i.test(name));
  const allowed = new Set(["plugin.yaml", ...moduleFiles]);
  if (
    !entries.includes("plugin.yaml") ||
    sourceFiles.length !== 0 ||
    moduleFiles.length !== 1 ||
    entries.some((name) => !allowed.has(name))
  ) {
    throw new MarklongPluginDeploymentError("INVALID_PLUGIN_BUNDLE");
  }
  const files = ["plugin.yaml", moduleFiles[0]];
  try {
    return await Promise.all(files.map(async (name) => {
      const filePath = path.join(bundleDirectory, name);
      const data = await fs.readFile(filePath);
      return {
        name,
        path: filePath,
        sha256: createHash("sha256").update(data).digest("hex"),
      };
    }));
  } catch {
    throw new MarklongPluginDeploymentError("INVALID_PLUGIN_BUNDLE");
  }
}

function validateBridgeUrl(value: string): string {
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new MarklongPluginDeploymentError("INVALID_BRIDGE_URL");
  }
  if (
    parsed.protocol !== "http:" ||
    net.isIP(parsed.hostname) !== 4 ||
    !isLanIpv4(parsed.hostname) ||
    !parsed.port ||
    parsed.username ||
    parsed.password ||
    (parsed.pathname !== "/" && parsed.pathname !== "") ||
    parsed.search ||
    parsed.hash
  ) {
    throw new MarklongPluginDeploymentError("INVALID_BRIDGE_URL");
  }
  return parsed.origin;
}

function validateBridgeToken(value: string): void {
  if (!value || /[\r\n]/.test(value)) {
    throw new MarklongPluginDeploymentError("INVALID_BRIDGE_TOKEN");
  }
}

async function selectAuthorizedDevice(runner: AdbRunner, adbPath: string): Promise<string> {
  const output = await runAdb(runner, adbPath, "", ["devices"]);
  const devices = output
    .split(/\r?\n/)
    .map((line) => /^([^\s]+)\s+device\s*$/.exec(line)?.[1])
    .filter((serial): serial is string => Boolean(serial));
  if (devices.length !== 1) throw new MarklongPluginDeploymentError("DEVICE_NOT_FOUND");
  return devices[0];
}

async function assertRemoteParity(
  adb: (args: string[]) => Promise<string>,
  targets: readonly string[],
  files: readonly DeploymentFile[],
): Promise<void> {
  for (const file of files) {
    for (const target of targets) {
      const output = await adb(["exec-out", "sha256sum", `${target}/${file.name}`]);
      const remoteHash = /^([a-fA-F0-9]{64})\s+/.exec(output.trim())?.[1]?.toLowerCase();
      if (remoteHash !== file.sha256) {
        throw new MarklongPluginDeploymentError("PLUGIN_HASH_MISMATCH");
      }
    }
  }
}

async function writeBridgeEnvironment(options: {
  adb: (args: string[]) => Promise<string>;
  bridgeUrl: string;
  bridgeToken: string;
  remoteHome: string;
  remoteEnv: string;
  tempDirectory?: string;
}): Promise<void> {
  const createdDirectory = options.tempDirectory === undefined;
  const directory = options.tempDirectory ?? await fs.mkdtemp(path.join(os.tmpdir(), "tokreduce-marklong-"));
  const localPath = path.join(directory, "marklong-bridge.env");
  try {
    await fs.mkdir(directory, { recursive: true });
    await fs.writeFile(
      localPath,
      `TOKEN_TOOL_HERMES_BRIDGE_URL=${options.bridgeUrl}\nTOKEN_TOOL_HERMES_BRIDGE_TOKEN=${options.bridgeToken}\n`,
      { encoding: "utf8", mode: 0o600 },
    );
    await options.adb(["shell", "mkdir", "-p", options.remoteHome]);
    await options.adb(["push", localPath, options.remoteEnv]);
  } finally {
    await fs.rm(localPath, { force: true });
    if (createdDirectory) await fs.rm(directory, { recursive: true, force: true });
  }
}

async function syncApplicationEnvironment(
  asDeviceUser: (command: string) => Promise<string>,
  remoteEnv: string,
  remoteDotEnv: string,
): Promise<void> {
  const temporaryPath = `${remoteDotEnv}.tmp`;
  await asDeviceUser(
    "set -eu; umask 077; " +
    `tmp=${shellQuote(temporaryPath)}; ` +
    "trap 'rm -f \"$tmp\"' EXIT; " +
    `if [ -f ${shellQuote(remoteDotEnv)} ]; then ` +
    `grep -v -E '^(TOKEN_TOOL_HERMES_BRIDGE_URL|TOKEN_TOOL_HERMES_BRIDGE_TOKEN)=' ${shellQuote(remoteDotEnv)} > \"$tmp\" || true; ` +
    "else : > \"$tmp\"; fi; " +
    `cat ${shellQuote(remoteEnv)} >> \"$tmp\"; mv \"$tmp\" ${shellQuote(remoteDotEnv)}`,
  );
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

function isLanIpv4(address: string): boolean {
  if (net.isIP(address) !== 4) return false;
  const [first, second] = address.split(".").map(Number);
  return first !== 0 && first !== 127 && !(first === 169 && second === 254);
}

function createAdbRunner(): AdbRunner {
  return async (file, args) => {
    try {
      const { stdout } = await execFile(file, args, { windowsHide: true, maxBuffer: 1024 * 1024 });
      return stdout;
    } catch {
      throw new MarklongPluginDeploymentError("ADB_COMMAND_FAILED");
    }
  };
}

async function runAdb(
  runner: AdbRunner,
  adbPath: string,
  serial: string,
  args: string[],
): Promise<string> {
  const prefix = serial ? ["-s", serial] : [];
  try {
    return await runner(adbPath, [...prefix, ...args]);
  } catch (error) {
    if (error instanceof MarklongPluginDeploymentError) throw error;
    throw new MarklongPluginDeploymentError("ADB_COMMAND_FAILED");
  }
}
