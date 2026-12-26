import * as https from "https";
import * as http from "http";
import * as fs from "fs";
import * as path from "path";
import * as zlib from "zlib";

const OTELCOL_VERSION = "0.121.0";

function platformSuffix(): string {
  const plat = process.platform;
  const arch = process.arch === "arm64" ? "arm64" : "amd64";
  if (plat === "win32") return `windows_${arch}`;
  if (plat === "darwin") return `darwin_${arch}`;
  return `linux_${arch}`;
}

function binaryName(): string {
  return process.platform === "win32" ? "otelcol-contrib.exe" : "otelcol-contrib";
}

function archiveName(): string {
  const suffix = platformSuffix();
  return `otelcol-contrib_${OTELCOL_VERSION}_${suffix}.tar.gz`;
}

function downloadUrl(): string {
  return `https://github.com/open-telemetry/opentelemetry-collector-releases/releases/download/v${OTELCOL_VERSION}/${archiveName()}`;
}

export interface DownloadProgress {
  phase: "idle" | "downloading" | "extracting" | "done" | "error";
  bytesDownloaded: number;
  totalBytes: number;
  error?: string;
}

// Minimal tar parser: extract the first regular file from a gzipped tar stream.
// The OTel release tarball contains exactly one file — the binary.
function extractTarGz(
  source: Buffer,
  destPath: string,
): void {
  const BLOCK = 512;
  let offset = 0;

  while (offset + BLOCK * 2 <= source.length) {
    const header = source.subarray(offset, offset + BLOCK);
    offset += BLOCK;

    // Two zero blocks mark end of archive
    if (header.every((b) => b === 0)) {
      // Check the next block is also zero
      const next = source.subarray(offset, offset + BLOCK);
      if (next.every((b) => b === 0)) break;
    }

    // UStar or old-style header: name at 0, size at 124
    const name = header.subarray(0, 100).toString("utf8").replace(/\0/g, "");
    const sizeStr = header.subarray(124, 124 + 12).toString("utf8").replace(/\0/g, "").trim();
    const fileSize = parseInt(sizeStr, 8);
    const typeFlag = String.fromCharCode(header[156]);

    // Round up to 512-byte boundary
    const paddedSize = Math.ceil(fileSize / BLOCK) * BLOCK;

    if (typeFlag === "0" || typeFlag === "\0") {
      // Regular file — write it
      const fileData = source.subarray(offset, offset + fileSize);
      fs.writeFileSync(destPath, fileData, { mode: 0o755 });
      return;
    }

    offset += paddedSize;
  }

  throw new Error("No regular file found in tar archive");
}

export async function downloadOtelCollector(
  destDir: string,
  onProgress?: (prog: DownloadProgress) => void,
): Promise<string> {
  const destPath = path.join(destDir, binaryName());

  // Check if already exists (version check is best-effort via file size > 0)
  if (fs.existsSync(destPath) && fs.statSync(destPath).size > 0) {
    onProgress?.({ phase: "done", bytesDownloaded: 1, totalBytes: 1 });
    return destPath;
  }

  // Ensure dest directory
  if (!fs.existsSync(destDir)) {
    fs.mkdirSync(destDir, { recursive: true });
  }

  const url = downloadUrl();
  onProgress?.({ phase: "downloading", bytesDownloaded: 0, totalBytes: 0 });

  const buffer = await new Promise<Buffer>((resolve, reject) => {
    https.get(url, { timeout: 300_000 }, (res) => {
      if (res.statusCode === 302 || res.statusCode === 301) {
        const redirectUrl = res.headers.location;
        if (!redirectUrl) {
          reject(new Error(`Redirect without location`));
          return;
        }
        https.get(redirectUrl, { timeout: 300_000 }, (redirectRes) => {
          if (redirectRes.statusCode !== 200) {
            reject(new Error(`HTTP ${redirectRes.statusCode} from redirect`));
            return;
          }
          collectResponse(redirectRes, resolve, reject, onProgress);
        }).on("error", reject);
        return;
      }
      if (res.statusCode !== 200) {
        reject(new Error(`HTTP ${res.statusCode} fetching ${url}`));
        return;
      }
      collectResponse(res, resolve, reject, onProgress);
    }).on("error", reject);
  });

  onProgress?.({ phase: "extracting", bytesDownloaded: buffer.length, totalBytes: buffer.length });

  try {
    // Decompress gzip
    const decompressed = zlib.gunzipSync(buffer);
    // Extract binary from tar
    extractTarGz(decompressed, destPath);

    onProgress?.({ phase: "done", bytesDownloaded: buffer.length, totalBytes: buffer.length });
    return destPath;
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    onProgress?.({ phase: "error", bytesDownloaded: 0, totalBytes: 0, error: message });
    throw err;
  }
}

function collectResponse(
  res: http.IncomingMessage,
  resolve: (buf: Buffer) => void,
  reject: (err: Error) => void,
  onProgress?: (prog: DownloadProgress) => void,
): void {
  const totalBytes = parseInt(res.headers["content-length"] || "0", 10);
  const chunks: Buffer[] = [];
  let downloaded = 0;

  res.on("data", (chunk: Buffer) => {
    chunks.push(chunk);
    downloaded += chunk.length;
    onProgress?.({ phase: "downloading", bytesDownloaded: downloaded, totalBytes });
  });

  res.on("end", () => {
    resolve(Buffer.concat(chunks));
  });

  res.on("error", reject);
}
