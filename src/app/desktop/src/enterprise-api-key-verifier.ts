import * as https from "https";

const DEEPSEEK_MODELS_ENDPOINT = "https://api.deepseek.com/v1/models";
const DEFAULT_TIMEOUT_MS = 8_000;

type VerificationResponse = {
  statusCode?: number;
  resume(): void;
};

type VerificationRequestHandle = {
  once(event: "error" | "timeout", listener: () => void): unknown;
  end(): void;
  destroy(): void;
};

export type ApiKeyVerificationRequest = (
  url: string,
  options: {
    method: "GET";
    headers: Record<string, string>;
    timeout: number;
  },
  callback: (response: VerificationResponse) => void,
) => VerificationRequestHandle;

export type ModelApiKeyVerification = {
  verified: boolean;
};

export type ApiKeyVerificationOptions = {
  request?: ApiKeyVerificationRequest;
  timeoutMs?: number;
};

/**
 * Verifies a DeepSeek-compatible key without returning its value, response
 * body, endpoint details, or transport error to a renderer process.
 */
export async function verifyDeepSeekCompatibleApiKey(
  apiKey: string,
  options: ApiKeyVerificationOptions = {},
): Promise<ModelApiKeyVerification> {
  const secret = typeof apiKey === "string" ? apiKey.trim() : "";
  if (!secret) return { verified: false };

  return await new Promise<ModelApiKeyVerification>((resolve) => {
    let settled = false;
    const settle = (result: ModelApiKeyVerification) => {
      if (settled) return;
      settled = true;
      resolve(result);
    };
    const request = options.request ?? httpsRequest;
    let handle: VerificationRequestHandle;
    try {
      handle = request(
        DEEPSEEK_MODELS_ENDPOINT,
        {
          method: "GET",
          headers: {
            Accept: "application/json",
            Authorization: `Bearer ${secret}`,
            "User-Agent": "TokenReduce Enterprise/1",
          },
          timeout: options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
        },
        (response) => {
          response.resume();
          settle({ verified: (response.statusCode ?? 0) >= 200 && (response.statusCode ?? 0) < 300 });
        },
      );
    } catch {
      settle({ verified: false });
      return;
    }

    handle.once("error", () => settle({ verified: false }));
    handle.once("timeout", () => {
      handle.destroy();
      settle({ verified: false });
    });
    handle.end();
  });
}

const httpsRequest: ApiKeyVerificationRequest = (url, options, callback) =>
  https.request(url, options, callback);
