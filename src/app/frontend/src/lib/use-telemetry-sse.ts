"use client";

import { useEffect, useRef, useState } from "react";

interface SSECallbacks {
  onSessionUpdated?: (sessionId: string) => void;
  onSessionCreated?: (sessionId: string) => void;
  onReceiverStatus?: (data: {
    connected: boolean;
    ingested_span_count: number;
    ingested_log_count: number;
    ingested_metric_count: number;
    decode_error_count: number;
  }) => void;
  onError?: (signal: string, message: string) => void;
}

interface UseTelemetrySSEOptions {
  enabled: boolean;
  callbacks: SSECallbacks;
  baseUrl?: string;
}

interface SSERef {
  abortController: AbortController | null;
  reconnectTimeout: ReturnType<typeof setTimeout> | null;
}

export function useTelemetrySSE({ enabled, callbacks, baseUrl }: UseTelemetrySSEOptions) {
  const [connected, setConnected] = useState(false);
  const callbacksRef = useRef(callbacks);
  useEffect(() => {
    callbacksRef.current = callbacks;
  }, [callbacks]);
  const sseRef = useRef<SSERef>({ abortController: null, reconnectTimeout: null });

  useEffect(() => {
    if (!enabled) {
      return;
    }

    const origin = baseUrl ?? "";
    let stopped = false;

    function connect() {
      if (stopped) return;

      const controller = new AbortController();
      sseRef.current.abortController = controller;

      fetch(`${origin}/api/telemetry/stream`, {
        signal: controller.signal,
        headers: { Accept: "text/event-stream" },
      })
        .then(async (response) => {
          if (!response.ok || !response.body) {
            throw new Error(`SSE connection failed: ${response.status}`);
          }

          setConnected(true);
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() ?? "";

            let eventType = "";
            let data = "";

            for (const line of lines) {
              if (line.startsWith("event: ")) {
                eventType = line.slice(7).trim();
              } else if (line.startsWith("data: ")) {
                data = line.slice(6);
              } else if (line === "" && eventType) {
                // End of event — dispatch
                try {
                  const parsed = JSON.parse(data);
                  dispatchEvent(eventType, parsed);
                } catch {
                  // ignore parse errors for keepalive comments
                }
                eventType = "";
                data = "";
              }
            }
          }
        })
        .catch((err) => {
          if ((err as Error).name !== "AbortError") {
            console.warn("SSE disconnected:", (err as Error).message);
          }
          setConnected(false);
        })
        .finally(() => {
          if (!stopped) {
            // Reconnect after 5 seconds
            sseRef.current.reconnectTimeout = setTimeout(connect, 5000);
          }
        });
    }

    function dispatchEvent(type: string, data: Record<string, unknown>) {
      const cb = callbacksRef.current;
      switch (type) {
        case "session_updated":
        case "session_created":
          cb.onSessionUpdated?.(data.session_id as string);
          break;
        case "receiver_status":
          cb.onReceiverStatus?.({
            connected: data.connected as boolean,
            ingested_span_count: data.ingested_span_count as number,
            ingested_log_count: data.ingested_log_count as number,
            ingested_metric_count: data.ingested_metric_count as number,
            decode_error_count: data.decode_error_count as number,
          });
          break;
        case "ingestion_error":
          cb.onError?.(data.signal as string, data.message as string);
          break;
      }
    }

    connect();

    const sse = sseRef.current;
    return () => {
      stopped = true;
      sse.abortController?.abort();
      if (sse.reconnectTimeout) {
        clearTimeout(sse.reconnectTimeout);
      }
    };
  }, [enabled, baseUrl]);

  return { connected };
}
