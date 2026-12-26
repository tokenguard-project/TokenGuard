"use client";

import { useCallback, useEffect, useRef } from "react";

interface UseVisibilityPollingOptions {
  enabled: boolean;
  intervalMs: number;
  onPoll: () => void | Promise<void>;
}

export function useVisibilityPolling({
  enabled,
  intervalMs,
  onPoll,
}: UseVisibilityPollingOptions) {
  const onPollRef = useRef(onPoll);
  useEffect(() => {
    onPollRef.current = onPoll;
  }, [onPoll]);

  const runPoll = useCallback(() => {
    if (document.hidden) {
      return;
    }
    void onPollRef.current();
  }, []);

  useEffect(() => {
    if (!enabled || intervalMs <= 0) {
      return;
    }

    const intervalId = window.setInterval(() => {
      runPoll();
    }, intervalMs);

    const handleVisibilityChange = () => {
      if (!document.hidden) {
        runPoll();
      }
    };

    document.addEventListener("visibilitychange", handleVisibilityChange);

    return () => {
      window.clearInterval(intervalId);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [enabled, intervalMs, runPoll]);
}