"use client";

import { useEffect, useEffectEvent, useRef, useState, useMemo } from "react";
import { api, type SessionSummary } from "@/lib/api";
import { SessionList } from "@/components/sessions/session-list";
import { useVisibilityPolling } from "@/lib/use-visibility-polling";

type LoadState =
  | { tag: "loading" }
  | { tag: "error"; message: string }
  | { tag: "ready"; items: SessionSummary[]; total: number };

const DEFAULT_POLL_INTERVAL_MS = 300_000;

const OUTCOME_OPTIONS = [
  { value: "", label: "全部结果" },
  { value: "done", label: "已完成" },
  { value: "partial", label: "部分完成" },
  { value: "failed", label: "已失败" },
  { value: "blocked", label: "已阻塞" },
  { value: "unclear", label: "无法判定" },
];

const FLAG_FILTER_OPTIONS = [
  { value: "high_token_cost", label: "花费偏高" },
  { value: "repeated_tool_failure", label: "工具反复失败" },
  { value: "no_progress_signal", label: "疑似空转" },
  { value: "high_tool_error_rate", label: "工具错误偏多" },
  { value: "low_cache_hit", label: "缓存复用低" },
  { value: "high_idle_or_blocked_time", label: "等待/阻塞偏久" },
  { value: "subagent_present", label: "使用子任务" },
  { value: "context_waterline_high", label: "上下文过重" },
];

export default function SessionsPage() {
  const [state, setState] = useState<LoadState>({ tag: "loading" });
  const [refreshIntervalMs, setRefreshIntervalMs] = useState(DEFAULT_POLL_INTERVAL_MS);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [outcomeFilter, setOutcomeFilter] = useState("");
  const [flagFilters, setFlagFilters] = useState<string[]>([]);
  const mountedRef = useRef(true);

  const loadSessions = useEffectEvent(async (mode: "initial" | "poll") => {
    try {
      const [monitoring, res] = await Promise.all([
        api.monitoring.status(),
        api.sessions.list(50, 0),
      ]);
      if (!mountedRef.current) {
        return;
      }
      setRefreshIntervalMs(Math.max(monitoring.refresh_interval_seconds, 1) * 1000);
      setRefreshError(null);
      setState({ tag: "ready", items: res.items, total: res.total });
    } catch (err) {
      if (!mountedRef.current) {
        return;
      }
      const message = err instanceof Error ? err.message : "Failed to load sessions";
      if (mode === "poll" && state.tag === "ready") {
        setRefreshError(message);
        return;
      }
      setState({ tag: "error", message });
    }
  });

  useEffect(() => {
    mountedRef.current = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loadSessions is async; setState calls fire after the first await
    void loadSessions("initial");
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useVisibilityPolling({
    enabled: state.tag === "ready",
    intervalMs: refreshIntervalMs,
    // eslint-disable-next-line react-hooks/rules-of-hooks -- loadSessions is called from useVisibilityPolling's internal useEffect
    onPoll: () => loadSessions("poll"),
  });

  const filteredItems = useMemo(() => {
    if (state.tag !== "ready") return [];
    return state.items.filter((s) => {
      if (outcomeFilter && s.outcome !== outcomeFilter) {
        return false;
      }
      if (flagFilters.length === 0) {
        return true;
      }
      const codes = new Set((s.flags ?? []).map((flag) => flag.code));
      return flagFilters.every((code) => codes.has(code));
    });
  }, [state, outcomeFilter, flagFilters]);

  const toggleFlagFilter = (code: string) => {
    setFlagFilters((current) =>
      current.includes(code)
        ? current.filter((item) => item !== code)
        : [...current, code],
    );
  };

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
          会话浏览器
        </h2>
        <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
          查看、筛选和比较所有已导入的历史会话日志
        </p>
      </div>

      {refreshError ? (
        <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300">
          会话自动更新失败: {refreshError}
        </div>
      ) : null}

      {state.tag === "loading" && (
        <div className="mt-6 rounded-lg border border-zinc-200 dark:border-zinc-800">
          <div className="animate-pulse p-6">
            {[...Array(5)].map((_, i) => (
              <div
                key={i}
                className="mb-4 flex gap-4 border-b border-zinc-100 pb-4 last:mb-0 last:border-0 dark:border-zinc-900"
              >
                <div className="h-4 w-32 rounded bg-zinc-200 dark:bg-zinc-800" />
                <div className="h-4 w-16 rounded bg-zinc-200 dark:bg-zinc-800" />
                <div className="h-4 w-20 rounded bg-zinc-200 dark:bg-zinc-800" />
              </div>
            ))}
          </div>
        </div>
      )}

      {state.tag === "error" && (
        <div className="mt-6 rounded-lg border border-red-200 bg-red-50 p-6 dark:border-red-900 dark:bg-red-950">
          <p className="text-sm font-medium text-red-600 dark:text-red-400">
            加载会话列表失败
          </p>
          <p className="mt-1 text-xs text-red-500 dark:text-red-300">{state.message}</p>
        </div>
      )}

      {state.tag === "ready" && (
        <div className="mt-6 rounded-lg border border-zinc-200 dark:border-zinc-800">
          <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-2 bg-zinc-50 dark:bg-zinc-900/40 dark:border-zinc-800">
            <span className="text-xs font-semibold text-zinc-500 dark:text-zinc-400">
              共导入 <span className="text-blue-600 dark:text-blue-400 font-mono font-bold">{filteredItems.length}</span> 个会话
              {(outcomeFilter || flagFilters.length > 0) && state.items.length !== filteredItems.length ? (
                <span className="text-zinc-400">（筛选自 {state.items.length}）</span>
              ) : null}
            </span>
            <div className="flex flex-wrap items-center justify-end gap-2">
              <select
                value={outcomeFilter}
                onChange={(e) => setOutcomeFilter(e.target.value)}
                className="rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-600 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
                aria-label="按结果筛选"
              >
                {OUTCOME_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
              {flagFilters.length > 0 ? (
                <button
                  type="button"
                  onClick={() => setFlagFilters([])}
                  className="rounded-lg border border-zinc-200 px-2.5 py-1.5 text-xs font-medium text-zinc-500 hover:bg-white dark:border-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-900"
                >
                  清除标记筛选
                </button>
              ) : null}
            </div>
          </div>
          <div className="flex flex-wrap gap-2 border-b border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-950">
            <div className="mr-1 flex items-center text-xs font-semibold text-zinc-500 dark:text-zinc-400">
              按成本信号筛选
            </div>
            {FLAG_FILTER_OPTIONS.map((flag) => {
              const active = flagFilters.includes(flag.value);
              return (
                <button
                  key={flag.value}
                  type="button"
                  onClick={() => toggleFlagFilter(flag.value)}
                  className={`rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ring-inset transition-colors ${
                    active
                      ? "bg-blue-50 text-blue-700 ring-blue-600/20 dark:bg-blue-900/30 dark:text-blue-300"
                      : "bg-zinc-50 text-zinc-500 ring-zinc-500/10 hover:bg-zinc-100 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800"
                  }`}
                  aria-pressed={active}
                >
                  {flag.label}
                </button>
              );
            })}
          </div>
          <SessionList sessions={filteredItems} />
        </div>
      )}
    </div>
  );
}
