"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { api, type LiveMetricsSummary, type SessionSummary, type FindingSummary, type NoProgressCandidate, type TelemetryStatusResponse } from "@/lib/api";
import { formatTokens, formatPercent } from "@/lib/format";
import { StatCard } from "@/components/dashboard/stat-card";
import { EmptyState } from "@/components/empty-state";
import { useVisibilityPolling } from "@/lib/use-visibility-polling";
import { useTelemetrySSE } from "@/lib/use-telemetry-sse";
import { FindingsList } from "@/components/sessions/findings-list";
import { CandidateWindowPanel } from "@/components/sessions/candidate-window-panel";
import { cn } from "@/lib/utils";
import { 
  ArrowRight, 
  Clock, 
  AlertTriangle, 
  Activity, 
  FileText, 
  CheckCircle2, 
  XCircle, 
  ChevronRight,
  Sparkles
} from "lucide-react";

type LoadState =
  | { tag: "loading" }
  | { tag: "error"; message: string }
  | { tag: "ready"; live: LiveMetricsSummary; sessions: SessionSummary[]; telemetry: TelemetryStatusResponse | null };

const DEFAULT_POLL_INTERVAL_MS = 300_000;

function tokenDonutGradient(parts: Array<{ value: number; color: string }>, total: number) {
  if (total <= 0) return "#e4e4e7";
  let cursor = 0;
  const stops: string[] = [];
  for (const part of parts) {
    if (part.value <= 0) continue;
    const start = (cursor / total) * 100;
    cursor += part.value;
    const end = (cursor / total) * 100;
    stops.push(`${part.color} ${start.toFixed(2)}% ${end.toFixed(2)}%`);
  }
  return `conic-gradient(${stops.join(", ")})`;
}

function SourceBadgeMini({ sourceKind }: { sourceKind: string }) {
  if (sourceKind === "otel") {
    return (
      <span className="inline-flex items-center rounded px-1 py-0 text-[10px] font-semibold bg-purple-100 text-purple-700 dark:bg-purple-900/30 dark:text-purple-300">
        OTel
      </span>
    );
  }
  if (sourceKind === "fixture") {
    return (
      <span className="inline-flex items-center rounded px-1 py-0 text-[10px] font-semibold bg-teal-100 text-teal-700 dark:bg-teal-900/30 dark:text-teal-300">
        Fixture
      </span>
    );
  }
  return null;
}

function sessionStartMs(session: SessionSummary) {
  const parsed = session.started_at ? Date.parse(session.started_at) : Number.NaN;
  return Number.isFinite(parsed) ? parsed : 0;
}

function buildSessionTrend(sessions: SessionSummary[]) {
  return [...sessions]
    .sort((a, b) => sessionStartMs(a) - sessionStartMs(b))
    .map((session, index) => ({
      label: session.started_at
        ? new Date(session.started_at).toLocaleDateString("zh-CN", { month: "2-digit", day: "2-digit" })
        : `#${index + 1}`,
      tokens: session.total_tokens,
      cost: session.estimated_cost,
      findings: session.finding_count,
      cache: session.total_cache_read_tokens + session.total_cache_write_tokens,
    }));
}

function TrendAreaChart({ points }: { points: ReturnType<typeof buildSessionTrend> }) {
  const width = 660;
  const height = 250;
  const paddingLeft = 74;
  const paddingRight = 30;
  const paddingTop = 22;
  const paddingBottom = 52;
  const chartWidth = width - paddingLeft - paddingRight;
  const chartHeight = height - paddingTop - paddingBottom;
  const maxTokens = Math.max(...points.map((point) => point.tokens), 1);
  const maxFindings = Math.max(...points.map((point) => point.findings), 1);
  const xStep = points.length > 1 ? chartWidth / (points.length - 1) : 0;
  const coords = points.map((point, index) => {
    const x = paddingLeft + xStep * index;
    const y = paddingTop + chartHeight - (point.tokens / maxTokens) * chartHeight;
    const findingY = paddingTop + chartHeight - (point.findings / maxFindings) * chartHeight;
    return { ...point, x, y, findingY };
  });
  const line = coords.map((point) => `${point.x},${point.y}`).join(" ");
  const baselineY = paddingTop + chartHeight;
  const area = `${paddingLeft},${baselineY} ${line} ${width - paddingRight},${baselineY}`;
  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const xLabelIndexes = new Set(points.map((_, index) => index).filter((index) => points.length <= 6 || index === 0 || index === points.length - 1 || index % Math.ceil(points.length / 4) === 0));

  return (
    <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">全会话 Token 趋势</h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">蓝色面积展示 Token 消耗走势，红线展示发现数量变化。</p>
        </div>
        <span className="rounded-full bg-blue-50 px-2 py-1 text-[11px] font-semibold text-blue-600 dark:bg-blue-950/30 dark:text-blue-300">Sessions</span>
      </div>
      <div className="mt-4 overflow-hidden rounded-xl bg-gradient-to-b from-blue-50/80 to-white p-2 dark:from-blue-950/25 dark:to-zinc-950">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-64 w-full" role="img" aria-label="全会话 Token 趋势图">
          <defs>
            <linearGradient id="tokenTrendFill" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="#2563eb" stopOpacity="0.58" />
              <stop offset="55%" stopColor="#3b82f6" stopOpacity="0.26" />
              <stop offset="100%" stopColor="#60a5fa" stopOpacity="0.06" />
            </linearGradient>
            <filter id="tokenTrendGlow" x="-10%" y="-10%" width="120%" height="120%">
              <feGaussianBlur stdDeviation="3" result="coloredBlur" />
              <feMerge>
                <feMergeNode in="coloredBlur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          {yTicks.map((tick) => {
            const y = baselineY - tick * chartHeight;
            return (
              <g key={tick}>
                <line x1={paddingLeft} x2={width - paddingRight} y1={y} y2={y} stroke="currentColor" className="text-zinc-200 dark:text-zinc-800" strokeDasharray="4 6" />
                <text x={paddingLeft - 10} y={y + 4} textAnchor="end" className="fill-zinc-500 text-[11px] font-medium">
                  {formatTokens(Math.round(maxTokens * tick))}
                </text>
              </g>
            );
          })}
          <line x1={paddingLeft} x2={paddingLeft} y1={paddingTop} y2={baselineY} stroke="currentColor" className="text-zinc-300 dark:text-zinc-700" />
          <line x1={paddingLeft} x2={width - paddingRight} y1={baselineY} y2={baselineY} stroke="currentColor" className="text-zinc-300 dark:text-zinc-700" />
          <polygon points={area} fill="url(#tokenTrendFill)" />
          <polyline points={line} fill="none" stroke="#2563eb" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" filter="url(#tokenTrendGlow)" />
          <polyline points={coords.map((point) => `${point.x},${point.findingY}`).join(" ")} fill="none" stroke="#ef4444" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" strokeDasharray="5 6" />
          {coords.map((point, index) => (
            <g key={`${point.label}-${index}`}>
              {xLabelIndexes.has(index) ? (
                <text x={point.x} y={height - 12} textAnchor="middle" className="fill-zinc-500 text-[11px] font-medium">
                  {point.label}
                </text>
              ) : null}
              <circle cx={point.x} cy={point.y} r="5" fill="#2563eb" stroke="white" strokeWidth="2" />
              {point.findings > 0 ? <circle cx={point.x} cy={point.findingY} r="4" fill="#ef4444" stroke="white" strokeWidth="1.5" /> : null}
            </g>
          ))}
          <text x={(paddingLeft + width - paddingRight) / 2} y={height - 6} textAnchor="middle" className="fill-zinc-500 text-[11px] font-medium">会话时间</text>
          <text x={14} y={paddingTop + chartHeight / 2} transform={`rotate(-90 14 ${paddingTop + chartHeight / 2})`} textAnchor="middle" className="fill-zinc-500 text-[11px] font-medium">Token</text>
        </svg>
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
        <div className="rounded-lg bg-zinc-50 p-2 dark:bg-zinc-900/60"><span className="text-zinc-500">峰值</span><p className="font-mono font-semibold text-blue-600 dark:text-blue-400">{formatTokens(maxTokens)}</p></div>
        <div className="rounded-lg bg-zinc-50 p-2 dark:bg-zinc-900/60"><span className="text-zinc-500">会话</span><p className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">{points.length}</p></div>
        <div className="rounded-lg bg-zinc-50 p-2 dark:bg-zinc-900/60"><span className="text-zinc-500">发现</span><p className="font-mono font-semibold text-red-600 dark:text-red-400">{points.reduce((sum, point) => sum + point.findings, 0)}</p></div>
      </div>
    </div>
  );
}

function ToolProfilePreview({ sessions }: { sessions: SessionSummary[] }) {
  const input = sessions.reduce((sum, session) => sum + session.total_input_tokens, 0);
  const output = sessions.reduce((sum, session) => sum + session.total_output_tokens, 0);
  const cache = sessions.reduce((sum, session) => sum + session.total_cache_read_tokens + session.total_cache_write_tokens, 0);
  const findings = sessions.reduce((sum, session) => sum + session.finding_count, 0);
  const bars = [
    { label: "输入画像", value: input, color: "bg-blue-500" },
    { label: "输出画像", value: output, color: "bg-violet-500" },
    { label: "缓存复用", value: cache, color: "bg-cyan-500" },
    { label: "浪费发现", value: findings, color: "bg-amber-500" },
  ];
  const max = Math.max(...bars.map((bar) => bar.value), 1);

  return (
    <div className="rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">工具画像概览</h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">把输入、输出、缓存与发现聚成可比较的工具行为画像。</p>
        </div>
        <Sparkles className="h-4 w-4 text-violet-500" />
      </div>
      <div className="mt-4 space-y-3">
        {bars.map((bar) => (
          <div key={bar.label}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-zinc-700 dark:text-zinc-300">{bar.label}</span>
              <span className="font-mono text-zinc-500">{bar.label === "浪费发现" ? bar.value : formatTokens(bar.value)}</span>
            </div>
            <div className="h-3 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-900">
              <div className={cn("h-full rounded-full", bar.color)} style={{ width: `${Math.max((bar.value / max) * 100, bar.value > 0 ? 8 : 0)}%` }} />
            </div>
          </div>
        ))}
      </div>
      <div className="mt-5 grid grid-cols-2 gap-3">
        <div className="rounded-xl bg-gradient-to-br from-violet-50 to-blue-50 p-3 dark:from-violet-950/30 dark:to-blue-950/20">
          <p className="text-[11px] text-zinc-500">缓存占比</p>
          <p className="mt-1 font-mono text-lg font-bold text-violet-600 dark:text-violet-300">{formatPercent(cache, Math.max(input + output + cache, 1))}</p>
        </div>
        <div className="rounded-xl bg-gradient-to-br from-amber-50 to-rose-50 p-3 dark:from-amber-950/30 dark:to-rose-950/20">
          <p className="text-[11px] text-zinc-500">平均发现</p>
          <p className="mt-1 font-mono text-lg font-bold text-amber-600 dark:text-amber-300">{(findings / Math.max(sessions.length, 1)).toFixed(1)}</p>
        </div>
      </div>
    </div>
  );
}

export default function DashboardPage() {
  const [state, setState] = useState<LoadState>({ tag: "loading" });
  const [refreshIntervalMs, setRefreshIntervalMs] = useState(DEFAULT_POLL_INTERVAL_MS);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [selectedFindings, setSelectedFindings] = useState<FindingSummary[]>([]);
  const [selectedCandidates, setSelectedCandidates] = useState<NoProgressCandidate[]>([]);
  const [loadingFindings, setLoadingFindings] = useState(false);
  const [sseConnected, setSSEConnected] = useState(false);
  const mountedRef = useRef(true);

  const _loadDashboard = async (mode: "initial" | "poll") => {
    try {
      const [monitoring, live, recent, telemetry] = await Promise.all([
        api.monitoring.status(),
        api.liveMetrics(),
        api.sessions.list(10, 0),
        api.telemetry.status().catch(() => null),
      ]);
      if (!mountedRef.current) {
        return;
      }
      setRefreshIntervalMs(Math.max(monitoring.refresh_interval_seconds, 1) * 1000);
      setRefreshError(null);
      setState({ tag: "ready", live, sessions: recent.items, telemetry });

      // Auto-select first session if none is selected
      if (!selectedSessionId && recent.items.length > 0) {
        setSelectedSessionId(recent.items[0].id);
      }
    } catch (err) {
      if (!mountedRef.current) {
        return;
      }
      const message = err instanceof Error ? err.message : "Failed to load dashboard data";
      if (mode === "poll" && state.tag === "ready") {
        setRefreshError(message);
        return;
      }
      setState({ tag: "error", message });
    }
  };

  const loadDashboardRef = useRef(_loadDashboard);
  useEffect(() => {
    loadDashboardRef.current = _loadDashboard;
  });

  const loadDashboard = useCallback((mode: "initial" | "poll") => {
    return loadDashboardRef.current(mode);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadDashboard("initial");
    return () => {
      mountedRef.current = false;
    };
  }, [loadDashboard]);

  // Fetch findings for the active selected session
  useEffect(() => {
    if (!selectedSessionId) return;
    let active = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reset loading before async fetch
    setLoadingFindings(true);
    Promise.all([
      api.sessions.findings(selectedSessionId),
      api.sessions.candidates(selectedSessionId).catch(() => []),
    ])
      .then(([res, candidates]) => {
        if (active) {
          setSelectedFindings(res.items);
          setSelectedCandidates(Array.isArray(candidates) ? candidates : []);
          setLoadingFindings(false);
        }
      })
      .catch((err) => {
        console.error("Failed to load selected session findings:", err);
        if (active) {
          setSelectedCandidates([]);
          setLoadingFindings(false);
        }
      });
    return () => {
      active = false;
    };
  }, [selectedSessionId]);

  // SSE is primary real-time channel; polling is fallback
  const effectivePollMs = sseConnected
    ? Math.max(refreshIntervalMs, 300_000)  // 5 min backup when SSE active
    : refreshIntervalMs;

  useVisibilityPolling({
    enabled: state.tag === "ready",
    intervalMs: effectivePollMs,
    onPoll: () => loadDashboard("poll"),
  });

  useTelemetrySSE({
    enabled: state.tag === "ready",
    callbacks: {
      onSessionUpdated: () => {
        void loadDashboard("poll");
      },
      onReceiverStatus: (data) => {
        setSSEConnected(data.connected);
      },
    },
  });

  if (state.tag === "loading") {
    return (
      <div className="space-y-6">
        <div>
          <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">监控总览</h2>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
            Token 消耗、运行态势与异常浪费问题自感知看板
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[...Array(4)].map((_, i) => (
            <div
              key={i}
              className="animate-pulse rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950"
            >
              <div className="h-4 w-24 rounded bg-zinc-200 dark:bg-zinc-800" />
              <div className="mt-2 h-8 w-20 rounded bg-zinc-100 dark:bg-zinc-900" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (state.tag === "error") {
    return (
      <div className="space-y-6">
        <div>
          <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">监控总览</h2>
        </div>
        <div className="rounded-lg border border-red-200 bg-red-50 p-6 dark:border-red-900 dark:bg-red-950">
          <p className="text-sm font-medium text-red-600 dark:text-red-400">
            数据加载失败
          </p>
          <p className="mt-1 text-xs text-red-500 dark:text-red-300">{state.message}</p>
        </div>
      </div>
    );
  }

  const { live, sessions } = state;

  if (live.session_count === 0) {
    return (
      <div className="space-y-6">
        <div>
          <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">监控总览</h2>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
            Token 消耗、运行态势与异常浪费问题自感知看板
          </p>
        </div>
        <EmptyState
          className="mt-6"
          title="暂无导入的会话日志数据"
          description="请前往“系统设置（Settings）”配置日志存放目录以开启全自动监控。当检测到新的会话日志后，相应的分析指标与问题发现将会实时呈现在此。"
        />
      </div>
    );
  }

  // Find the selected session object details dynamically from summary list
  const selectedSession = sessions.find((s) => s.id === selectedSessionId) || sessions[0];
  const selectedTokenParts = selectedSession
    ? [
        { label: "输入", helper: "新增输入", value: selectedSession.total_input_tokens, color: "#3b82f6", textClass: "text-blue-600 dark:text-blue-400" },
        { label: "输出", helper: "模型输出", value: selectedSession.total_output_tokens, color: "#a855f7", textClass: "text-purple-600 dark:text-purple-400" },
        { label: "缓存读取", helper: "复用历史", value: selectedSession.total_cache_read_tokens, color: "#06b6d4", textClass: "text-cyan-600 dark:text-cyan-400" },
        { label: "缓存写入", helper: "写入缓存", value: selectedSession.total_cache_write_tokens, color: "#f97316", textClass: "text-orange-600 dark:text-orange-400" },
      ]
    : [];
  const dominantTokenPart = selectedTokenParts.reduce(
    (max, part) => (part.value > max.value ? part : max),
    selectedTokenParts[0] ?? { label: "暂无", helper: "", value: 0, color: "#e4e4e7", textClass: "text-zinc-500" },
  );
  const sessionTrend = buildSessionTrend(sessions);

  return (
    <div className="space-y-6">
      {/* Title block */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">监控总览</h2>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
            Token 消耗、运行态势与异常浪费问题自感知看板
          </p>
        </div>
        <div className="flex items-center gap-2">
          {state.telemetry?.receiver_connected && (
            <span className="inline-flex items-center gap-1 rounded-md bg-purple-50 px-2.5 py-1 text-xs font-medium text-purple-700 ring-1 ring-inset ring-purple-600/10 dark:bg-purple-950/30 dark:text-purple-400">
              <Activity className="h-3 w-3 text-purple-500" />
              OTel 接收中 · {state.telemetry.ingested_span_count} spans
            </span>
          )}
          {refreshError ? (
            <span className="inline-flex items-center rounded-md bg-red-50 px-2.5 py-1 text-xs font-medium text-red-700 ring-1 ring-inset ring-red-600/10 dark:bg-red-950/30 dark:text-red-400">
              重试自动更新失败
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-xs text-zinc-400">
              <Activity className="h-3 w-3 animate-pulse text-blue-500" />
              后台监控中 · 自动轮询活跃
            </span>
          )}
        </div>
      </div>

      {refreshError ? (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300">
          看板数据自动刷新出错: {refreshError}
        </div>
      ) : null}

      {/* Metrics Row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="全网总 Token 消耗"
          value={formatTokens(live.total_tokens)}
          subtitle={`累计接入 ${live.session_count} 个会话日志`}
        />
        <StatCard
          title="已监控会话总数"
          value={String(live.session_count)}
          subtitle={live.latest_session_id ? "包含最新活动会话" : "暂无活跃会话"}
        />
        <StatCard
          title="当前活跃（运行中）"
          value={String(live.running_session_count)}
          subtitle={live.running_session_count > 0 ? "检测到实时日志流动" : "目前呈静默状态"}
          variant={live.running_session_count > 0 ? "warning" : "default"}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(320px,1fr)]">
        <TrendAreaChart points={sessionTrend} />
        <ToolProfilePreview sessions={sessions} />
      </div>

      {/* CC Switch inspired split view layout */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        
        {/* Left Column: 会话卡片列表 (width: 1/3 on large screens) */}
        <div className="lg:col-span-1 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-zinc-700 dark:text-zinc-300 flex items-center gap-1.5">
              <FileText className="h-4 w-4 text-blue-500" />
              会话列表 <span className="text-xs bg-blue-100 dark:bg-blue-900/40 text-blue-600 dark:text-blue-400 px-1.5 py-0.5 rounded font-bold">{sessions.length}</span>
            </h3>
            <span className="text-xs text-zinc-400">点击切换诊断视图</span>
          </div>

          <div className="space-y-3 max-h-[640px] overflow-y-auto pr-1">
            {sessions.map((s) => {
              const isSelected = s.id === selectedSessionId;
              const hasFindings = s.finding_count > 0;
              return (
                <div
                  key={s.id}
                  onClick={() => setSelectedSessionId(s.id)}
                  className={cn(
                    "p-4 rounded-xl border text-left cursor-pointer transition-all duration-200 relative group",
                    isSelected
                      ? "border-blue-500 bg-blue-50/10 dark:border-blue-400 dark:bg-blue-950/20 ring-1 ring-blue-500/25 shadow-sm"
                      : "border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 hover:border-zinc-300 dark:hover:border-zinc-700 hover:shadow-xs"
                  )}
                >
                  {/* Selected Indicator */}
                  {isSelected && (
                    <div className="absolute left-0 top-4 bottom-4 w-1 bg-blue-500 dark:bg-blue-400 rounded-r-md" />
                  )}

                  <div className="flex items-start justify-between gap-2 pl-1.5">
                    {/* Running status and Display title */}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        {s.status === "running" ? (
                          <span className="relative flex h-2 w-2 flex-shrink-0">
                            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                            <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                          </span>
                        ) : s.status === "failed" ? (
                          <XCircle className="h-3.5 w-3.5 text-red-500 flex-shrink-0" />
                        ) : (
                          <CheckCircle2 className="h-3.5 w-3.5 text-blue-500 flex-shrink-0" />
                        )}
                        <span className={cn(
                          "truncate text-sm font-semibold tracking-tight block",
                          isSelected ? "text-blue-600 dark:text-blue-400" : "text-zinc-900 dark:text-zinc-100"
                        )}>
                          {s.display_title}
                        </span>
                      </div>

                      {/* source label / turns */}
                      <p className="mt-1 text-xs text-zinc-400 dark:text-zinc-500 font-mono truncate">
                        <SourceBadgeMini sourceKind={s.source_kind} />{" "}
                        {s.source_label || "未知环境"} · {s.turn_count} 轮交互
                      </p>
                    </div>

                    {/* Chevron icon indicator */}
                    <ChevronRight className={cn(
                      "h-4 w-4 text-zinc-400 transition-transform group-hover:translate-x-0.5",
                      isSelected && "text-blue-500 dark:text-blue-400 translate-x-0.5"
                    )} />
                  </div>

                  {/* Micro breakdown */}
                  <div className="mt-3 flex items-center justify-between text-xs border-t border-zinc-100 dark:border-zinc-900/60 pt-2.5 pl-1.5">
                    <span className="font-semibold text-blue-600 dark:text-blue-400 font-mono">
                      {formatTokens(s.total_tokens)}
                    </span>
                    {hasFindings && (
                      <span className="inline-flex items-center rounded-full bg-amber-50 px-2 py-0.5 text-xs font-semibold text-amber-700 ring-1 ring-inset ring-amber-600/10 dark:bg-amber-900/20 dark:text-amber-400">
                        {s.finding_count} 问题
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Column: 选中会话诊断及感知详情 (width: 2/3 on large screens) */}
        <div className="lg:col-span-2">
          {selectedSession ? (
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-6 space-y-6 shadow-sm">
              
              {/* Header card details */}
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-zinc-200/60 dark:border-zinc-900">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-zinc-100 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                      {selectedSession.status === "running" ? "活跃中" : selectedSession.status === "failed" ? "已失败" : "已完成"}
                    </span>
                    <span className="text-xs text-zinc-400 flex items-center gap-1 font-mono">
                      <Clock className="w-3.5 h-3.5" />
                      创建时间: {new Date(selectedSession.started_at || "").toLocaleString("zh-CN")}
                    </span>
                  </div>
                  <h3 className="text-lg font-bold text-zinc-900 dark:text-zinc-50 leading-snug">
                    {selectedSession.display_title}
                  </h3>
                </div>

                <Link
                  href={`/sessions/${selectedSession.id}`}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 dark:bg-blue-500 py-2 px-4 text-xs font-semibold text-white hover:bg-blue-700 dark:hover:bg-blue-600 shadow-sm transition-colors whitespace-nowrap self-start md:self-center"
                >
                  深入执行树分析
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>

              {/* Token Breakdown Visual Row */}
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <h4 className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">Token 消耗占比剖析</h4>
                  <span className="text-xs text-zinc-500 font-mono">
                    共销 <span className="font-semibold text-blue-600 dark:text-blue-400 font-mono">{formatTokens(selectedSession.total_tokens)}</span>
                  </span>
                </div>

                {selectedSession.total_tokens > 0 ? (
                  <div className="grid gap-4 md:grid-cols-[10rem_1fr] md:items-center">
                    <div className="flex justify-center">
                      <div
                        aria-label="选中会话 Token 组成环形图"
                        className="relative h-36 w-36 rounded-full"
                        style={{
                          background: tokenDonutGradient(
                            selectedTokenParts.map((part) => ({ value: part.value, color: part.color })),
                            selectedSession.total_tokens,
                          ),
                        }}
                      >
                        <div className="absolute inset-6 flex flex-col items-center justify-center rounded-full bg-white text-center shadow-inner dark:bg-zinc-950">
                          <span className="text-[10px] font-semibold text-zinc-500">最大占比</span>
                          <span className="mt-0.5 text-sm font-bold text-zinc-900 dark:text-zinc-50">{dominantTokenPart.label}</span>
                          <span className="font-mono text-xs font-semibold text-blue-600 dark:text-blue-400">
                            {formatPercent(dominantTokenPart.value, selectedSession.total_tokens)}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {selectedTokenParts.map((part) => (
                        <div key={part.label} className="rounded border border-zinc-100 bg-zinc-50/50 p-2.5 dark:border-zinc-900 dark:bg-zinc-900/30">
                          <div className="flex items-center gap-1.5 text-xs text-zinc-500">
                            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: part.color }} />
                            <span className="font-semibold text-zinc-700 dark:text-zinc-300">{part.label}</span>
                            <span>{part.helper}</span>
                          </div>
                          <p className={`mt-1 text-xs font-semibold font-mono ${part.textClass}`}>
                            {formatTokens(part.value)} ({formatPercent(part.value, selectedSession.total_tokens)})
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-zinc-400">目前阶段暂未消耗任何 Token</p>
                )}
              </div>

              {/* Anomaly findings summary block */}
              <div className="space-y-3 pt-2">
                <div className="flex items-center justify-between">
                  <h4 className="text-sm font-semibold text-zinc-700 dark:text-zinc-300 flex items-center gap-1.5">
                    <AlertTriangle className="h-4 w-4 text-amber-500" />
                    {selectedFindings.length > 0 ? "诊断出的浪费模式" : "疑似空转片段（待复核）"}
                  </h4>
                  <span className="text-xs text-zinc-400 font-mono">
                    {selectedFindings.length > 0
                      ? `已发现 ${selectedFindings.length} 处隐患`
                      : `候选 ${selectedCandidates.length} 个`}
                  </span>
                </div>

                <div className="max-h-[300px] overflow-y-auto">
                  {loadingFindings ? (
                    <div className="py-12 flex flex-col items-center justify-center gap-2">
                      <div className="h-6 w-6 animate-spin rounded-full border-2 border-zinc-300 border-t-blue-500" />
                      <p className="text-xs text-zinc-400">拉取浪费隐患分析中...</p>
                    </div>
                  ) : (
                    selectedFindings.length > 0 ? (
                      <FindingsList findings={selectedFindings} />
                    ) : selectedCandidates.length > 0 ? (
                      <CandidateWindowPanel candidates={selectedCandidates} />
                    ) : (
                      <FindingsList findings={selectedFindings} />
                    )
                  )}
                </div>
              </div>

            </div>
          ) : (
            <div className="h-full flex items-center justify-center rounded-2xl border border-dashed border-zinc-300 p-8 dark:border-zinc-800">
              <p className="text-sm text-zinc-400">请选择左侧会话，即可快速获得深度诊断洞察面板</p>
            </div>
          )}
        </div>

      </div>
    </div>
  );
}
