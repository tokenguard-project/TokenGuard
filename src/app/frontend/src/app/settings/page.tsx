"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  api,
  type MonitoringRefreshItem,
  type MonitoringScanRunSummary,
  type EvidenceLevelInfo,
  type MonitoringSettingsResponse,
  type MonitoringStatusResponse,
  type OtelEvidenceLevel,
  type TelemetryStatusResponse,
} from "@/lib/api";
import { useVisibilityPolling } from "@/lib/use-visibility-polling";
import { useTheme, type AppTheme } from "@/components/theme/theme-provider";

type LoadState =
  | { tag: "loading" }
  | { tag: "error"; message: string }
  | { tag: "ready" };

type BannerState =
  | { tone: "success" | "error"; message: string }
  | null;

const SETTINGS_STATUS_POLL_MS = 10_000;

function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    return `${error.code}: ${error.message}`;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return fallback;
}


export default function SettingsPage() {
  const { theme, setTheme } = useTheme();
  const [loadState, setLoadState] = useState<LoadState>({ tag: "loading" });
  const [settings, setSettings] = useState<MonitoringSettingsResponse | null>(null);
  const [status, setStatus] = useState<MonitoringStatusResponse | null>(null);
  const [refreshItems, setRefreshItems] = useState<MonitoringRefreshItem[]>([]);
  const [sessionsDir, setSessionsDir] = useState("");
  const [autoImportOnStartup, setAutoImportOnStartup] = useState(true);
  const [redactSensitive, setRedactSensitive] = useState(true);
  const [otelEvidenceLevel, setOtelEvidenceLevel] = useState<OtelEvidenceLevel>("higher");
  const [evidenceLevels, setEvidenceLevels] = useState<EvidenceLevelInfo[]>([]);
  const [refreshIntervalSeconds, setRefreshIntervalSeconds] = useState("300");
  const [enableBackgroundMonitoring, setEnableBackgroundMonitoring] = useState(true);
  const [enableFileWatcher, setEnableFileWatcher] = useState(true);
  const [banner, setBanner] = useState<BannerState>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [telemetry, setTelemetry] = useState<TelemetryStatusResponse | null>(null);
  const mountedRef = useRef(true);

  async function loadSettingsAndStatus() {
    const [nextSettings, nextStatus, nextTelemetry, nextEvidenceLevels] = await Promise.all([
      api.settings.get(),
      api.monitoring.status(),
      api.telemetry.status().catch(() => null),
      api.settings.evidenceLevels(),
    ]);

    return { nextSettings, nextStatus, nextTelemetry, nextEvidenceLevels };
  }

  const _pollMonitoringStatus = async () => {
    try {
      const nextStatus = await api.monitoring.status();
      if (!mountedRef.current) {
        return;
      }
      setStatus(nextStatus);
    } catch {
      // Keep the last successful status visible during silent polling failures.
    }
  };

  const pollRef = useRef(_pollMonitoringStatus);
  useEffect(() => {
    pollRef.current = _pollMonitoringStatus;
  });

  const pollMonitoringStatus = useCallback(() => {
    return pollRef.current();
  }, []);

  useEffect(() => {
    mountedRef.current = true;

    async function load() {
      try {
        const { nextSettings, nextStatus, nextTelemetry, nextEvidenceLevels } = await loadSettingsAndStatus();
        if (!mountedRef.current) {
          return;
        }
        setSettings(nextSettings);
        setStatus(nextStatus);
        setTelemetry(nextTelemetry);
        setEvidenceLevels(nextEvidenceLevels.levels);
        setOtelEvidenceLevel(nextSettings.otel_evidence_level);
        setSessionsDir(nextSettings.sessions_dir ?? "");
        setAutoImportOnStartup(nextSettings.auto_import_on_startup);
        setRedactSensitive(nextSettings.redact_sensitive);
        setRefreshIntervalSeconds(String(nextSettings.refresh_interval_seconds));
        setEnableBackgroundMonitoring(nextSettings.enable_background_monitoring);
        setEnableFileWatcher(nextSettings.enable_file_watcher);
        setRefreshItems([]);
        setLoadState({ tag: "ready" });
      } catch (error) {
        if (!mountedRef.current) {
          return;
        }
        setLoadState({
          tag: "error",
          message: getErrorMessage(error, "设置加载失败"),
        });
      }
    }

    load();
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useVisibilityPolling({
    enabled: loadState.tag === "ready",
    intervalMs: SETTINGS_STATUS_POLL_MS,
    onPoll: pollMonitoringStatus,
  });

  async function handleSave() {
    setIsSaving(true);
    setBanner(null);
    const normalizedRefreshIntervalSeconds = Math.max(
      Number.parseInt(refreshIntervalSeconds, 10) || 1,
      1,
    );
    try {
      const nextSettings = await api.settings.update({
        sessions_dir: sessionsDir.trim() || null,
        auto_import_on_startup: autoImportOnStartup,
        redact_sensitive: redactSensitive,
        refresh_interval_seconds: normalizedRefreshIntervalSeconds,
        enable_background_monitoring: enableBackgroundMonitoring,
        enable_file_watcher: enableFileWatcher,
        otel_evidence_level: otelEvidenceLevel,
      });

      const nextStatus = await api.monitoring.status();
      setSettings(nextSettings);
      setStatus(nextStatus);
      setSessionsDir(nextSettings.sessions_dir ?? "");
      setAutoImportOnStartup(nextSettings.auto_import_on_startup);
      setRedactSensitive(nextSettings.redact_sensitive);
      setOtelEvidenceLevel(nextSettings.otel_evidence_level);
      setRefreshIntervalSeconds(String(nextSettings.refresh_interval_seconds));
      setEnableBackgroundMonitoring(nextSettings.enable_background_monitoring);
      setEnableFileWatcher(nextSettings.enable_file_watcher);
      setRefreshItems([]);
      setBanner({ tone: "success", message: "设置已保存" });
    } catch (error) {
      setBanner({ tone: "error", message: getErrorMessage(error, "保存设置失败") });
    } finally {
      setIsSaving(false);
    }
  }

  async function handleRefresh() {
    setIsRefreshing(true);
    setBanner(null);
    try {
      const response = await api.monitoring.refresh();
      const nextStatus = await api.monitoring.status();
      setStatus(nextStatus);
      setRefreshItems(response.items);
      setBanner({ tone: "success", message: "刷新已完成" });
    } catch (error) {
      setBanner({ tone: "error", message: getErrorMessage(error, "刷新监控失败") });
    } finally {
      setIsRefreshing(false);
    }
  }

  if (loadState.tag === "loading") {
    return (
      <div>
        <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">设置</h2>
        <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
          配置会话日志目录、脱敏规则和监控刷新方式
        </p>
        <div className="mt-6 rounded-lg border border-zinc-200 bg-white p-6 text-sm text-zinc-500 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-400">
          正在加载设置...
        </div>
      </div>
    );
  }

  if (loadState.tag === "error") {
    return (
      <div>
        <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">设置</h2>
        <div className="mt-6 rounded-lg border border-red-200 bg-red-50 p-6 dark:border-red-900 dark:bg-red-950">
          <p className="text-sm font-medium text-red-700 dark:text-red-300">设置加载失败</p>
          <p className="mt-2 text-sm text-red-600 dark:text-red-400">{loadState.message}</p>
        </div>
      </div>
    );
  }

  const lastRun: MonitoringScanRunSummary | null = status?.last_run ?? null;

  return (
    <div>
      <h2 className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">设置</h2>
      <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
        配置会话日志目录、脱敏规则和监控刷新方式
      </p>

      {banner ? (
        <div
          className={[
            "mt-4 rounded-lg border px-4 py-3 text-sm",
            banner.tone === "success"
              ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-300"
              : "border-red-200 bg-red-50 text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300",
          ].join(" ")}
        >
          {banner.message}
        </div>
      ) : null}

      <div className="mt-6 grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,2fr)_minmax(320px,1fr)]">
        <section className="rounded-lg border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-950">
          <h3 className="text-sm font-medium text-zinc-900 dark:text-zinc-100">监控设置</h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
            选择 OpenClaw 会话日志目录，并控制导入后的路径展示方式。
          </p>

          <div className="mt-5 space-y-5">
            <label className="block text-sm text-zinc-700 dark:text-zinc-300">
              <span className="font-medium">会话日志目录</span>
              <input
                aria-label="会话日志目录"
                className="mt-2 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 outline-none transition focus:border-zinc-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                value={sessionsDir}
                onChange={(event) => setSessionsDir(event.target.value)}
                placeholder="留空时使用默认 OpenClaw 目录"
              />
            </label>

            <div className="grid gap-4 sm:grid-cols-2">
              <label className="flex items-start gap-3 rounded-md border border-zinc-200 px-3 py-3 text-sm text-zinc-700 dark:border-zinc-800 dark:text-zinc-300">
                <input
                  aria-label="启动时自动导入"
                  className="mt-0.5 h-4 w-4 rounded border-zinc-300 text-zinc-900"
                  type="checkbox"
                  checked={autoImportOnStartup}
                  onChange={(event) => setAutoImportOnStartup(event.target.checked)}
                />
                <span>
                  <span className="block font-medium">启动时自动导入</span>
                  <span className="mt-1 block text-xs text-zinc-500 dark:text-zinc-400">
                    后端启动后自动执行一次非阻塞扫描。
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-3 rounded-md border border-zinc-200 px-3 py-3 text-sm text-zinc-700 dark:border-zinc-800 dark:text-zinc-300">
                <input
                  aria-label="隐藏敏感路径"
                  className="mt-0.5 h-4 w-4 rounded border-zinc-300 text-zinc-900"
                  type="checkbox"
                  checked={redactSensitive}
                  onChange={(event) => setRedactSensitive(event.target.checked)}
                />
                <span>
                  <span className="block font-medium">隐藏敏感路径</span>
                  <span className="mt-1 block text-xs text-zinc-500 dark:text-zinc-400">
                    在监控响应中展示相对或缩短后的路径。
                  </span>
                </span>
              </label>

              <label className="block text-sm text-zinc-700 dark:text-zinc-300">
                <span className="font-medium">刷新间隔（秒）</span>
                <input
                  aria-label="刷新间隔（秒）"
                  className="mt-2 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 outline-none transition focus:border-zinc-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                  min={1}
                  onChange={(event) => setRefreshIntervalSeconds(event.target.value)}
                  type="number"
                  value={refreshIntervalSeconds}
                />
              </label>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <label className="flex items-start gap-3 rounded-md border border-zinc-200 px-3 py-3 text-sm text-zinc-700 dark:border-zinc-800 dark:text-zinc-300">
                <input
                  aria-label="启用后台监控"
                  className="mt-0.5 h-4 w-4 rounded border-zinc-300 text-zinc-900"
                  type="checkbox"
                  checked={enableBackgroundMonitoring}
                  onChange={(event) => setEnableBackgroundMonitoring(event.target.checked)}
                />
                <span>
                  <span className="block font-medium">启用后台监控</span>
                  <span className="mt-1 block text-xs text-zinc-500 dark:text-zinc-400">
                    允许后端按间隔扫描，无需手动刷新。
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-3 rounded-md border border-zinc-200 px-3 py-3 text-sm text-zinc-700 dark:border-zinc-800 dark:text-zinc-300">
                <input
                  aria-label="启用文件监听"
                  className="mt-0.5 h-4 w-4 rounded border-zinc-300 text-zinc-900"
                  type="checkbox"
                  checked={enableFileWatcher}
                  onChange={(event) => setEnableFileWatcher(event.target.checked)}
                />
                <span>
                  <span className="block font-medium">启用文件监听</span>
                  <span className="mt-1 block text-xs text-zinc-500 dark:text-zinc-400">
                    可用时使用低延迟文件变更通知。
                  </span>
                </span>
              </label>
            </div>

            <div className="rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
                    背景颜色
                  </p>
                  <p className="mt-2 text-sm font-medium text-zinc-900 dark:text-zinc-100">
                    切换界面浅色或暗色背景
                  </p>
                </div>
                <div className="inline-flex rounded-lg border border-zinc-200 bg-white p-1 dark:border-zinc-800 dark:bg-zinc-950">
                  {(["dark", "light"] as AppTheme[]).map((option) => (
                    <button
                      key={option}
                      type="button"
                      onClick={() => setTheme(option)}
                      className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                        theme === option
                          ? "bg-blue-600 text-white shadow-sm"
                          : "text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-900"
                      }`}
                    >
                      {option === "dark" ? "暗色" : "浅色"}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
              <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
                实际使用目录
              </p>
              <p className="mt-2 text-sm text-zinc-900 dark:text-zinc-100">
                {settings?.resolved_sessions_dir ?? "未配置"}
              </p>
              <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
                {settings?.uses_default_sessions_dir
                  ? "正在使用默认目录"
                  : "正在使用自定义目录"}
              </p>
            </div>

            <div className="flex flex-wrap gap-3">
              <button
                className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-60 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
                disabled={isSaving}
                onClick={handleSave}
                type="button"
              >
                {isSaving ? "保存中..." : "保存设置"}
              </button>
              <button
                className="rounded-md border border-zinc-300 px-4 py-2 text-sm font-medium text-zinc-700 transition hover:border-zinc-400 hover:text-zinc-900 disabled:cursor-not-allowed disabled:opacity-60 dark:border-zinc-700 dark:text-zinc-300 dark:hover:border-zinc-500 dark:hover:text-zinc-100"
                disabled={isRefreshing || status?.is_scanning}
                onClick={handleRefresh}
                type="button"
              >
                {isRefreshing || status?.is_scanning ? "刷新中..." : "立即刷新"}
              </button>
            </div>
          </div>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-950">
          <h3 className="text-sm font-medium text-zinc-900 dark:text-zinc-100">OTel 遥测</h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
            查看 OTLP 接收状态，并选择本地采集证据级别。
          </p>

          <div className="mt-5 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
            <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
              Collector 地址
            </p>
            <p className="mt-2 text-sm font-mono text-zinc-900 dark:text-zinc-100">
              http://localhost:4318
            </p>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              Claude Code / OpenClaw → OTel Collector → Backend :8000
            </p>
          </div>

          <div className="mt-3 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
                  证据级别
                </p>
                <p className="mt-1 text-sm font-medium text-zinc-900 dark:text-zinc-100">
                  采集证据级别
                </p>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                  本地部署建议使用“更高”：采集工具输入输出摘要，用于识别空转片段；数据仅保存在本机 Collector / 后端数据库中。
                </p>
              </div>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300">
                默认：更高
              </span>
            </div>

            <div className="mt-4 grid gap-3 lg:grid-cols-3">
              {evidenceLevels.map((level) => {
                const selected = level.level === otelEvidenceLevel;
                return (
                  <label
                    key={level.level}
                    className={`cursor-pointer rounded-lg border px-3 py-3 text-sm transition ${
                      selected
                        ? "border-blue-300 bg-blue-50 text-blue-950 ring-1 ring-blue-200 dark:border-blue-700 dark:bg-blue-950/30 dark:text-blue-100 dark:ring-blue-900"
                        : "border-zinc-200 bg-white text-zinc-700 hover:border-zinc-300 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 dark:hover:border-zinc-700"
                    }`}
                  >
                    <span className="flex items-center gap-2">
                      <input
                        aria-label={`采集证据级别 ${level.label}`}
                        checked={selected}
                        className="h-4 w-4 border-zinc-300 text-blue-600"
                        name="otel-evidence-level"
                        onChange={() => setOtelEvidenceLevel(level.level)}
                        type="radio"
                      />
                      <span className="font-semibold">{level.label}</span>
                      <span className="font-mono text-[10px] uppercase text-zinc-400">{level.level}</span>
                    </span>
                    <span className="mt-2 block text-xs leading-5 text-zinc-500 dark:text-zinc-400">
                      {level.description}
                    </span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="mt-3 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
            <div className="flex items-center justify-between">
              <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
                接收状态
              </p>
              <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                telemetry?.receiver_connected
                  ? "bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300"
                  : "bg-zinc-100 text-zinc-600 ring-1 ring-inset ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400"
              }`}>
                {telemetry?.receiver_connected ? "已连接" : "空闲"}
              </span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
              <div>
                <span className="text-zinc-500">Span</span>
                <p className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                  {telemetry?.ingested_span_count ?? 0}
                </p>
              </div>
              <div>
                <span className="text-zinc-500">日志</span>
                <p className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                  {telemetry?.ingested_log_count ?? 0}
                </p>
              </div>
              <div>
                <span className="text-zinc-500">指标</span>
                <p className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                  {telemetry?.ingested_metric_count ?? 0}
                </p>
              </div>
              <div>
                <span className="text-zinc-500">错误</span>
                <p className="font-mono font-semibold text-red-600 dark:text-red-400">
                  {telemetry?.decode_error_count ?? 0}
                </p>
              </div>
            </div>
            {telemetry?.last_received_at && (
              <p className="mt-2 text-[10px] text-zinc-400">
                最近事件：{new Date(telemetry.last_received_at).toLocaleString("zh-CN")}
              </p>
            )}
          </div>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-950">
          <h3 className="text-sm font-medium text-zinc-900 dark:text-zinc-100">监控状态</h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
            查看当前展示路径和最近一次扫描摘要。
          </p>

          <div className="mt-5 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
            <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
              展示路径
            </p>
            <p className="mt-2 text-sm text-zinc-900 dark:text-zinc-100">
              {status?.effective_sessions_dir ?? "不可用"}
            </p>
            <div className="mt-3 space-y-1 text-xs text-zinc-500 dark:text-zinc-400">
              <p>
                刷新间隔：{status?.refresh_interval_seconds ?? settings?.refresh_interval_seconds ?? 300} 秒
              </p>
              <p>
                后台监控：{status?.background_monitoring_enabled ? "已启用" : "已停用"}
              </p>
              <p>文件监听：{status?.file_watcher_enabled ? "已启用" : "已停用"}</p>
              <p>文件监听可用：{status?.watcher_available ? "是" : "否"}</p>
              <p>文件监听状态：{status?.watcher_status === "running" ? "运行中" : status?.watcher_status ?? "已停用"}</p>
            </div>
          </div>

          <div className="mt-5 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
            <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
              最近扫描
            </p>
            {lastRun ? (
              <div className="mt-3 space-y-2 text-sm text-zinc-700 dark:text-zinc-300">
                <p className="font-medium text-zinc-900 dark:text-zinc-100">{lastRun.id}</p>
                <p>{lastRun.trigger}</p>
                <p>{lastRun.status}</p>
                <p>开始：{lastRun.started_at}</p>
                <p>结束：{lastRun.finished_at ?? "未结束"}</p>
                <p>完成：{lastRun.completed_count}</p>
                <p>替换：{lastRun.replaced_count}</p>
                <p>失败：{lastRun.failed_count}</p>
                <p>跳过：{lastRun.skipped_count}</p>
                <p>忽略：{lastRun.ignored_count}</p>
                {lastRun.error_message ? <p>{lastRun.error_message}</p> : null}
              </div>
            ) : (
              <p className="mt-3 text-sm text-zinc-500 dark:text-zinc-400">
                暂无扫描记录。
              </p>
            )}
          </div>

          {refreshItems.length > 0 ? (
            <div className="mt-5 rounded-md border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/60">
              <p className="text-xs uppercase tracking-[0.18em] text-zinc-500 dark:text-zinc-400">
                最近刷新条目
              </p>
              <ul className="mt-3 space-y-2 text-sm text-zinc-700 dark:text-zinc-300">
                {refreshItems.map((item) => (
                  <li key={`${item.display_path}-${item.session_id ?? "none"}`}>
                    <span className="font-medium text-zinc-900 dark:text-zinc-100">
                      {item.display_path}
                    </span>
                    <span className="ml-2">{item.status}</span>
                    {item.error_message ? <span className="ml-2">{item.error_message}</span> : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
