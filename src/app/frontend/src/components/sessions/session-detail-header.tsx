import type { SessionDetail } from "@/lib/api";
import { formatDateTime, formatTokens } from "@/lib/format";

interface SessionDetailHeaderProps {
  session: SessionDetail;
}

const OUTCOME_MAP: Record<string, { label: string; cls: string }> = {
  done:    { label: "已完成", cls: "bg-emerald-50 text-emerald-700 ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300" },
  partial: { label: "部分完成", cls: "bg-yellow-50 text-yellow-700 ring-yellow-600/20 dark:bg-yellow-900/30 dark:text-yellow-300" },
  failed:  { label: "已失败", cls: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300" },
  blocked: { label: "已阻塞", cls: "bg-orange-50 text-orange-700 ring-orange-600/20 dark:bg-orange-900/30 dark:text-orange-300" },
  unclear: { label: "无法判定", cls: "bg-zinc-100 text-zinc-600 ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400" },
};

const FLAG_STYLE_BY_CODE: Record<string, string> = {
  repeated_tool_failure: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300",
  high_token_cost: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300",
  high_tool_error_rate: "bg-orange-50 text-orange-700 ring-orange-600/20 dark:bg-orange-900/30 dark:text-orange-300",
  no_progress_signal: "bg-orange-50 text-orange-700 ring-orange-600/20 dark:bg-orange-900/30 dark:text-orange-300",
  low_cache_hit: "bg-blue-50 text-blue-700 ring-blue-600/20 dark:bg-blue-900/30 dark:text-blue-300",
  high_idle_or_blocked_time: "bg-yellow-50 text-yellow-700 ring-yellow-600/20 dark:bg-yellow-900/30 dark:text-yellow-300",
  subagent_present: "bg-cyan-50 text-cyan-700 ring-cyan-600/20 dark:bg-cyan-900/30 dark:text-cyan-300",
  context_waterline_high: "bg-purple-50 text-purple-700 ring-purple-600/20 dark:bg-purple-900/30 dark:text-purple-300",
};

const FLAG_STYLE_BY_SEVERITY: Record<string, string> = {
  critical: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300",
  warning: "bg-amber-50 text-amber-700 ring-amber-600/20 dark:bg-amber-900/30 dark:text-amber-300",
  info: "bg-blue-50 text-blue-700 ring-blue-600/20 dark:bg-blue-900/30 dark:text-blue-300",
};

const FLAG_LABEL: Record<string, string> = {
  high_token_cost: "高Token消耗",
  low_cache_hit: "低缓存命中",
  high_tool_error_rate: "高工具错误率",
  repeated_tool_failure: "重复工具失败",
  high_idle_or_blocked_time: "高空闲/阻塞时间",
  context_waterline_high: "高上下文水位",
  subagent_present: "子Agent",
  no_progress_signal: "无进展信号",
};

export function SessionDetailHeader({ session }: SessionDetailHeaderProps) {
  const flags = session.flags ?? [];

  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-950 shadow-xs">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="max-w-4xl text-lg font-bold text-zinc-900 dark:text-zinc-50" title={session.id}>
              {session.display_title || "未命名会话"}
            </h2>
            {session.outcome ? (
              <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${(OUTCOME_MAP[session.outcome] ?? OUTCOME_MAP.unclear).cls}`}>
                {(OUTCOME_MAP[session.outcome] ?? OUTCOME_MAP.unclear).label}
              </span>
            ) : null}
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-500 dark:text-zinc-400">
            {session.source_label ? (
              <span className="font-mono bg-zinc-100 dark:bg-zinc-800 px-1.5 py-0.5 rounded text-zinc-650 dark:text-zinc-350">
                {session.source_label}
              </span>
            ) : null}
            <span className="text-zinc-300">·</span>
            <span className="font-medium text-zinc-600 dark:text-zinc-400">{session.turn_count} 轮对话交互</span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <StatusBadge status={session.status} />
          <span className="tabular-nums text-blue-600 dark:text-blue-400 font-mono font-bold bg-blue-50/50 dark:bg-blue-900/10 px-2 py-1 rounded">
            {formatTokens(session.total_tokens)}
          </span>
        </div>
      </div>

      {flags.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {flags.map((f) => {
            const style = FLAG_STYLE_BY_CODE[f.code] ?? FLAG_STYLE_BY_SEVERITY[f.severity] ?? FLAG_STYLE_BY_SEVERITY.info;
            const label = FLAG_LABEL[f.code] ?? f.code;
            const title = [f.reason, f.threshold !== undefined ? `阈值: ${f.threshold}` : null].filter(Boolean).join("\n");
            return (
              <span
                key={f.code}
                className={`inline-block rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${style}`}
                title={title}
              >
                {label}
              </span>
            );
          })}
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 text-xs text-zinc-400 dark:text-zinc-500 border-t border-zinc-100 dark:border-zinc-900/50 pt-3">
        <span>开始时间: <span className="font-mono font-medium text-zinc-600 dark:text-zinc-300">{formatDateTime(session.started_at)}</span></span>
        <span>结束时间: <span className="font-mono font-medium text-zinc-600 dark:text-zinc-300">{formatDateTime(session.ended_at)}</span></span>
        {session.source_kind && session.source_kind !== "jsonl_legacy" && (
          <span className="font-semibold text-purple-600 dark:text-purple-400 bg-purple-50 dark:bg-purple-900/20 px-2 py-0.5 rounded">
            数据源: {session.source_kind === "otel" ? "OpenTelemetry" : session.source_kind}
          </span>
        )}
        {session.trace_id && (
          <span className="font-mono text-zinc-500 dark:text-zinc-400" title={session.trace_id}>
            Trace: {session.trace_id.slice(0, 16)}&hellip;
          </span>
        )}
        {session.finding_count > 0 && (
          <span className="font-semibold text-amber-600 dark:text-amber-500 bg-amber-50 dark:bg-amber-900/20 px-2 py-0.5 rounded">
            检测到 {session.finding_count} 处异常隐患
          </span>
        )}
        {session.estimated_saving_tokens > 0 && (
          <span className="font-semibold text-emerald-600 dark:text-emerald-500 bg-emerald-50 dark:bg-emerald-900/20 px-2 py-0.5 rounded">
            预计可节省: {formatTokens(session.estimated_saving_tokens)}
          </span>
        )}
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: string | null }) {
  const base = "inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold";
  switch (status) {
    case "running":
      return (
        <span className={`${base} bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300`}>
          运行中
        </span>
      );
    case "failed":
      return (
        <span className={`${base} bg-red-50 text-red-700 ring-1 ring-inset ring-red-600/20 dark:bg-red-900/30 dark:text-red-300`}>
          已失败
        </span>
      );
    case "completed":
      return (
        <span className={`${base} bg-blue-50 text-blue-700 ring-1 ring-inset ring-blue-600/20 dark:bg-blue-900/30 dark:text-blue-300`}>
          已完成
        </span>
      );
    default:
      return (
        <span className={`${base} bg-zinc-50 text-zinc-650 ring-1 ring-inset ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400`}>
          {status === "unknown" ? "未知" : (status || "未知")}
        </span>
      );
  }
}
