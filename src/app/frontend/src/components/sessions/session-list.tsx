import Link from "next/link";
import { EmptyState } from "@/components/empty-state";
import { formatDateTime, formatTokens } from "@/lib/format";
import type { SessionSummary, SessionFlag } from "@/lib/api";

function sourceBadge(sourceKind: string) {
  const base = "inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider";
  switch (sourceKind) {
    case "otel_claude_code":
      return (
        <span className={`${base} bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-600/20 dark:bg-indigo-900/30 dark:text-indigo-300`}>
          Claude Code OTel
        </span>
      );
    case "otel_openclaw":
      return (
        <span className={`${base} bg-purple-50 text-purple-700 ring-1 ring-inset ring-purple-600/20 dark:bg-purple-900/30 dark:text-purple-300`}>
          OpenClaw OTel
        </span>
      );
    case "otel":
      return (
        <span className={`${base} bg-purple-50 text-purple-700 ring-1 ring-inset ring-purple-600/20 dark:bg-purple-900/30 dark:text-purple-300`}>
          OTel
        </span>
      );
    case "fixture":
      return (
        <span className={`${base} bg-teal-50 text-teal-700 ring-1 ring-inset ring-teal-600/20 dark:bg-teal-900/30 dark:text-teal-300`}>
          Fixture
        </span>
      );
    default:
      return (
        <span className={`${base} bg-zinc-100 text-zinc-600 ring-1 ring-inset ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400`}>
          JSONL
        </span>
      );
  }
}

interface SessionListProps {
  sessions: SessionSummary[];
}

function statusBadge(status: string | null) {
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
        <span className={`${base} bg-zinc-50 text-zinc-600 ring-1 ring-inset ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400`}>
          {status === "unknown" ? "未知状态" : (status || "未知")}
        </span>
      );
  }
}

const OUTCOME_MAP: Record<string, { label: string; cls: string }> = {
  done:    { label: "已完成", cls: "bg-emerald-50 text-emerald-700 ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300" },
  partial: { label: "部分完成", cls: "bg-yellow-50 text-yellow-700 ring-yellow-600/20 dark:bg-yellow-900/30 dark:text-yellow-300" },
  failed:  { label: "已失败", cls: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300" },
  blocked: { label: "已阻塞", cls: "bg-orange-50 text-orange-700 ring-orange-600/20 dark:bg-orange-900/30 dark:text-orange-300" },
  unclear: { label: "无法判定", cls: "bg-zinc-100 text-zinc-600 ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400" },
};

function outcomeBadge(outcome: string | null | undefined) {
  if (!outcome) return null;
  const def = OUTCOME_MAP[outcome] ?? OUTCOME_MAP.unclear;
  const base = "inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ring-inset";
  return (
    <span className={`${base} ${def.cls}`} title={`置信度: ${outcome}`}>
      {def.label}
    </span>
  );
}

const FLAG_VISIBLE = new Set([
  "high_token_cost", "repeated_tool_failure", "no_progress_signal",
  "high_tool_error_rate", "low_cache_hit",
]);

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
  high_token_cost: "花费偏高",
  low_cache_hit: "缓存复用低",
  high_tool_error_rate: "工具错误偏多",
  repeated_tool_failure: "工具反复失败",
  high_idle_or_blocked_time: "等待/阻塞偏久",
  context_waterline_high: "上下文过重",
  subagent_present: "使用子任务",
  no_progress_signal: "疑似空转",
};

function flagBadge(f: SessionFlag) {
  const style = FLAG_STYLE_BY_CODE[f.code] ?? FLAG_STYLE_BY_SEVERITY[f.severity] ?? FLAG_STYLE_BY_SEVERITY.info;
  const label = FLAG_LABEL[f.code] ?? f.code;
  const title = [f.reason, f.threshold !== undefined ? `阈值: ${f.threshold}` : null].filter(Boolean).join("\n");
  const base = "inline-block rounded-full px-1.5 py-0.5 text-[10px] font-semibold ring-1 ring-inset";
  return (
    <span key={f.code} className={`${base} ${style}`} title={title}>
      {label}
    </span>
  );
}

export function SessionList({ sessions }: SessionListProps) {
  if (sessions.length === 0) {
    return (
      <EmptyState
        title="暂无导入的会话"
        description="请在系统设置中配置日志存放路径以开启全自动监控。"
        className="border-0 py-16"
      />
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-zinc-200 bg-zinc-50/50 dark:bg-zinc-900/20 dark:border-zinc-800">
            <th className="px-4 py-3 text-left font-semibold text-zinc-600 dark:text-zinc-400">会话主题名称</th>
            <th className="px-4 py-3 text-left font-semibold text-zinc-600 dark:text-zinc-400">结果</th>
            <th className="px-4 py-3 text-left font-semibold text-zinc-600 dark:text-zinc-400">运行状态</th>
            <th className="px-4 py-3 text-left font-semibold text-zinc-600 dark:text-zinc-400">开始时间</th>
            <th className="px-4 py-3 text-left font-semibold text-zinc-600 dark:text-zinc-400">结束时间</th>
            <th className="px-4 py-3 text-right font-semibold text-zinc-600 dark:text-zinc-400">总 Token 消耗</th>
            <th className="px-4 py-3 text-center font-semibold text-zinc-600 dark:text-zinc-400">异常标记</th>
          </tr>
        </thead>
        <tbody>
          {sessions.map((s) => {
            const visibleFlags = (s.flags ?? []).filter((f) => FLAG_VISIBLE.has(f.code));
            return (
            <tr
              key={s.id}
              className="border-b border-zinc-100 hover:bg-zinc-50 dark:border-zinc-900 dark:hover:bg-zinc-950 transition-colors"
            >
              <td className="px-4 py-3 align-top">
                <div className="min-w-[18rem] max-w-[30rem]">
                  <Link
                    href={`/sessions/${s.id}`}
                    className="line-clamp-2 text-sm font-semibold text-blue-600 hover:underline dark:text-blue-400"
                    title={s.id}
                  >
                    {s.display_title || "未命名会话"}
                  </Link>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-505 dark:text-zinc-500 font-medium">
                    {sourceBadge(s.source_kind)}
                    <span>·</span>
                    <span className="text-zinc-500">{s.turn_count} 轮对话交互</span>
                  </div>
                </div>
              </td>
              <td className="px-4 py-3 align-top pt-3.5">{outcomeBadge(s.outcome)}</td>
              <td className="px-4 py-3 align-top pt-3.5">{statusBadge(s.status)}</td>
              <td className="px-4 py-3 align-top pt-3.5 text-zinc-500 dark:text-zinc-400 text-xs font-mono">{formatDateTime(s.started_at)}</td>
              <td className="px-4 py-3 align-top pt-3.5 text-zinc-500 dark:text-zinc-400 text-xs font-mono">{formatDateTime(s.ended_at)}</td>
              <td className="px-4 py-3 align-top pt-3.5 text-right tabular-nums font-mono font-bold text-blue-600 dark:text-blue-400">
                {formatTokens(s.total_tokens)}
              </td>
              <td className="px-4 py-3 align-top pt-3">
                <div className="flex flex-wrap gap-1 justify-center">
                  {s.finding_count > 0 ? (
                    <span className="inline-flex items-center rounded-full bg-amber-50 dark:bg-amber-900/30 px-2 py-0.5 text-[10px] font-bold text-amber-700 dark:text-amber-400 ring-1 ring-inset ring-amber-600/10">
                      {s.finding_count}处
                    </span>
                  ) : null}
                  {visibleFlags.map(flagBadge)}
                  {s.finding_count === 0 && visibleFlags.length === 0 && (
                    <span className="text-[10px] text-zinc-400 dark:text-zinc-600">-</span>
                  )}
                </div>
              </td>
            </tr>
          )})}
        </tbody>
      </table>
    </div>
  );
}
