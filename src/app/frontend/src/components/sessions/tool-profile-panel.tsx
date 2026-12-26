import type { ToolProfile } from "@/lib/api";
import { formatTokens } from "@/lib/format";

interface ToolProfilePanelProps {
  profiles: ToolProfile[];
}

function formatPercent(value: number | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return `${Math.round(value * 100)}%`;
}

function formatDuration(ms: number | null | undefined) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) {
    return "N/A";
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(ms >= 10_000 ? 0 : 1)}s`;
  }
  return `${Math.round(ms)}ms`;
}

function isRisky(profile: ToolProfile) {
  return profile.error_rate > 0 || profile.retry_count >= 3 || profile.same_error_repeat_count >= 2;
}

function riskReasons(profile: ToolProfile) {
  const reasons: string[] = [];
  if (profile.error_rate > 0) {
    reasons.push(`错误率 ${formatPercent(profile.error_rate)}`);
  }
  if (profile.retry_count >= 3) {
    reasons.push(`同目标连续重试 ${profile.retry_count} 次`);
  }
  if (profile.same_error_repeat_count >= 2) {
    reasons.push(`同错重复 ${profile.same_error_repeat_count} 次`);
  }
  if ((profile.empty_result_rate ?? 0) > 0) {
    reasons.push(`空输出率 ${formatPercent(profile.empty_result_rate)}`);
  }
  return reasons;
}

const TOOL_CONTENT_CAPTURE_DISABLED_LABEL = "未开启采集工具内容权限";

function emptyResultRateLabel(profile: ToolProfile) {
  if (profile.empty_result_source !== "events_json") {
    return TOOL_CONTENT_CAPTURE_DISABLED_LABEL;
  }
  return formatPercent(profile.empty_result_rate);
}

function emptyResultSourceLabel(source: ToolProfile["empty_result_source"]) {
  if (source === "events_json") {
    return "已采集";
  }
  return TOOL_CONTENT_CAPTURE_DISABLED_LABEL;
}

export function ToolProfilePanel({ profiles }: ToolProfilePanelProps) {
  const sortedProfiles = [...profiles].sort((a, b) => {
    const riskDelta = Number(isRisky(b)) - Number(isRisky(a));
    if (riskDelta !== 0) return riskDelta;
    return b.call_count - a.call_count;
  });
  const riskyProfiles = sortedProfiles.filter(isRisky);

  if (profiles.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-200 bg-white p-8 text-center dark:border-zinc-800 dark:bg-zinc-950">
        <p className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">暂无工具画像数据</p>
        <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
          当前 session 可能不是 OTel 来源，或后端尚未返回 tool_profiles / tools 数据。
        </p>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950 shadow-xs">
      <div className="border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-zinc-900 dark:text-zinc-50">工具健康检查</h3>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              汇总每类工具是否反复失败、重复尝试或返回空结果；这里只提示哪里需要关注，不直接判定浪费。
            </p>
          </div>
          <span className="rounded-full bg-zinc-100 px-2.5 py-1 text-xs font-semibold text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
            {profiles.length} 个工具
          </span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-zinc-200 bg-zinc-50/70 dark:border-zinc-800 dark:bg-zinc-900/40">
              <th className="px-4 py-3 text-left text-xs font-semibold text-zinc-600 dark:text-zinc-400">工具</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">调用</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">错误率</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">重试</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">同错重复</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">平均耗时</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">最大耗时</th>
              <th className="px-4 py-3 text-right text-xs font-semibold text-zinc-600 dark:text-zinc-400">空输出</th>
              <th className="px-4 py-3 text-left text-xs font-semibold text-zinc-600 dark:text-zinc-400">内容采集</th>
            </tr>
          </thead>
          <tbody>
            {sortedProfiles.map((profile) => {
              const risky = isRisky(profile);
              return (
                <tr
                  key={profile.tool_name}
                  className={`border-b border-zinc-100 dark:border-zinc-900 ${
                    risky ? "bg-amber-50/55 dark:bg-amber-950/20" : "hover:bg-zinc-50 dark:hover:bg-zinc-900/30"
                  }`}
                >
                  <td className="px-4 py-3 align-top">
                    <div className="font-mono text-xs font-bold text-zinc-800 dark:text-zinc-100">{profile.tool_name}</div>
                    {risky ? (
                      <div className="mt-1 text-[11px] font-medium text-amber-700 dark:text-amber-300">
                        需关注
                      </div>
                    ) : null}
                  </td>
                  <td className="px-4 py-3 text-right align-top font-mono text-xs text-zinc-700 dark:text-zinc-300">
                    {formatTokens(profile.call_count)}
                  </td>
                  <td className={`px-4 py-3 text-right align-top font-mono text-xs font-semibold ${profile.error_rate > 0 ? "text-red-600 dark:text-red-400" : "text-zinc-600 dark:text-zinc-400"}`}>
                    {formatPercent(profile.error_rate)}
                  </td>
                  <td className={`px-4 py-3 text-right align-top font-mono text-xs font-semibold ${profile.retry_count >= 3 ? "text-orange-600 dark:text-orange-400" : "text-zinc-600 dark:text-zinc-400"}`}>
                    {profile.retry_count}
                  </td>
                  <td className={`px-4 py-3 text-right align-top font-mono text-xs font-semibold ${profile.same_error_repeat_count >= 2 ? "text-orange-600 dark:text-orange-400" : "text-zinc-600 dark:text-zinc-400"}`}>
                    {profile.same_error_repeat_count}
                  </td>
                  <td className="px-4 py-3 text-right align-top font-mono text-xs text-zinc-600 dark:text-zinc-400">
                    {formatDuration(profile.avg_duration_ms)}
                  </td>
                  <td className="px-4 py-3 text-right align-top font-mono text-xs text-zinc-600 dark:text-zinc-400">
                    {formatDuration(profile.max_duration_ms)}
                  </td>
                  <td className={`px-4 py-3 text-right align-top font-mono text-xs ${profile.empty_result_source === "events_json" ? "text-zinc-600 dark:text-zinc-400" : "text-zinc-400 dark:text-zinc-500"}`}>
                    {emptyResultRateLabel(profile)}
                  </td>
                  <td className="px-4 py-3 align-top">
                    <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ring-inset ${
                      profile.empty_result_source === "events_json"
                        ? "bg-emerald-50 text-emerald-700 ring-emerald-600/20 dark:bg-emerald-900/30 dark:text-emerald-300"
                        : "bg-zinc-100 text-zinc-500 ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400"
                    }`}>
                      <span title={profile.empty_result_source ?? undefined}>{emptyResultSourceLabel(profile.empty_result_source)}</span>
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {riskyProfiles.length > 0 ? (
        <div className="space-y-2 border-t border-zinc-200 bg-amber-50/40 px-5 py-4 dark:border-zinc-800 dark:bg-amber-950/10">
          {riskyProfiles.map((profile) => (
            <div key={profile.tool_name} className="text-xs text-amber-800 dark:text-amber-200">
              <span className="font-mono font-bold">{profile.tool_name}</span>
              <span className="mx-1">:</span>
              <span>{riskReasons(profile).join(" + ")}</span>
              <span className="ml-1 text-amber-700/80 dark:text-amber-300/80">可能提示无效重试、工具参数问题或环境问题。</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
