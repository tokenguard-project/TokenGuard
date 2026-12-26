import type { NoProgressCandidate } from "@/lib/api";
import { formatTokens } from "@/lib/format";

interface CandidateWindowPanelProps {
  candidates: NoProgressCandidate[];
}

const EVIDENCE_RANK: Record<string, number> = {
  high: 3,
  medium: 2,
  low: 1,
};

const EVIDENCE_STYLE: Record<string, { label: string; className: string; marker: string }> = {
  high: {
    label: "高可信",
    marker: "高",
    className: "bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-900/30 dark:text-red-300",
  },
  medium: {
    label: "中可信",
    marker: "中",
    className: "bg-amber-50 text-amber-700 ring-amber-600/20 dark:bg-amber-900/30 dark:text-amber-300",
  },
  low: {
    label: "低可信",
    marker: "低",
    className: "bg-blue-50 text-blue-700 ring-blue-600/20 dark:bg-blue-900/30 dark:text-blue-300",
  },
};

const REASON_LABEL: Record<string, string> = {
  high_tokens_without_artifact: "高Token无产出",
  repeated_failed_tool_without_new_hypothesis: "重复工具失败无新假设",
  planning_loop_without_plan_artifact: "规划循环无计划产物",
  long_blocked_or_idle_without_completion: "长时间阻塞/空闲未完成",
  subagent_cost_without_parent_progress: "子Agent无父级进展",
};

function evidenceStyle(level: string) {
  return EVIDENCE_STYLE[level] ?? {
    label: level,
    marker: level.toUpperCase(),
    className: "bg-zinc-100 text-zinc-600 ring-zinc-500/10 dark:bg-zinc-800 dark:text-zinc-400",
  };
}

function formatDuration(ms: number | null | undefined) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "N/A";
  if (ms >= 60_000) return `${(ms / 60_000).toFixed(1)}m`;
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${ms}ms`;
}

function spanRange(candidate: NoProgressCandidate) {
  if (candidate.span_ids.length === 0) return "无 span_ids";
  if (candidate.span_ids.length === 1) return candidate.span_ids[0].slice(0, 12) + "…";
  return `${candidate.span_ids[0].slice(0, 8)}… → ${candidate.span_ids[candidate.span_ids.length - 1].slice(0, 8)}…`;
}

function reasonSummary(candidate: NoProgressCandidate) {
  switch (candidate.reason_code) {
    case "high_tokens_without_artifact":
      return `连续工具调用窗口消耗 ${formatTokens(candidate.total_tokens)} tokens，但缺少明确产物信号。`;
    case "repeated_failed_tool_without_new_hypothesis":
      return `窗口内出现 ${candidate.error_count} 次工具失败，且缺少新的信息获取或假设更新信号。`;
    case "planning_loop_without_plan_artifact":
      return `规划/探索窗口包含 ${candidate.tool_call_count} 次工具调用，但未形成计划或文件产物信号。`;
    case "long_blocked_or_idle_without_completion":
      return `窗口持续 ${formatDuration(candidate.duration_ms)}，存在阻塞/空闲后未完成信号。`;
    case "subagent_cost_without_parent_progress":
      return `子 Agent 窗口消耗 ${formatTokens(candidate.total_tokens)} tokens，父级后续进展信号较弱。`;
    default:
      return `自动召回的无进展候选窗口，消耗 ${formatTokens(candidate.total_tokens)} tokens。`;
  }
}

export function CandidateWindowPanel({ candidates }: CandidateWindowPanelProps) {
  if (candidates.length === 0) {
    return null;
  }

  const sortedCandidates = [...candidates].sort((a, b) => {
    const rankDelta = (EVIDENCE_RANK[b.evidence_level] ?? 0) - (EVIDENCE_RANK[a.evidence_level] ?? 0);
    if (rankDelta !== 0) return rankDelta;
    return b.total_tokens - a.total_tokens;
  });

  return (
    <div className="rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950 shadow-xs">
      <div className="border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-zinc-900 dark:text-zinc-50">疑似空转片段</h3>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              这些片段花了较多 Token，但没有明显任务推进迹象；默认只作为待复核线索，不直接等同于浪费结论。
            </p>
          </div>
          <span className="rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-700 ring-1 ring-inset ring-amber-600/20 dark:bg-amber-900/30 dark:text-amber-300">
            {candidates.length} 个候选窗口
          </span>
        </div>
      </div>

      <div className="space-y-3 p-5">
        {sortedCandidates.map((candidate) => {
          const style = evidenceStyle(candidate.evidence_level);
          const reasonLabel = REASON_LABEL[candidate.reason_code] ?? candidate.reason_code;
          return (
            <article
              key={candidate.candidate_id}
              className="rounded-lg border border-zinc-200 p-4 dark:border-zinc-800"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-bold ring-1 ring-inset ${style.className}`}>
                      <span aria-hidden="true">{style.marker}</span>
                      {style.label}
                    </span>
                    <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-50">{reasonLabel}</h4>
                  </div>
                  <p className="mt-2 text-xs leading-5 text-zinc-600 dark:text-zinc-300">{reasonSummary(candidate)}</p>
                </div>
                <div className="text-right">
                  <div className="font-mono text-sm font-bold text-blue-600 dark:text-blue-400">
                    {formatTokens(candidate.total_tokens)} tokens
                  </div>
                  <div className="mt-1 text-[11px] text-zinc-500 dark:text-zinc-400">
                    等待复核
                  </div>
                </div>
              </div>

              <div className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                  <div className="text-[10px] text-zinc-400">工具调用次数</div>
                  <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.tool_call_count}</div>
                </div>
                <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                  <div className="text-[10px] text-zinc-400">持续时间</div>
                  <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{formatDuration(candidate.duration_ms)}</div>
                </div>
                <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                  <div className="text-[10px] text-zinc-400">失败次数</div>
                  <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.error_count}</div>
                </div>
                <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                  <div className="text-[10px] text-zinc-400">推进信号</div>
                  <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.progress_signal_count}</div>
                </div>
              </div>

              <details className="mt-3">
                <summary className="cursor-pointer text-xs font-semibold text-zinc-500 hover:text-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-200">
                  查看技术证据
                </summary>
                <div className="mt-2 grid gap-2 text-xs sm:grid-cols-2">
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">reason_code</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300">{candidate.reason_code}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">detectability</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300">{candidate.detectability}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">span range</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300" title={candidate.span_ids.join("\n")}>{spanRange(candidate)}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">token attribution</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300">{candidate.token_attribution_method}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">candidate_id</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300">{candidate.candidate_id}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">trace_id</div>
                    <div className="mt-1 break-all font-mono text-zinc-700 dark:text-zinc-300">{candidate.trace_id ?? "N/A"}</div>
                  </div>
                  <div className="rounded-md border border-zinc-200 px-3 py-2 dark:border-zinc-800 sm:col-span-2">
                    <div className="text-[10px] uppercase tracking-wide text-zinc-400">span_ids</div>
                    <div className="mt-1 max-h-24 overflow-y-auto whitespace-pre-wrap break-all font-mono text-zinc-700 dark:text-zinc-300">
                      {candidate.span_ids.join("\n")}
                    </div>
                  </div>
                </div>
              </details>
            </article>
          );
        })}

        <div className="rounded-lg border border-zinc-200 bg-zinc-50 px-4 py-3 text-xs text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900/30 dark:text-zinc-400">
          前端不会把这些线索直接展示为已确认浪费；请优先复核 Token 高、失败多、推进信号少的片段。
        </div>
      </div>
    </div>
  );
}
