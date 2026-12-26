"use client";

import { useState } from "react";
import type { FindingSummary } from "@/lib/api";
import { formatTokens } from "@/lib/format";
import { cn } from "@/lib/utils";
import { AlertTriangle, AlertCircle, Info, ChevronRight, ChevronDown, Cpu, FileText } from "lucide-react";

interface FindingsListProps {
  findings: FindingSummary[];
}

const severityConfig: Record<string, { icon: typeof AlertTriangle; badgeColor: string; textColor: string; cardBorder: string }> = {
  high: { icon: AlertTriangle, badgeColor: "bg-red-50 text-red-700 border-red-200 dark:bg-red-950/40 dark:text-red-300 dark:border-red-900/60", textColor: "text-red-650 dark:text-red-400", cardBorder: "border-l-4 border-l-red-500" },
  medium: { icon: AlertCircle, badgeColor: "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/40 dark:text-amber-300 dark:border-amber-900/60", textColor: "text-amber-600 dark:text-amber-400", cardBorder: "border-l-4 border-l-amber-500" },
  low: { icon: Info, badgeColor: "bg-zinc-50 text-zinc-600 border-zinc-200 dark:bg-zinc-900/40 dark:text-zinc-300 dark:border-zinc-805", textColor: "text-zinc-500 dark:text-zinc-400", cardBorder: "border-l-4 border-l-zinc-300" },
};

const riskLabels: Record<string, string> = {
  high: "高风险 (High)",
  medium: "中风险 (Medium)",
  low: "低风险 (Low)",
};

const typeLabels: Record<string, string> = {
  repetition_read: "重复读取",
  shell_loop: "Shell 循环",
  blind_retry: "盲目重试",
  verification_gap: "验证缺口",
  deadend_call: "死胡同调用",
};

export function FindingsList({ findings }: FindingsListProps) {
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());

  const toggleEvidence = (id: string) => {
    const next = new Set(expandedIds);
    if (next.has(id)) {
      next.delete(id);
    } else {
      next.add(id);
    }
    setExpandedIds(next);
  };

  if (findings.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-zinc-300 bg-zinc-50/50 px-4 py-8 text-center dark:border-zinc-700 dark:bg-zinc-900/20">
        <p className="text-sm font-medium text-zinc-500 dark:text-zinc-400">
          🎉 本会话未发现任何明显的浪费或低效模式。
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {findings.map((f) => {
        const config = severityConfig[f.severity] || severityConfig.low;
        const Icon = config.icon;
        const isExpanded = expandedIds.has(f.id);

        return (
          <div
            key={f.id}
            className={cn(
              "rounded-xl border border-zinc-200 bg-white p-4 shadow-sm transition-all hover:shadow-md dark:border-zinc-800 dark:bg-zinc-950",
              config.cardBorder
            )}
          >
            {/* Header row */}
            <div className="flex flex-wrap items-center gap-2">
              <Icon className={cn("h-4 w-4 flex-shrink-0", config.textColor)} />
              <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100 flex-1 truncate min-w-[150px]">
                {f.title || typeLabels[f.finding_type] || f.finding_type}
              </h4>
              <span className="flex-shrink-0 text-sm font-bold tabular-nums text-blue-600 dark:text-blue-400">
                约浪费了 ~{formatTokens(f.wasted_tokens_estimate)} tokens
              </span>
            </div>

            {/* Sub-header tags */}
            <div className="flex flex-wrap items-center gap-2 mt-2">
              <span className={cn("inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold", config.badgeColor)}>
                事件类别: {typeLabels[f.finding_type] || f.finding_type}
              </span>
              <span className={cn(
                "inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold",
                f.risk_level === "high" ? "bg-red-50 text-red-700 border-red-200 dark:bg-red-950/40" : 
                f.risk_level === "medium" ? "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/40" : 
                "bg-zinc-50 text-zinc-600 border-zinc-200 dark:bg-zinc-900/40"
              )}>
                风险特征: {riskLabels[f.risk_level] || f.risk_level}
              </span>
              {f.rule_version && (
                <span className="inline-block rounded-full bg-blue-50 text-blue-700 border border-blue-100 px-2 py-0.5 text-[10px] font-semibold dark:bg-blue-950/40 dark:text-blue-300 dark:border-blue-900">
                  规则版本: {f.rule_version}
                </span>
              )}
            </div>

            {/* Description */}
            {f.description && (
              <p className="mt-2.5 text-xs text-zinc-600 dark:text-zinc-350 leading-relaxed font-medium bg-zinc-50/50 p-2.5 rounded-lg border border-zinc-100 dark:bg-zinc-900/20 dark:border-zinc-800">
                {f.description}
              </p>
            )}

            {/* Sequence label or pattern */}
            {f.sequence_label && (
              <div className="mt-2 flex items-start gap-1.5 text-xs text-zinc-500 font-mono bg-zinc-50/30 p-2 rounded-lg border border-zinc-100 dark:bg-zinc-900/10 dark:border-zinc-800 pointer-events-none">
                <FileText className="h-3.5 w-3.5 mt-0.5 text-zinc-400 flex-shrink-0" />
                <span className="break-all">{f.sequence_label}</span>
              </div>
            )}

            {/* Footer with Confidence and Expand Evidence button */}
            <div className="flex flex-wrap items-center justify-between gap-3 mt-3 pt-2.5 border-t border-zinc-100 dark:border-zinc-800">
              {/* Confidence progress meter */}
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-bold text-zinc-400 dark:text-zinc-500">检测置信度:</span>
                <div className="w-20 h-1.5 rounded-full bg-zinc-100 dark:bg-zinc-800 overflow-hidden">
                  <div
                    className={cn(
                      "h-full rounded-full transition-all",
                      f.confidence >= 0.8 ? "bg-emerald-500" : f.confidence >= 0.5 ? "bg-amber-500" : "bg-zinc-400"
                    )}
                    style={{ width: `${Math.min(Math.max((f.confidence || 0) * 100, 0), 100)}%` }}
                  />
                </div>
                <span className="text-[11px] font-bold text-zinc-700 dark:text-zinc-300 tabular-nums">
                  {Math.round((f.confidence || 0) * 100)}%
                </span>
              </div>

              {/* Collapsible toggle */}
              {f.evidence && (
                <button
                  type="button"
                  onClick={() => toggleEvidence(f.id)}
                  className="flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1 text-xs font-semibold text-zinc-550 hover:bg-zinc-50 hover:text-zinc-800 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-400 dark:hover:bg-zinc-900"
                >
                  <span>{isExpanded ? "收起排查证据" : "查看排查证据"}</span>
                  {isExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                </button>
              )}
            </div>

            {/* Collapsed json section */}
            {isExpanded && f.evidence && (
              <div className="mt-3.5 overflow-hidden rounded-lg border border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900/60 shadow-inner">
                <div className="flex items-center gap-2 bg-zinc-100/75 dark:bg-zinc-900 dark:border-b dark:border-zinc-800 px-3 py-1.5 text-[10px] font-bold text-zinc-500">
                  <Cpu className="h-3.5 w-3.5 text-zinc-400" />
                  <span>排查规则关联证据 JSON-Evidence-Record</span>
                </div>
                <div className="p-3 max-h-60 overflow-y-auto text-xs font-mono">
                  <pre className="text-zinc-700 dark:text-zinc-300 overflow-x-auto whitespace-pre-wrap text-[11px]">
                    {JSON.stringify(f.evidence, null, 2)}
                  </pre>
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
