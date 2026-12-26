"use client";

import { useEffect, useEffectEvent, useState } from "react";
import Link from "next/link";
import { api, type SessionSummary, type FindingSummary, type NoProgressCandidate } from "@/lib/api";
import { formatTokens } from "@/lib/format";
import { cn } from "@/lib/utils";
import {
  AlertTriangle,
  AlertCircle,
  Info,
  Search,
  ChevronRight,
  ChevronDown,
  Cpu,
  FileText,
  RefreshCw,
  FolderKanban,
  TrendingDown
} from "lucide-react";

interface FindingWithSession extends FindingSummary {
  sessionTitle: string;
}

interface CandidateWithSession extends NoProgressCandidate {
  sessionTitle: string;
}

const severityConfig: Record<string, { label: string; icon: typeof AlertTriangle; badgeColor: string; textColor: string; cardBorder: string }> = {
  high: { label: "高危", icon: AlertTriangle, badgeColor: "bg-red-50 text-red-700 border-red-200 dark:bg-red-950/40 dark:text-red-300 dark:border-red-900/60", textColor: "text-red-650 dark:text-red-400", cardBorder: "border-l-4 border-l-red-500" },
  medium: { label: "中度", icon: AlertCircle, badgeColor: "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/40 dark:text-amber-300 dark:border-amber-900/60", textColor: "text-amber-600 dark:text-amber-400", cardBorder: "border-l-4 border-l-amber-500" },
  low: { label: "低微", icon: Info, badgeColor: "bg-zinc-50 text-zinc-600 border-zinc-200 dark:bg-zinc-900/40 dark:text-zinc-300 dark:border-zinc-800", textColor: "text-zinc-500 dark:text-zinc-400", cardBorder: "border-l-4 border-l-zinc-300" },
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

const candidateReasonLabels: Record<string, string> = {
  high_tokens_without_artifact: "高Token无产出",
  repeated_failed_tool_without_new_hypothesis: "重复工具失败无新假设",
  planning_loop_without_plan_artifact: "规划循环无计划产物",
  long_blocked_or_idle_without_completion: "长时间阻塞/空闲未完成",
  subagent_cost_without_parent_progress: "子Agent无父级进展",
};

export default function FindingsDashboardPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [allFindings, setAllFindings] = useState<FindingWithSession[]>([]);
  const [allCandidates, setAllCandidates] = useState<CandidateWithSession[]>([]);
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());

  // Filters State
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedType, setSelectedType] = useState<string>("all");
  const [selectedSeverity, setSelectedSeverity] = useState<string>("all");
  const [selectedSessionId, setSelectedSessionId] = useState<string>("all");

  const loadAllData = useEffectEvent(async () => {
    try {
      setLoading(true);
      setError(null);
      
      // Load recent 30 sessions
      const recentSessions = await api.sessions.list(30, 0);
      setSessions(recentSessions.items);

      // Concurrently load findings and v2 candidate windows for each active session
      const sessionDiagnosticsPromises = recentSessions.items.map(async (sess) => {
        try {
          const [findingsRes, candidatesRes] = await Promise.all([
            api.sessions.findings(sess.id, undefined, 100, 0),
            api.sessions.candidates(sess.id).catch(() => []),
          ]);
          return {
            findings: findingsRes.items.map(f => ({
              ...f,
              sessionTitle: sess.display_title || `会话 ${f.session_id.slice(0, 8)}...`
            })),
            candidates: candidatesRes.map(c => ({
              ...c,
              sessionTitle: sess.display_title || `会话 ${c.session_id.slice(0, 8)}...`,
            })),
          };
        } catch (err) {
          console.error(`Failed to load diagnostics for session ${sess.id}`, err);
          return { findings: [], candidates: [] };
        }
      });

      const results = await Promise.all(sessionDiagnosticsPromises);
      const combined = results.flatMap((result) => result.findings);
      const combinedCandidates = results.flatMap((result) => result.candidates);
      
      // Sort combined findings by severity (high -> medium -> low) and then by wasted estimate descending
      combined.sort((a, b) => {
        const priority: Record<string, number> = { high: 3, medium: 2, low: 1 };
        const sevDiff = (priority[b.severity] || 0) - (priority[a.severity] || 0);
        if (sevDiff !== 0) return sevDiff;
        return (b.wasted_tokens_estimate || 0) - (a.wasted_tokens_estimate || 0);
      });

      setAllFindings(combined);
      setAllCandidates(combinedCandidates);
      setLoading(false);
    } catch (err) {
      console.error("Failed to load global findings dashboard data:", err);
      setError(err instanceof Error ? err.message : "无法加载浪费诊断全局数据");
      setLoading(false);
    }
  });

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial state is already loading; setState calls are no-ops on mount
    void loadAllData();
  }, []);

  const toggleEvidence = (id: string) => {
    const next = new Set(expandedIds);
    if (next.has(id)) {
      next.delete(id);
    } else {
      next.add(id);
    }
    setExpandedIds(next);
  };

  // Filter & Search Logic
  const filteredFindings = allFindings.filter((f) => {
    const matchesSearch = 
      f.title?.toLowerCase().includes(searchQuery.toLowerCase()) ||
      f.description?.toLowerCase().includes(searchQuery.toLowerCase()) ||
      f.sessionTitle.toLowerCase().includes(searchQuery.toLowerCase());
    
    const matchesType = selectedType === "all" || f.finding_type === selectedType;
    const matchesSeverity = selectedSeverity === "all" || f.severity === selectedSeverity;
    const matchesSession = selectedSessionId === "all" || f.session_id === selectedSessionId;

    return matchesSearch && matchesType && matchesSeverity && matchesSession;
  });

  const filteredCandidates = allCandidates.filter((c) => {
    const reasonLabel = candidateReasonLabels[c.reason_code] || c.reason_code;
    const matchesSearch =
      reasonLabel.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.reason_code.toLowerCase().includes(searchQuery.toLowerCase()) ||
      c.sessionTitle.toLowerCase().includes(searchQuery.toLowerCase());
    const matchesType = selectedType === "all" || c.reason_code === selectedType;
    const matchesSeverity = selectedSeverity === "all" || c.evidence_level === selectedSeverity;
    const matchesSession = selectedSessionId === "all" || c.session_id === selectedSessionId;
    return matchesSearch && matchesType && matchesSeverity && matchesSession;
  });

  // Calculate high-level aggregated metrics
  const totalWastedTokens = filteredFindings.reduce((sum, f) => sum + (f.wasted_tokens_estimate || 0), 0);
  const totalCandidateTokens = filteredCandidates.reduce((sum, c) => sum + c.total_tokens, 0);
  const typeTotal = filteredFindings.length + filteredCandidates.length;
  const diagnosisTypeCounts = [
    ...Object.entries(candidateReasonLabels).map(([key, label]) => ({
      key,
      label,
      count: filteredCandidates.filter((candidate) => candidate.reason_code === key).length,
    })),
    ...Object.entries(typeLabels).map(([key, label]) => ({
      key,
      label,
      count: filteredFindings.filter((finding) => finding.finding_type === key).length,
    })),
  ].sort((a, b) => b.count - a.count);
  const leadingType = diagnosisTypeCounts.find((item) => item.count > 0) ?? diagnosisTypeCounts[0];
  const repeatedToolFailures = filteredCandidates.filter((candidate) => candidate.reason_code === "repeated_failed_tool_without_new_hypothesis").length;
  const highTokenNoOutput = filteredCandidates.filter((candidate) => candidate.reason_code === "high_tokens_without_artifact").length;
  const planningLoops = filteredCandidates.filter((candidate) => candidate.reason_code === "planning_loop_without_plan_artifact").length;

  return (
    <div className="space-y-6">
      {/* Header section */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50 flex items-center gap-2">
            <TrendingDown className="h-6 w-6 text-red-500" />
            <span>全局浪费诊断中心</span>
          </h2>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
            聚合分析所有已导入的会话，智能匹配低效指令与冗余模式，精确折算损失 Token。
          </p>
        </div>
        <button
          // eslint-disable-next-line react-hooks/rules-of-hooks -- useEffectEvent used as event handler
          onClick={() => { loadAllData(); }}
          disabled={loading}
          className="flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-semibold text-zinc-650 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 dark:hover:bg-zinc-900 transition-all shadow-sm"
        >
          <RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} />
          <span>刷新数据</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300">
          加载诊断报告发生错误: {error}
        </div>
      )}

      {/* Aggregate metrics grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-sm transition-all hover:border-blue-500/30 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold tracking-wider text-zinc-450 dark:text-zinc-500">总诊断耗损 Token</span>
            <span className="rounded-full bg-blue-50 px-2 py-0.5 text-[10px] font-bold text-blue-600 dark:bg-blue-950/40">全局统计</span>
          </div>
          <p className="mt-3 text-2xl font-extrabold tracking-tight text-blue-600 tabular-nums dark:text-blue-400">
            {formatTokens(totalWastedTokens || totalCandidateTokens)}
          </p>
          <p className="mt-1 text-xs font-bold text-zinc-400 dark:text-zinc-500">
            覆盖 {typeTotal} 个浪费诊断项
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-sm transition-all hover:border-violet-500/30 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold tracking-wider text-zinc-450 dark:text-zinc-500">主要浪费类型</span>
            <span className="rounded-full bg-violet-50 px-2 py-0.5 text-[10px] font-bold text-violet-600 dark:bg-violet-950/40">类型统计</span>
          </div>
          <p className="mt-3 truncate text-2xl font-extrabold tracking-tight text-violet-600 dark:text-violet-400">
            {leadingType?.label ?? "暂无类型"}
          </p>
          <p className="mt-1 text-xs font-bold text-zinc-400 dark:text-zinc-500">
            当前筛选下 {leadingType?.count ?? 0} 个
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-sm transition-all hover:border-amber-500/30 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold tracking-wider text-zinc-450 dark:text-zinc-500">空转候选类型</span>
            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-bold text-amber-600 dark:bg-amber-950/40">候选召回</span>
          </div>
          <p className="mt-3 text-2xl font-extrabold tracking-tight text-amber-600 tabular-nums dark:text-amber-400">
            {filteredCandidates.length} <span className="text-xs font-semibold text-zinc-450 dark:text-zinc-500">个</span>
          </p>
          <p className="mt-1 truncate text-xs font-bold text-zinc-400 dark:text-zinc-500">
            规划循环 {planningLoops} · 高Token无产出 {highTokenNoOutput} · 工具失败 {repeatedToolFailures}
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-sm transition-all hover:border-emerald-500/30 dark:border-zinc-800 dark:bg-zinc-950">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold tracking-wider text-zinc-450 dark:text-zinc-500">已确认发现类型</span>
            <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-bold text-emerald-600 dark:bg-emerald-950/40">规则命中</span>
          </div>
          <p className="mt-3 text-2xl font-extrabold tracking-tight text-emerald-600 tabular-nums dark:text-emerald-400">
            {filteredFindings.length} <span className="text-xs font-semibold text-zinc-450 dark:text-zinc-500">个</span>
          </p>
          <p className="mt-1 text-xs font-bold text-zinc-400 dark:text-zinc-500">
            覆盖 {new Set(filteredFindings.map((finding) => finding.finding_type)).size} 种规则类型
          </p>
        </div>
      </div>

      {/* Interactive Filters Panel */}
      <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
          {/* Quick search */}
          <div className="relative flex-1">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-zinc-400 pointer-events-none" />
            <input
              type="text"
              placeholder="搜索诊断项、描述或会话标题..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full rounded-lg border border-zinc-200 bg-zinc-50 py-2 pl-9 pr-4 text-sm font-medium outline-none transition-all focus:border-blue-500 focus:bg-white dark:border-zinc-800 dark:bg-zinc-900/60 dark:text-zinc-200 dark:focus:bg-zinc-950"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Diagnostic type filter */}
            <select
              value={selectedType}
              onChange={(e) => setSelectedType(e.target.value)}
              className="rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs font-semibold text-zinc-650 shadow-sm outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300"
            >
              <option value="all">所有诊断类型</option>
              <optgroup label="空转候选类型">
                {Object.entries(candidateReasonLabels).map(([key, label]) => (
                  <option key={key} value={key}>{label}</option>
                ))}
              </optgroup>
              <optgroup label="已确认规则类型">
                {Object.entries(typeLabels).map(([key, label]) => (
                  <option key={key} value={key}>{label}</option>
                ))}
              </optgroup>
            </select>

            {/* Severity / evidence filter */}
            <select
              value={selectedSeverity}
              onChange={(e) => setSelectedSeverity(e.target.value)}
              className="rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs font-semibold text-zinc-650 shadow-sm outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300"
            >
              <option value="all">所有证据等级</option>
              <option value="high">高证据 / 高严重度</option>
              <option value="medium">中证据 / 中严重度</option>
              <option value="low">低证据 / 低严重度</option>
            </select>

            {/* Session scope filter */}
            <select
              value={selectedSessionId}
              onChange={(e) => setSelectedSessionId(e.target.value)}
              className="max-w-[200px] truncate rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs font-semibold text-zinc-650 shadow-sm outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300"
            >
              <option value="all">📂 所有活跃会话</option>
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>{s.display_title || s.id}</option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Main List */}
      {loading ? (
        <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white p-8">
          <div className="flex flex-col items-center justify-center space-y-4">
            <RefreshCw className="h-8 w-8 animate-spin text-blue-500" />
            <p className="text-sm font-semibold text-zinc-500 dark:text-zinc-400 animate-pulse">
              多维度扫描库中所有会话浪费数据中，请稍候...
            </p>
          </div>
        </div>
      ) : filteredFindings.length === 0 && filteredCandidates.length === 0 ? (
        <div className="rounded-xl border border-dashed border-zinc-300 bg-zinc-50/50 px-4 py-12 text-center dark:border-zinc-700 dark:bg-zinc-900/20">
          <p className="text-sm font-semibold text-zinc-500 dark:text-zinc-400">
            没有匹配到符合筛选条件的浪费诊断项。
          </p>
          <button
            onClick={() => {
              setSearchQuery("");
              setSelectedType("all");
              setSelectedSeverity("all");
              setSelectedSessionId("all");
            }}
            className="mt-3.5 inline-flex items-center gap-1 text-xs font-bold text-blue-600 hover:underline dark:text-blue-400"
          >
            重置所有过滤条件
          </button>
        </div>
      ) : filteredFindings.length === 0 ? (
        <div className="space-y-4">
          <div className="flex items-center justify-between px-1">
            <span className="text-xs font-bold uppercase tracking-widest text-zinc-400 dark:text-zinc-500">
              待复核疑似空转片段 ({filteredCandidates.length} 项符合)
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-1">
            {filteredCandidates.map((candidate) => {
              const reasonLabel = candidateReasonLabels[candidate.reason_code] || candidate.reason_code;
              return (
                <article
                  key={candidate.candidate_id}
                  className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm transition-all hover:shadow-md dark:border-zinc-800 dark:bg-zinc-950"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-2.5 dark:border-zinc-900">
                    <div className="flex items-center gap-2 text-xs">
                      <FolderKanban className="h-3.5 w-3.5 text-zinc-450 dark:text-zinc-500" />
                      <span className="font-bold text-zinc-500 dark:text-zinc-450">关联会话:</span>
                      <Link
                        href={`/sessions/${candidate.session_id}`}
                        className="max-w-[260px] truncate font-bold text-blue-600 hover:text-blue-500 hover:underline dark:text-blue-400"
                      >
                        {candidate.sessionTitle}
                      </Link>
                    </div>
                    <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10px] font-bold text-amber-700 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-300">
                      等待复核
                    </span>
                  </div>

                  <div className="mt-3 flex flex-wrap items-start gap-3">
                    <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-500" />
                    <div className="min-w-[200px] flex-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100">
                          {reasonLabel}
                        </h4>
                        <span className="text-sm font-extrabold tabular-nums text-blue-600 dark:text-blue-400">
                          {formatTokens(candidate.total_tokens)} tokens
                        </span>
                      </div>
                      <p className="mt-2 text-xs font-medium leading-relaxed text-zinc-600 dark:text-zinc-350">
                        这是 OTel span 中召回的候选窗口，不等同于已确认浪费；请结合任务目标、最终产物和上下文复核。
                      </p>
                      <div className="mt-3 grid gap-2 text-xs sm:grid-cols-4">
                        <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                          <div className="text-[10px] text-zinc-400">工具调用</div>
                          <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.tool_call_count}</div>
                        </div>
                        <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                          <div className="text-[10px] text-zinc-400">失败次数</div>
                          <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.error_count}</div>
                        </div>
                        <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                          <div className="text-[10px] text-zinc-400">推进信号</div>
                          <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.progress_signal_count}</div>
                        </div>
                        <div className="rounded-md bg-zinc-50 px-3 py-2 dark:bg-zinc-900/50">
                          <div className="text-[10px] text-zinc-400">证据级别</div>
                          <div className="mt-1 font-mono text-zinc-700 dark:text-zinc-300">{candidate.evidence_level}</div>
                        </div>
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="flex items-center justify-between px-1">
            <span className="text-xs font-bold text-zinc-400 dark:text-zinc-500 uppercase tracking-widest">
              发现明细列表 ({filteredFindings.length} 项符合)
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-1">
            {filteredFindings.map((f) => {
              const config = severityConfig[f.severity] || severityConfig.low;
              const Icon = config.icon;
              const isExpanded = expandedIds.has(f.id);

              return (
                <div
                  key={f.id}
                  className={cn(
                    "rounded-xl border border-zinc-200 bg-white p-4 shadow-sm hover:shadow-md transition-all dark:border-zinc-800 dark:bg-zinc-950",
                    config.cardBorder
                  )}
                >
                  {/* Top Header Row with Session metadata and badge */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-2.5 mb-3 dark:border-zinc-900">
                    <div className="flex items-center gap-2 text-xs">
                      <FolderKanban className="h-3.5 w-3.5 text-zinc-450 dark:text-zinc-500" />
                      <span className="font-bold text-zinc-500 dark:text-zinc-450">关联会话:</span>
                      <Link 
                        href={`/sessions/${f.session_id}`}
                        className="font-bold text-blue-600 hover:underline hover:text-blue-500 dark:text-blue-400 truncate max-w-[250px]"
                      >
                        {f.sessionTitle}
                      </Link>
                    </div>

                    <span className={cn(
                      "rounded px-2 py-0.5 text-[10px] font-bold border",
                      config.badgeColor
                    )}>
                      {config.label}严重度
                    </span>
                  </div>

                  {/* Body row */}
                  <div className="flex flex-wrap items-start gap-3">
                    <Icon className={cn("h-5 w-5 mt-0.5 flex-shrink-0", config.textColor)} />
                    <div className="flex-1 min-w-[200px]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100">
                          {f.title || typeLabels[f.finding_type] || f.finding_type}
                        </h4>
                        <span className="text-sm font-extrabold tabular-nums text-blue-600 dark:text-blue-400">
                          ~{formatTokens(f.wasted_tokens_estimate)} tokens
                        </span>
                      </div>

                      {/* Tags row */}
                      <div className="flex flex-wrap items-center gap-2 mt-2">
                        <span className={cn(
                          "inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold",
                          config.badgeColor
                        )}>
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
                        <p className="mt-3 text-xs text-zinc-600 dark:text-zinc-350 leading-relaxed font-medium bg-zinc-50/50 p-2.5 rounded-lg border border-zinc-100 dark:bg-zinc-900/20 dark:border-zinc-800">
                          {f.description}
                        </p>
                      )}

                      {/* Sequence label */}
                      {f.sequence_label && (
                        <div className="mt-2 flex items-start gap-1.5 text-xs text-zinc-500 font-mono bg-zinc-50/30 p-2 rounded-lg border border-zinc-100 dark:bg-zinc-900/10 dark:border-zinc-800">
                          <FileText className="h-3.5 w-3.5 mt-0.5 text-zinc-400 flex-shrink-0" />
                          <span className="break-all">{f.sequence_label}</span>
                        </div>
                      )}

                      {/* Footer with Confidence and toggle */}
                      <div className="flex flex-wrap items-center justify-between gap-3 mt-4 pt-2.5 border-t border-zinc-100 dark:border-zinc-800">
                        {/* Confidence Meter */}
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

                        {/* Toggle button */}
                        {f.evidence && (
                          <button
                            type="button"
                            onClick={() => toggleEvidence(f.id)}
                            className="flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1 text-xs font-semibold text-zinc-500 hover:bg-zinc-50 hover:text-zinc-800 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-400 dark:hover:bg-zinc-900"
                          >
                            <span>{isExpanded ? "收起排查证据" : "查看排查证据"}</span>
                            {isExpanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                          </button>
                        )}
                      </div>

                      {/* Expanded evidence */}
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
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
