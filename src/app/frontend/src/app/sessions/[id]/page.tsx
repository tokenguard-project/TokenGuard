"use client";

import { useEffect, useEffectEvent, useRef, useState } from "react";
import { useParams } from "next/navigation";
import { api, type SessionDetail, type TreeNode, type FindingSummary, type TaskFlow, type ToolProfile, type ContextComposition, type NoProgressCandidate } from "@/lib/api";
import { SessionDetailHeader } from "@/components/sessions/session-detail-header";
import { TokenBreakdown } from "@/components/sessions/token-breakdown";
import { TokenTree } from "@/components/sessions/token-tree";
import { ToolProfilePanel } from "@/components/sessions/tool-profile-panel";
import { ContextCompositionPanel } from "@/components/sessions/context-composition-panel";
import { CandidateWindowPanel } from "@/components/sessions/candidate-window-panel";
import { useVisibilityPolling } from "@/lib/use-visibility-polling";

type LoadState =
  | { tag: "loading" }
  | { tag: "not_found" }
  | { tag: "error"; message: string }
  | { tag: "ready"; detail: SessionDetail; tree: TreeNode; findings: FindingSummary[]; taskFlow: TaskFlow | null; toolProfiles: ToolProfile[]; contextComposition: ContextComposition | null; candidates: NoProgressCandidate[] };

const DETAIL_POLL_INTERVAL_MS = 15_000;

type TabId = "overview" | "tree" | "tools" | "context" | "candidates" | "taskflow";

const TAB_DEFS: { id: TabId; label: string; available: boolean }[] = [
  { id: "overview", label: "概览", available: true },
  { id: "tree", label: "消耗路径", available: true },
  { id: "tools", label: "工具健康检查", available: true },
  { id: "context", label: "上下文来源", available: true },
  { id: "candidates", label: "疑似空转片段", available: true },
];

export default function SessionDetailPage() {
  const params = useParams();
  const id = params.id as string;
  const [state, setState] = useState<LoadState>({ tag: "loading" });
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const mountedRef = useRef(true);

  // 追踪当前由流程图点击或树点击选中的节点 (高亮与交互)
  const [selectedTreeElementId, setSelectedElementId] = useState<string | null>(null);
  const [taskFlowLoading, setTaskFlowLoading] = useState(false);

  const loadSession = useEffectEvent(async (mode: "initial" | "poll") => {
    try {
      if (mode === "initial") {
        setTaskFlowLoading(true);
      }
      const findingsResult = await api.sessions.findings(id);
      const [detail, tree] = await Promise.all([
        api.sessions.get(id),
        api.sessions.tree(id),
      ]);

      let taskFlow: TaskFlow | null = null;
      try {
        taskFlow = await api.sessions.taskflow(id);
      } catch (e) {
        console.error("Failed to load taskflow for session", id, e);
      }

      let toolProfiles = detail.tool_profiles ?? [];
      if (toolProfiles.length === 0) {
        try {
          toolProfiles = await api.sessions.tools(id);
        } catch (e) {
          console.error("Failed to load tool profiles for session", id, e);
        }
      }

      let contextComposition = detail.context_composition ?? null;
      if (!contextComposition) {
        try {
          contextComposition = await api.sessions.context(id);
        } catch (e) {
          console.error("Failed to load context composition for session", id, e);
        }
      }

      let candidates: NoProgressCandidate[] = [];
      try {
        candidates = await api.sessions.candidates(id);
      } catch (e) {
        console.error("Failed to load no-progress candidates for session", id, e);
      }

      if (!mountedRef.current) {
        return;
      }
      setRefreshError(null);
      setState({
        tag: "ready",
        detail,
        tree,
        findings: findingsResult.items,
        taskFlow,
        toolProfiles,
        contextComposition,
        candidates,
      });
      setTaskFlowLoading(false);
    } catch (err) {
      if (!mountedRef.current) {
        return;
      }
      setTaskFlowLoading(false);
      if (err instanceof Error) {
        const msg = err.message.toLowerCase();
        if (msg.includes("not found") || msg.includes("session_not_found") || msg.includes("404")) {
          setState({ tag: "not_found" });
          return;
        }
      }

      const message = err instanceof Error ? err.message : "Failed to load session";
      if (mode === "poll" && state.tag === "ready") {
        setRefreshError(message);
        return;
      }
      setState({ tag: "error", message });
    }
  });

  useEffect(() => {
    mountedRef.current = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loadSession is async; setState calls fire after the first await
    void loadSession("initial");
    return () => {
      mountedRef.current = false;
    };
  }, [id]);

  useVisibilityPolling({
    enabled: state.tag === "ready",
    intervalMs: DETAIL_POLL_INTERVAL_MS,
    // eslint-disable-next-line react-hooks/rules-of-hooks -- loadSession is called from useVisibilityPolling's internal useEffect
    onPoll: () => loadSession("poll"),
  });

  if (state.tag === "loading") {
    return (
      <div className="space-y-6">
        <div className="animate-pulse rounded-2xl border border-zinc-200 p-6 dark:border-zinc-800 bg-white dark:bg-zinc-950">
          <div className="h-6 w-64 rounded bg-zinc-200 dark:bg-zinc-800" />
          <div className="mt-3 h-4 w-48 rounded bg-zinc-200 dark:bg-zinc-800" />
        </div>
        <div className="mt-4 animate-pulse rounded-2xl border border-zinc-200 p-6 dark:border-zinc-800 bg-white dark:bg-zinc-950">
          <div className="h-24 rounded bg-zinc-200 dark:bg-zinc-800" />
        </div>
        <div className="mt-4 animate-pulse rounded-2xl border border-zinc-200 p-6 dark:border-zinc-800 bg-white dark:bg-zinc-950">
          <div className="h-48 rounded bg-zinc-200 dark:bg-zinc-800" />
        </div>
      </div>
    );
  }

  if (state.tag === "not_found") {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
          会话详情 (Session Detail)
        </h2>
        <div className="mt-6 rounded-2xl border border-zinc-200 bg-white p-12 text-center dark:border-zinc-800 dark:bg-zinc-950 max-w-xl mx-auto shadow-sm">
          <p className="text-base font-semibold text-zinc-800 dark:text-zinc-200">
            抱歉，未能寻获该会话
          </p>
          <p className="mt-2 text-xs text-zinc-550 dark:text-zinc-400 break-all font-mono bg-zinc-50 dark:bg-zinc-900/50 p-2.5 rounded-lg">
            会话标识 (ID): {id}
          </p>
          <p className="mt-4 text-xs text-zinc-400">
            该会话可能已被清理、彻底物理删除，或者其原日志文件已被移动至其他非受控位置。
          </p>
        </div>
      </div>
    );
  }

  if (state.tag === "error") {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
          会话详情 (Session Detail)
        </h2>
        <div className="mt-6 rounded-2xl border border-red-200 bg-red-50 p-6 dark:border-red-900 dark:bg-red-950">
          <p className="text-sm font-semibold text-red-650 dark:text-red-400">
            会话数据解析失败 (Load Failed)
          </p>
          <p className="mt-1.5 text-xs text-red-500 dark:text-red-300 font-mono">{state.message}</p>
        </div>
      </div>
    );
  }

  const { detail, tree, findings, taskFlow, toolProfiles, contextComposition, candidates } = state;

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
            会话详情
          </h2>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400 font-mono">
            会话标识: <span className="text-xs bg-zinc-100 dark:bg-zinc-850 px-1.5 py-0.5 rounded text-zinc-600 dark:text-zinc-350">{id}</span>
          </p>
        </div>
      </div>

      {refreshError ? (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-300">
          详情数据增量刷新出错: {refreshError}
        </div>
      ) : null}

      {/* Session summary header */}
      <SessionDetailHeader session={detail} />

      {/* Tabs navigation */}
      <div className="flex flex-wrap gap-1 border-b border-zinc-200 dark:border-zinc-800">
        {TAB_DEFS.map((tab) => {
          const badge = tab.id === "candidates" && candidates.length > 0 ? candidates.length : null;
          return (
            <button
              key={tab.id}
              disabled={!tab.available}
              onClick={() => tab.available && setActiveTab(tab.id)}
              className={`px-4 py-2.5 text-sm font-medium transition-colors border-b-2 -mb-px ${
                activeTab === tab.id
                  ? "border-blue-600 text-blue-600 dark:border-blue-400 dark:text-blue-400"
                  : tab.available
                    ? "border-transparent text-zinc-500 hover:text-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-200"
                    : "border-transparent text-zinc-300 dark:text-zinc-700 cursor-not-allowed"
              }`}
            >
              {tab.label}
              {badge ? (
                <span className="ml-1.5 rounded-full bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-700 dark:bg-amber-900/40 dark:text-amber-300">
                  {badge}
                </span>
              ) : null}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      {activeTab === "overview" && (
        <div className="space-y-6">
          <TokenBreakdown
            inputTokens={detail.total_input_tokens}
            outputTokens={detail.total_output_tokens}
            cacheReadTokens={detail.total_cache_read_tokens}
            cacheWriteTokens={detail.total_cache_write_tokens}
            totalTokens={detail.total_tokens}
          />
        </div>
      )}

      {activeTab === "tree" && (
        <TokenTree
          root={tree}
          sessionTotalTokens={detail.total_tokens}
          findings={findings}
          candidates={candidates}
          selectedIdFromExternal={selectedTreeElementId}
          onSelectFromExternal={setSelectedElementId}
        />
      )}

      {activeTab === "tools" && (
        <ToolProfilePanel profiles={toolProfiles} />
      )}

      {activeTab === "context" && (
        <ContextCompositionPanel composition={contextComposition} totalTokens={detail.total_tokens} />
      )}

      {activeTab === "candidates" && (
        <CandidateWindowPanel candidates={candidates} />
      )}

    </div>
  );
}
