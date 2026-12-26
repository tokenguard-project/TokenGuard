"use client";

import { formatTokens } from "@/lib/format";
import type { TaskFlow } from "@/lib/api";
import { cn } from "@/lib/utils";
import { CheckCircle2, ChevronRight, CircleDot, PlayCircle, Loader2 } from "lucide-react";

const EMPTY_TASKS: TaskFlow["tasks"] = [];

interface TaskFlowchartProps {
  taskFlow: TaskFlow | null;
  isLoading: boolean;
  selectedElementId: string | null;
  onSelectSegment: (segmentId: string) => void;
}

export function TaskFlowchart({
  taskFlow,
  isLoading,
  selectedElementId,
  onSelectSegment,
}: TaskFlowchartProps) {
  const tasks = taskFlow?.tasks ?? EMPTY_TASKS;
  const activeTaskIndex = tasks.findIndex((task) =>
    selectedElementId ? task.execution_node_ids?.includes(selectedElementId) : false
  );

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center py-12 rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950">
        <Loader2 className="h-8 w-8 animate-spin text-blue-500" />
        <span className="mt-2 text-sm text-zinc-500">正在生成宏观任务流程图...</span>
      </div>
    );
  }

  if (tasks.length === 0) {
    return null;
  }

  const getTaskAccent = (status: string, isSelected: boolean) => {
    if (isSelected) return "border-blue-500 bg-blue-50/60 dark:border-blue-400 dark:bg-blue-950/20 ring-1 ring-blue-500";
    if (status === "completed") return "border-emerald-200 bg-emerald-50/20 dark:border-emerald-900/10";
    if (status === "in_progress") return "border-amber-200 bg-amber-50/20 dark:border-amber-900/10";
    if (status === "failed") return "border-rose-200 bg-rose-50/20 dark:border-rose-900/10";
    return "border-zinc-200 bg-zinc-50/30 dark:border-zinc-800 dark:bg-zinc-900/10";
  };

  return (
    <div className="rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950">
      <div className="border-b border-zinc-200 px-4 py-3 dark:border-zinc-800 flex items-center justify-between gap-3">
        <div>
          <span className="text-sm font-semibold text-zinc-800 dark:text-zinc-200">
            任务流程图 (Task Flowchart)
          </span>
          <span className="ml-2 text-xs text-zinc-400">
            按 turn 意图动态生成任务节点，并与执行树双向联动
          </span>
        </div>
      </div>

      <div className="p-5 overflow-x-auto">
        <div className="flex flex-col md:flex-row items-stretch md:items-start justify-between gap-4 md:gap-2 min-w-[700px]">
          {tasks.map((task, i) => {
            const isCompleted = task.status === "completed";
            const isInProgress = task.status === "in_progress";
            const isFailed = task.status === "failed";
            const isSelected = activeTaskIndex === i;

            const durationSeconds = task.started_at && task.ended_at
              ? (new Date(task.ended_at).getTime() - new Date(task.started_at).getTime()) / 1000
              : 0;

            return (
              <div key={task.id} className="flex-1 flex flex-col md:flex-row md:items-start gap-2 relative">
                <button
                  type="button"
                  onClick={() => {
                    const targetNodeId = task.execution_node_ids?.[0];
                    if (targetNodeId) {
                      onSelectSegment(targetNodeId);
                    }
                  }}
                  className={cn(
                    "flex-1 border rounded-lg p-3 transition-all cursor-pointer shadow-sm relative group text-left hover:border-blue-400 hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-1",
                    getTaskAccent(task.status, isSelected)
                  )}
                >
                  {/* Status Indicator Bar */}
                  <div
                    className={cn(
                      "absolute top-0 left-0 right-0 h-1 rounded-t-lg",
                      isCompleted ? "bg-emerald-500" : isInProgress ? "bg-amber-500" : isFailed ? "bg-rose-500" : "bg-zinc-300 dark:bg-zinc-700"
                    )}
                  />

                  <div className="flex items-center gap-1.5 mt-0.5">
                    {isCompleted ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0" />
                    ) : isInProgress ? (
                      <PlayCircle className="h-4 w-4 text-amber-500 animate-pulse shrink-0" />
                    ) : (
                      <CircleDot className="h-4 w-4 text-zinc-400 shrink-0" />
                    )}
                    <span className="font-bold text-xs text-zinc-800 dark:text-zinc-200 line-clamp-2 flex-1" title={task.name}>
                      {task.name}
                    </span>
                  </div>

                  {task.key_actions && task.key_actions.length > 0 && (
                    <div className="mt-1.5 font-mono text-[10px] text-zinc-400 dark:text-zinc-500 border-l border-zinc-200 dark:border-zinc-800 pl-1.5 line-clamp-2 min-h-[30px]" title={task.key_actions.join("\n")}>
                      {task.key_actions.map((act, index) => (
                        <div key={index} className="truncate">▶ {act}</div>
                      ))}
                    </div>
                  )}

                  {task.description && (
                    <div className="mt-2 text-[10.5px] bg-zinc-50 dark:bg-zinc-900/40 text-zinc-600 dark:text-zinc-400 px-1.5 py-1.5 rounded border border-zinc-200/50 dark:border-zinc-800/50 font-normal leading-relaxed">
                      <span className="line-clamp-3 block" title={task.description}>
                        {task.description}
                      </span>
                    </div>
                  )}

                  <div className="mt-3 grid grid-cols-2 gap-1.5 text-[11px]">
                    <div className="rounded bg-zinc-50 dark:bg-zinc-900/40 px-1.5 py-1 border border-zinc-200/50 dark:border-zinc-800/50">
                      <div className="text-zinc-400">Tokens</div>
                      <div className="font-mono text-zinc-700 dark:text-zinc-300">{formatTokens(task.token_breakdown?.total ?? 0)}</div>
                    </div>
                  </div>

                  <div className="mt-2 grid grid-cols-2 gap-1 text-[10px] text-zinc-500 dark:text-zinc-400">
                    <span>输入 {formatTokens(task.token_breakdown?.input ?? 0)}</span>
                    <span>输出 {formatTokens(task.token_breakdown?.output ?? 0)}</span>
                    <span>CacheR {formatTokens(task.token_breakdown?.cache_read ?? 0)}</span>
                    <span>CacheW {formatTokens(task.token_breakdown?.cache_write ?? 0)}</span>
                  </div>

                  {durationSeconds > 0 && (
                    <div className="mt-2 text-[10px] text-zinc-400 dark:text-zinc-500">
                      耗时 {Math.round(durationSeconds)}s
                    </div>
                  )}
                </button>

                {i < tasks.length - 1 && (
                  <div className="hidden md:flex items-center justify-center shrink-0 self-center text-zinc-300 dark:text-zinc-700 select-none">
                    <ChevronRight className="h-5 w-5" />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
