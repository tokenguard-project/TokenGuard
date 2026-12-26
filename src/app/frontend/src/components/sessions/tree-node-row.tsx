import type { TreeNode } from "@/lib/api";
import { formatTokens } from "@/lib/format";
import { cn } from "@/lib/utils";
import { ChevronRight, ChevronDown } from "lucide-react";

interface TreeNodeRowProps {
  node: TreeNode;
  selectedId: string | null;
  depth: number;
  onSelect: (id: string) => void;
  onToggle: (id: string) => void;
  expandedIds: Set<string>;
}

const typeColors: Record<string, string> = {
  session: "bg-zinc-100 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300",
  turn: "bg-sky-100 text-sky-700 dark:bg-sky-900 dark:text-sky-300",
  agent_run: "bg-indigo-100 text-indigo-700 dark:bg-indigo-900 dark:text-indigo-300",
  segment: "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  api_call: "bg-violet-100 text-violet-700 dark:bg-violet-900 dark:text-violet-300",
  action: "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  response: "bg-rose-100 text-rose-700 dark:bg-rose-900 dark:text-rose-300",
};

const typeLabels: Record<string, string> = {
  session: "会话",
  turn: "用户请求",
  agent_run: "Agent 执行",
  segment: "任务段",
  api_call: "API 调用",
  action: "动作",
  response: "响应",
};

function miniTokenBar(node: TreeNode) {
  const total = node.total_tokens;
  if (total === 0) return null;
  const parts = [
    { value: node.input_tokens, color: "bg-blue-400" },
    { value: node.output_tokens, color: "bg-purple-400" },
    { value: node.cache_read_tokens, color: "bg-cyan-400" },
    { value: node.cache_write_tokens, color: "bg-orange-400" },
  ];
  return (
    <div className="flex h-1.5 w-24 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-700">
      {parts.map((p, i) =>
        p.value > 0 ? (
          <div
            key={i}
            className={p.color}
            style={{ width: `${Math.max((p.value / total) * 100, 0.5)}%` }}
          />
        ) : null,
      )}
    </div>
  );
}

export function TreeNodeRow({
  node,
  selectedId,
  depth,
  onSelect,
  onToggle,
  expandedIds,
}: TreeNodeRowProps) {
  const hasChildren = node.children.length > 0;
  const isExpanded = expandedIds.has(node.id);
  const isSelected = selectedId === node.id;

  return (
    <div>
      <div
        className={cn(
          "flex cursor-pointer items-center gap-2 border-b border-zinc-100 py-2.5 pr-3 text-sm transition-all hover:bg-zinc-50 dark:border-zinc-900 dark:hover:bg-zinc-900/60",
          isSelected
            ? "bg-blue-50/70 text-blue-950 border-l-4 border-blue-500 dark:bg-blue-950/40 dark:text-blue-200 dark:border-blue-400"
            : ""
        )}
        style={{ paddingLeft: `${isSelected ? Math.max(depth * 20 + 4, 4) : (depth * 20 + 8)}px` }}
        onClick={() => onSelect(node.id)}
      >
        {/* Expand/collapse toggle */}
        <button
          onClick={(e) => {
            e.stopPropagation();
            if (hasChildren) onToggle(node.id);
          }}
          className="flex h-4 w-4 flex-shrink-0 items-center justify-center text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-300"
          disabled={!hasChildren}
        >
          {hasChildren ? (
            isExpanded ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )
          ) : (
            <span className="w-3.5" />
          )}
        </button>

        {/* Label */}
        <span className={cn(
          "flex-1 truncate font-medium",
          isSelected
            ? "text-blue-900 dark:text-blue-300"
            : "text-zinc-800 dark:text-zinc-200"
        )}>
          {node.label}
        </span>

        {/* Type badge */}
        <span
          className={cn(
            "inline-block flex-shrink-0 rounded px-1.5 py-0.5 text-xs font-semibold shadow-sm",
            typeColors[node.type] || typeColors.session
          )}
        >
          {typeLabels[node.type] || node.type}
        </span>

        {/* Token bar — skip for action nodes (tokens are on sibling LLM spans) */}
        {node.type !== "action" && miniTokenBar(node)}

        {/* Token total — skip for action nodes */}
        {node.type !== "action" ? (
          <span className="w-20 flex-shrink-0 text-right text-xs font-semibold tabular-nums text-blue-600 dark:text-blue-400">
            {formatTokens(node.total_tokens)}
          </span>
        ) : (
          <span className="w-20 flex-shrink-0" />
        )}

        {/* Finding badge */}
        {node.finding_count > 0 && (
          <span className="flex-shrink-0 rounded-full bg-amber-100 px-1.5 py-0.5 text-xs font-semibold text-amber-700 dark:bg-amber-900 dark:text-amber-300 shadow-sm animate-pulse">
            {node.finding_count} 个发现
          </span>
        )}

        {/* Segment type / boundary info */}
        {node.segment_type && (
          <span className="flex-shrink-0 rounded bg-zinc-100 dark:bg-zinc-800 px-1 py-0.5 text-[10px] text-zinc-500 font-medium">{node.segment_type}</span>
        )}
      </div>

      {/* Children */}
      {hasChildren && isExpanded && (
        <div>
          {node.children.map((child) => (
            <TreeNodeRow
              key={child.id}
              node={child}
              selectedId={selectedId}
              depth={depth + 1}
              onSelect={onSelect}
              onToggle={onToggle}
              expandedIds={expandedIds}
            />
          ))}
        </div>
      )}
    </div>
  );
}
