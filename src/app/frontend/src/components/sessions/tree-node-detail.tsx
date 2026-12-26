import type { TreeNode, FindingSummary, NoProgressCandidate } from "@/lib/api";
import { formatTokens, formatPercent } from "@/lib/format";
import { FindingsList } from "./findings-list";
import { CandidateWindowPanel } from "./candidate-window-panel";
import { cn } from "@/lib/utils";

interface TreeNodeDetailProps {
  node: TreeNode;
  sessionTotalTokens: number;
  findings: FindingSummary[];
  candidates?: NoProgressCandidate[];
}

const typeLabels: Record<string, string> = {
  session: "会话",
  turn: "用户请求 (Turn)",
  agent_run: "Agent 执行",
  segment: "任务段 (Segment)",
  api_call: "API 调用 (API Call)",
  action: "动作 (Action)",
  response: "响应 (Response)",
};

export function TreeNodeDetail({ node, sessionTotalTokens, findings, candidates = [] }: TreeNodeDetailProps) {
  const pct = formatPercent(node.total_tokens, sessionTotalTokens);
  const signalCount = findings.length + candidates.length;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="border-b border-zinc-100 pb-3 dark:border-zinc-800">
        <h3 className="text-base font-bold text-zinc-900 dark:text-zinc-100">
          {node.label}
        </h3>
        <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
          <span className="font-semibold text-blue-600 dark:text-blue-400">
            {typeLabels[node.type] || node.type}
          </span>
          {" · 共 "}
          <span className="font-semibold text-blue-600 dark:text-blue-400">
            {formatTokens(node.total_tokens)}
          </span>
          {" tokens"}
          {" · 占整个会话的 "}
          <span className="font-semibold text-blue-600 dark:text-blue-400">
            {pct}
          </span>
        </p>
      </div>

      {/* Token details — action nodes don't carry their own tokens (they're on sibling LLM spans) */}
      {node.type === "action" ? (
        <div className="rounded-lg border border-dashed border-zinc-200 bg-zinc-50/50 px-3 py-3 dark:border-zinc-700 dark:bg-zinc-900/20">
          <p className="text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
            OTel 中动作节点（tool / exec）自身不携带 token 数据。Token 消耗记录在相邻的 LLM 调用节点上。
          </p>
        </div>
      ) : (
        <div className="space-y-2">
          <h4 className="text-xs font-bold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">Token 消耗明细</h4>
          <div className="grid grid-cols-2 gap-2">
            <DetailItem label="输入 (Input)" value={node.input_tokens} total={node.total_tokens} colorClass="text-blue-600 dark:text-blue-400" />
            <DetailItem label="输出 (Output)" value={node.output_tokens} total={node.total_tokens} colorClass="text-purple-600 dark:text-purple-400" />
            <DetailItem label="缓存读取 (Cache Read)" value={node.cache_read_tokens} total={node.total_tokens} colorClass="text-cyan-600 dark:text-cyan-400" />
            <DetailItem label="缓存写入 (Cache Write)" value={node.cache_write_tokens} total={node.total_tokens} colorClass="text-orange-600 dark:text-orange-400" />
          </div>
          <div className="rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2.5 dark:border-zinc-800 dark:bg-zinc-900/40">
            <div className="flex justify-between items-center text-sm">
              <span className="font-semibold text-zinc-700 dark:text-zinc-300">总计 (Total)</span>
              <span className="font-bold text-lg tabular-nums text-blue-600 dark:text-blue-400">
                {formatTokens(node.total_tokens)}
              </span>
            </div>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              占整个会话总词量（<span className="font-semibold text-blue-600 dark:text-blue-400">{formatTokens(sessionTotalTokens)}</span>）的 <span className="font-semibold text-blue-600 dark:text-blue-400">{pct}</span>
            </p>
          </div>
        </div>
      )}

      {/* Metadata */}
      {(node.prompt_summary ||
        node.segment_type ||
        node.boundary_source ||
        node.api_call_count != null ||
        node.action_count != null) && (
        <div className="space-y-2">
          <h4 className="text-xs font-bold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">节点元数据 (Metadata)</h4>
          <div className="rounded-lg border border-zinc-100 bg-zinc-50/50 p-3 space-y-2 dark:border-zinc-800 dark:bg-zinc-900/20">
            {node.prompt_summary && (
              <MetaRow label="Prompt 摘要" value={node.prompt_summary} />
            )}
            {node.segment_type && (
              <MetaRow label="任务分段类型" value={node.segment_type} />
            )}
            {node.boundary_source && (
              <MetaRow label="识别边界源" value={node.boundary_source} />
            )}
            {node.api_call_count != null && (
              <MetaRow label="API 调用次数" value={String(node.api_call_count)} isNumeric />
            )}
            {node.action_count != null && (
              <MetaRow label="动作执行总数" value={String(node.action_count)} isNumeric />
            )}
          </div>
        </div>
      )}

      {/* Children summary */}
      {node.children.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-bold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            子节点 ({node.children.length} 个)
          </h4>
          <div className="rounded-lg border border-zinc-100 dark:border-zinc-800 max-h-48 overflow-y-auto divide-y divide-zinc-100 dark:divide-zinc-800">
            {node.children.map((child) => (
              <div
                key={child.id}
                className="flex items-center justify-between px-3 py-2 text-xs text-zinc-650 hover:bg-zinc-50 dark:text-zinc-400 dark:hover:bg-zinc-900/40"
              >
                <span className="truncate font-medium">{child.label}</span>
                <span className="ml-2 flex-shrink-0 font-semibold tabular-nums text-blue-600 dark:text-blue-400">
                  {formatTokens(child.total_tokens)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Findings */}
      <div className="space-y-2 border-t border-zinc-100 pt-4 dark:border-zinc-800">
        <h4 className="text-xs font-bold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
          此节点的优化空间与线索 ({signalCount} 个)
        </h4>
        {findings.length > 0 ? (
          <FindingsList findings={findings} />
        ) : candidates.length > 0 ? (
          <CandidateWindowPanel candidates={candidates} />
        ) : (
          <FindingsList findings={findings} />
        )}
      </div>
    </div>
  );
}

function DetailItem({
  label,
  value,
  total,
  colorClass,
}: {
  label: string;
  value: number;
  total: number;
  colorClass?: string;
}) {
  return (
    <div className="rounded border border-zinc-100 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
      <p className="text-xs text-zinc-500 dark:text-zinc-400">{label}</p>
      <p className={cn("text-sm font-semibold tabular-nums text-zinc-900 dark:text-zinc-100", colorClass)}>
        {formatTokens(value)}
      </p>
      <p className="text-xs text-zinc-400 dark:text-zinc-500">
        {formatPercent(value, total)}
      </p>
    </div>
  );
}

function MetaRow({ label, value, isNumeric }: { label: string; value: string; isNumeric?: boolean }) {
  return (
    <div className="flex justify-between text-xs">
      <span className="text-zinc-500 dark:text-zinc-400">{label}</span>
      <span className={cn("max-w-[60%] truncate text-right text-zinc-700 dark:text-zinc-300", isNumeric && "font-semibold tabular-nums")}>
        {value}
      </span>
    </div>
  );
}
