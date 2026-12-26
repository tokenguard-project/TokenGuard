"use client";

import { useMemo, useState } from "react";
import type { TreeNode, FindingSummary, NoProgressCandidate } from "@/lib/api";
import { TreeNodeRow } from "./tree-node-row";
import { TreeNodeDetail } from "./tree-node-detail";
import { EmptyState } from "@/components/empty-state";

interface TokenTreeProps {
  root: TreeNode;
  sessionTotalTokens: number;
  findings: FindingSummary[];
  candidates?: NoProgressCandidate[];
  selectedIdFromExternal?: string | null;
  onSelectFromExternal?: (id: string | null) => void;
}

interface NodeScope {
  segmentIds: Set<string>;
  actionIds: Set<string>;
}

function findFirstSegment(node: TreeNode): TreeNode | null {
  if (node.type === "segment") return node;
  for (const child of node.children) {
    const found = findFirstSegment(child);
    if (found) return found;
  }
  return null;
}

function collectIds(node: TreeNode, maxDepth: number, depth: number): string[] {
  if (depth > maxDepth) return [];
  const ids: string[] = [node.id];
  for (const child of node.children) {
    ids.push(...collectIds(child, maxDepth, depth + 1));
  }
  return ids;
}

function collectAllNodeIds(node: TreeNode): Set<string> {
  const ids = new Set<string>();

  function walk(current: TreeNode) {
    ids.add(current.id);
    for (const child of current.children) {
      walk(child);
    }
  }

  walk(node);
  return ids;
}

function collectNodeScope(node: TreeNode): NodeScope {
  const scope: NodeScope = {
    segmentIds: new Set<string>(),
    actionIds: new Set<string>(),
  };

  function walk(current: TreeNode) {
    if (current.type === "segment") {
      scope.segmentIds.add(current.id);
    }
    if (current.type === "action") {
      scope.actionIds.add(current.id);
    }
    for (const child of current.children) {
      walk(child);
    }
  }

  walk(node);
  return scope;
}

function filterFindingsForNode(node: TreeNode, findings: FindingSummary[]): FindingSummary[] {
  if (node.type === "session") {
    return findings;
  }

  const scope = collectNodeScope(node);
  return findings.filter((finding) => {
    if (finding.segment_id && scope.segmentIds.has(finding.segment_id)) {
      return true;
    }
    if (finding.action_id && scope.actionIds.has(finding.action_id)) {
      return true;
    }
    return (finding.evidence_event_ids ?? []).some((eventId) => scope.actionIds.has(eventId));
  });
}

function filterCandidatesForNode(node: TreeNode, candidates: NoProgressCandidate[]): NoProgressCandidate[] {
  if (node.type === "session") {
    return candidates;
  }

  const nodeIds = collectAllNodeIds(node);
  return candidates.filter((candidate) => candidate.span_ids.some((spanId) => nodeIds.has(spanId)));
}

export function TokenTree({
  root,
  sessionTotalTokens,
  findings,
  candidates = [],
  selectedIdFromExternal,
  onSelectFromExternal,
}: TokenTreeProps) {
  const firstSegment = useMemo(() => findFirstSegment(root), [root]);
  const initialExpanded = useMemo(() => {
    const ids = new Set(collectIds(root, 4, 0));
    return ids;
  }, [root]);

  const [expandedIds, setExpandedIds] = useState<Set<string>>(initialExpanded);
  
  // 维护内部选择状态，如果有外部传入则同步
  const [internalSelectedId, setInternalSelectedId] = useState<string | null>(
    firstSegment?.id || (root.children[0]?.id ?? root.id),
  );

  const selectedId = selectedIdFromExternal ?? internalSelectedId;

  const handleSelect = (id: string) => {
    if (onSelectFromExternal) {
      onSelectFromExternal(id);
    } else {
      setInternalSelectedId(id);
    }
  };

  const handleToggle = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const selectedNode = useMemo(() => {
    function find(node: TreeNode): TreeNode | null {
      if (node.id === selectedId) return node;
      for (const child of node.children) {
        const found = find(child);
        if (found) return found;
      }
      return null;
    }
    return find(root);
  }, [root, selectedId]);

  const selectedFindings = useMemo(() => {
    if (!selectedNode) {
      return [];
    }
    return filterFindingsForNode(selectedNode, findings);
  }, [selectedNode, findings]);

  const selectedCandidates = useMemo(() => {
    if (!selectedNode) {
      return [];
    }
    return filterCandidatesForNode(selectedNode, candidates);
  }, [selectedNode, candidates]);

  if (!root.children || root.children.length === 0) {
    return (
      <EmptyState
        title="No tree data available"
        description="This session has no execution tree data."
        className="border-0 py-16"
      />
    );
  }

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
      {/* Left: Tree */}
      <div className="rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950 lg:col-span-2">
        <div className="border-b border-zinc-200 px-4 py-2 dark:border-zinc-800">
          <span className="text-xs font-medium text-zinc-500">
            会话消耗路径
          </span>
          <span className="ml-2 text-xs text-zinc-400">
            会话 → 用户请求 → Agent 执行 → 任务段 → API 调用 → 动作/响应
          </span>
        </div>
        <div className="max-h-[600px] overflow-auto">
          <TreeNodeRow
            node={root}
            selectedId={selectedId}
            depth={0}
            onSelect={handleSelect}
            onToggle={handleToggle}
            expandedIds={expandedIds}
          />
        </div>
      </div>

      {/* Right: Detail panel */}
      <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-950">
        {selectedNode ? (
          <TreeNodeDetail
            node={selectedNode}
            sessionTotalTokens={sessionTotalTokens}
            findings={selectedFindings}
            candidates={selectedCandidates}
          />
        ) : (
          <p className="text-sm text-zinc-500">选择左侧节点查看消耗明细</p>
        )}
      </div>
    </div>
  );
}
