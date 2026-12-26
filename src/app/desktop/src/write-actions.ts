// Plan 17：悬浮球写操作的跨会话编排。
//
// 壳子的可省列表是各 running 会话的 findings 拼接而成，用户一次勾选可能横跨多个
// 会话；而后端 preview/execute 都是单会话 API，且每个会话各发一张 preview 票。
// 主进程在这里按会话分组扇出，对外只暴露一张复合票据，壳子与后端都不必知情。
import { randomUUID } from "node:crypto";

/** 壳子 live.redundant_actions 里的一项；预览时原样回传，故允许携带其余字段。
 *  policy_revision 是服务端导出的 legacy 策略修订号（Phase 11 §1.1）：
 *  没有 revision 的 action 在预览编排层就必须被拒绝，绝不补默认值。 */
export interface WriteActionLiveAction {
  item_key: string;
  session_key: string;
  session_display_title: string;
  title: string;
  category_label: string;
  tokens: number;
  policy_revision: string | null;
  [key: string]: unknown;
}

export interface BackendPreviewItem {
  finding_id: string;
  executable: boolean;
  reason_code: string;
  message: string;
}

export interface BackendPreviewResponse {
  session_id: string;
  preview_id: string | null;
  expires_at: string | null;
  items: BackendPreviewItem[];
}

export interface BackendExecutionItem {
  finding_id: string;
  status: string;
  reason_code: string;
  message: string;
}

export interface BackendExecutionReport {
  preview_id: string;
  items: BackendExecutionItem[];
}

export interface WriteActionDeps {
  getLiveActions: () => WriteActionLiveAction[];
  previewSession: (
    sessionId: string,
    findingIds: string[],
    policyRevision: string,
  ) => Promise<BackendPreviewResponse>;
  executeSession: (sessionId: string, previewId: string) => Promise<BackendExecutionReport>;
  saveInterventionLevel: (level: string) => Promise<void>;
  now?: () => number;
  newBatchId?: () => string;
}

// 省资源力度的写方向映射。读方向（live-consumption-source 的 savingLevel）是
// L1/L2→温和、L3→均衡、L4/L5→积极，因此写 L2/L3/L4 能原样读回，往返自洽。
const INTERVENTION_LEVEL: Record<string, string | undefined> = {
  温和: "L2",
  均衡: "L3",
  积极: "L4",
};
const EXACT_INTERVENTION_LEVELS = new Set(["L1", "L2", "L3", "L4", "L5"]);

function normalizeInterventionLevel(value: unknown): string | null {
  if (typeof value === "string") {
    if (EXACT_INTERVENTION_LEVELS.has(value)) return value;
    if (/^[1-5]$/.test(value)) return `L${value}`;
    return INTERVENTION_LEVEL[value] || null;
  }
  if (Number.isInteger(value) && Number(value) >= 1 && Number(value) <= 5) return `L${value}`;
  return null;
}

type ExecutionItemStatus = "succeeded" | "failed" | "unconfirmed";

export interface ExecutionItem {
  item_key: string;
  title: string;
  status: ExecutionItemStatus;
  reduced_tokens: number | null;
  reduced_cost_cny: number | null;
  message: string;
}

// 用 type 而非 interface：文档注入处按 Record<string, unknown> 接收，
// 只有 type alias 才带隐式索引签名。
export type ExecutionFlow = {
  state: "completed";
  items: ExecutionItem[];
  result: {
    status: "success" | "partial_success" | "failed";
    success_count: number;
    failure_count: number;
    unconfirmed_count: number;
    reduced_tokens: number;
    reduced_cost_cny: null;
  };
}

export type ExecutionSuccess = { ok: true; kind: "execution"; execution_flow: ExecutionFlow };

/** 主进程票据的存活上限；后端 preview 自带 expires_at，主进程的票不该比它活得久。 */
const BATCH_TTL_MS = 5 * 60 * 1000;

/**
 * 执行结果的留存期。壳子每 2.5s 用后端文档整体覆盖 model，而后端文档里
 * execution_flow 恒为 idle——结果若不在主进程留一份，执行页两秒半后就空了。
 */
const EXECUTION_STICKY_MS = 5 * 60 * 1000;

// 后端六状态 → 壳子三状态：只有 killed 是真的动了手，其余都没动，一律记未确认。
const ITEM_STATUS: Record<string, ExecutionItemStatus | undefined> = {
  killed: "succeeded",
  failed: "failed",
  skipped_not_running: "unconfirmed",
  skipped_constrain_only: "unconfirmed",
  no_longer_redundant: "unconfirmed",
  undecidable: "unconfirmed",
};

// 后端 message 为空时的兜底文案；不得含 id/key 一类内部标识，否则壳子会整句
// 替换成"可稍后重试"（renderer 的 safeUserMessage）。
const FALLBACK_MESSAGE: Record<string, string | undefined> = {
  killed: "已清理",
  failed: "清理失败，可稍后重试",
  skipped_not_running: "目标已不在运行，无需清理",
  skipped_constrain_only: "当前无法直接清理，只能约束未来",
  no_longer_redundant: "复查后已不算冗余，未做处理",
  undecidable: "无法判定，未做处理",
};

export type WriteActionFailure = { ok: false; error: string };

export type PreviewSuccess = {
  ok: true;
  kind: "preview";
  preview: { preview_id: string; items: WriteActionLiveAction[] };
};

interface PreviewBatch {
  tickets: Array<{ session_id: string; preview_id: string }>;
  /** 无票会话：后端判定当前无可执行项，执行阶段直接记为未确认。 */
  unticketedSessions: string[];
  /** 预览那一刻的选中项快照，执行阶段据此取标题与 token。 */
  itemsBySession: Map<string, WriteActionLiveAction[]>;
  createdAt: number;
}

function fail(error: string): WriteActionFailure {
  return { ok: false, error };
}

export function createWriteActionCoordinator(deps: WriteActionDeps) {
  const now = deps.now || (() => Date.now());
  const newBatchId = deps.newBatchId || (() => randomUUID());
  const batches = new Map<string, PreviewBatch>();
  let sticky: { flow: ExecutionFlow; at: number } | null = null;

  async function preview(itemKeys: string[]): Promise<PreviewSuccess | WriteActionFailure> {
    const keys = Array.from(new Set(itemKeys || []));
    if (!keys.length) return fail("请先选择要清理的内容");

    const index = new Map(deps.getLiveActions().map((action) => [action.item_key, action]));
    const selected: WriteActionLiveAction[] = [];
    for (const key of keys) {
      const action = index.get(key);
      // 列表在勾选后被轮询刷新过：宁可整批失败重来，也不静默丢弃用户勾的项。
      if (!action) return fail("所选内容已更新，请重新选择后再试");
      selected.push(action);
    }

    const bySession = new Map<string, WriteActionLiveAction[]>();
    for (const action of selected) {
      const group = bySession.get(action.session_key);
      if (group) group.push(action);
      else bySession.set(action.session_key, [action]);
    }

    // Phase 11 §1.1：在首次 preview 请求之前，每个会话组的所有选中 action
    // 必须携带同一个非空 revision。缺失或混用多个值都按已有 failure 形式
    // 整批拒绝，该 session 的 preview 调用次数为零；各会话的 revision 相互
    // 独立，成功组以第三参数把精确值传给 previewSession。
    const revisionBySession = new Map<string, string>();
    for (const [sessionId, group] of bySession) {
      const revision = group[0].policy_revision;
      if (
        typeof revision !== "string" ||
        revision.trim().length === 0 ||
        group.some((action) => action.policy_revision !== revision)
      ) {
        return fail("所选内容已更新，请重新选择后再试");
      }
      revisionBySession.set(sessionId, revision);
    }

    const tickets: Array<{ session_id: string; preview_id: string }> = [];
    const unticketedSessions: string[] = [];
    // 串行扇出：plan-16 T3.2 的教训是并发轮询会挤占后端线程池、饿死 /health 触发
    // watchdog 错杀，写操作同样不能例外。
    for (const [sessionId, group] of bySession) {
      let response: BackendPreviewResponse;
      try {
        response = await deps.previewSession(
          sessionId,
          group.map((action) => action.item_key),
          revisionBySession.get(sessionId)!,
        );
      } catch {
        return fail("清理预览失败，可稍后重试");
      }
      if (response && response.preview_id) {
        tickets.push({ session_id: sessionId, preview_id: response.preview_id });
      } else {
        unticketedSessions.push(sessionId);
      }
    }

    if (!tickets.length) return fail("所选内容当前都没有可清理的运行中进程");

    // I13：一张票只服务一轮预览，新一轮开始即作废上一轮，避免票据在内存里堆积。
    batches.clear();
    // 新一轮开始，上一轮的战报就不该再挂在执行页上。
    sticky = null;
    const batchId = newBatchId();
    batches.set(batchId, {
      tickets,
      unticketedSessions,
      itemsBySession: bySession,
      createdAt: now(),
    });

    return { ok: true, kind: "preview", preview: { preview_id: batchId, items: selected } };
  }

  function item(
    action: WriteActionLiveAction,
    status: ExecutionItemStatus,
    message: string,
  ): ExecutionItem {
    return {
      item_key: action.item_key,
      title: action.title,
      status,
      // D1：成功项按该 finding 已观测到的浪费量计，与用户在可省列表里看到的
      // 是同一个数字；没动手的项一律 null，不声称省下了什么（I3）。
      reduced_tokens: status === "succeeded" ? action.tokens : null,
      reduced_cost_cny: null,
      message,
    };
  }

  async function execute(batchId: string): Promise<ExecutionSuccess | WriteActionFailure> {
    const batch = batches.get(batchId);
    if (!batch) return fail("清理凭据已失效，请重新预览");
    // 票即焚：过期与否都不再保留，避免重放与内存堆积（I13）。
    batches.delete(batchId);
    if (now() - batch.createdAt > BATCH_TTL_MS) return fail("清理凭据已过期，请重新预览");

    const items: ExecutionItem[] = [];

    for (const ticket of batch.tickets) {
      const group = batch.itemsBySession.get(ticket.session_id) || [];
      let report: BackendExecutionReport;
      try {
        report = await deps.executeSession(ticket.session_id, ticket.preview_id);
      } catch {
        // 单个会话出错不牵连其他会话，这批记失败后继续下一个。
        for (const action of group) items.push(item(action, "failed", "清理请求未能完成，可稍后重试"));
        continue;
      }

      const byKey = new Map(group.map((action) => [action.item_key, action]));
      const reported = new Set<string>();
      for (const reportItem of report.items || []) {
        const action = byKey.get(reportItem.finding_id);
        if (!action) continue;
        reported.add(reportItem.finding_id);
        const status = ITEM_STATUS[reportItem.status] || "unconfirmed";
        const message =
          reportItem.message && reportItem.message.trim()
            ? reportItem.message
            : FALLBACK_MESSAGE[reportItem.status] || "未做处理";
        items.push(item(action, status, message));
      }
      // 后端漏报的项也要有交代，不能从报告里凭空消失。
      for (const action of group) {
        if (!reported.has(action.item_key)) items.push(item(action, "unconfirmed", "未收到该项的执行结果"));
      }
    }

    for (const sessionId of batch.unticketedSessions) {
      for (const action of batch.itemsBySession.get(sessionId) || []) {
        items.push(item(action, "unconfirmed", "该会话当前没有可清理的运行中进程"));
      }
    }

    const successCount = items.filter((entry) => entry.status === "succeeded").length;
    const failureCount = items.filter((entry) => entry.status === "failed").length;
    const unconfirmedCount = items.length - successCount - failureCount;

    const flow: ExecutionFlow = {
      state: "completed",
      items,
      result: {
        status:
          successCount > 0
            ? failureCount + unconfirmedCount === 0
              ? "success"
              : "partial_success"
            : failureCount > 0
              ? "failed"
              : "partial_success",
        success_count: successCount,
        failure_count: failureCount,
        unconfirmed_count: unconfirmedCount,
        reduced_tokens: items.reduce((total, entry) => total + (entry.reduced_tokens || 0), 0),
        reduced_cost_cny: null,
      },
    };

    sticky = { flow, at: now() };
    return { ok: true, kind: "execution", execution_flow: flow };
  }

  function getStickyExecutionFlow(): ExecutionFlow | null {
    if (!sticky) return null;
    if (now() - sticky.at > EXECUTION_STICKY_MS) {
      sticky = null;
      return null;
    }
    return sticky.flow;
  }

  async function saveConstraints(
    savingLevel: unknown,
  ): Promise<{ ok: true; kind: "constraints-saved" } | WriteActionFailure> {
    const level = normalizeInterventionLevel(savingLevel);
    if (!level) return fail("省资源力度取值无效");
    try {
      await deps.saveInterventionLevel(level);
    } catch {
      return fail("未来约束保存失败，可稍后重试");
    }
    return { ok: true, kind: "constraints-saved" };
  }

  return {
    preview,
    execute,
    saveConstraints,
    getStickyExecutionFlow,
    pendingBatchCount: () => batches.size,
  };
}
