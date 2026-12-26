import type { ContextComposition } from "@/lib/api";
import { formatTokens } from "@/lib/format";

interface ContextCompositionPanelProps {
  composition: ContextComposition | null;
  totalTokens: number;
}

type CompositionKey = keyof Pick<
  ContextComposition,
  "assistant_tokens" | "cache_read_tokens" | "tool_result_tokens" | "user_tokens" | "cache_write_tokens" | "unknown_tokens"
>;

interface SegmentDef {
  key: CompositionKey;
  label: string;
  description: string;
  color: string;
  isEstimated?: boolean;
}

const VISIBLE_SEGMENTS: SegmentDef[] = [
  {
    key: "assistant_tokens",
    label: "模型输出",
    description: "模型生成回答、思考过程和工具调用指令产生的 Token。",
    color: "bg-blue-500 dark:bg-blue-400",
  },
  {
    key: "cache_read_tokens",
    label: "复用历史上下文",
    description: "本次直接复用的历史上下文缓存，通常是会话成本的大头。",
    color: "bg-emerald-500 dark:bg-emerald-400",
  },
  {
    key: "tool_result_tokens",
    label: "工具返回内容",
    description: "工具返回给 Agent 的内容，按字符长度估算，存在约 ±20% 误差。",
    color: "bg-orange-500 dark:bg-orange-400",
    isEstimated: true,
  },
  {
    key: "user_tokens",
    label: "用户输入",
    description: "用户本轮输入内容，来自 OTel 上下文组成字段或后端直接归因结果。",
    color: "bg-violet-500 dark:bg-violet-400",
  },
  {
    key: "cache_write_tokens",
    label: "写入缓存",
    description: "本次新写入缓存、可能供后续继续复用的上下文。",
    color: "bg-cyan-500 dark:bg-cyan-400",
  },
  {
    key: "unknown_tokens",
    label: "未归类",
    description: "总量中尚未能可靠归入上述类别的部分，用来补齐展示占比。",
    color: "bg-zinc-400 dark:bg-zinc-500",
  },
];

function valueOf(composition: ContextComposition, key: CompositionKey) {
  return composition[key];
}

function safePositive(value: number | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(value)) return 0;
  return Math.max(0, value);
}

function displayValue(value: number | null | undefined) {
  if (value === null || value === undefined) {
    return <span className="text-zinc-400 dark:text-zinc-600">N/A</span>;
  }
  return <span>{formatTokens(value)}</span>;
}

function percent(value: number, denominator: number) {
  if (denominator <= 0) return 0;
  return value / denominator;
}

export function ContextCompositionPanel({ composition, totalTokens }: ContextCompositionPanelProps) {
  if (!composition) {
    return (
      <div className="rounded-xl border border-zinc-200 bg-white p-8 text-center dark:border-zinc-800 dark:bg-zinc-950">
        <p className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">暂无上下文组成数据</p>
        <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
          当前 session 可能不是 OTel 来源，或后端尚未返回 context_composition / context 数据。
        </p>
      </div>
    );
  }

  const knownVisibleTotal = VISIBLE_SEGMENTS
    .filter((segment) => segment.key !== "unknown_tokens")
    .reduce((sum, segment) => sum + safePositive(valueOf(composition, segment.key)), 0);
  const explicitUnknown = safePositive(composition.unknown_tokens);
  const unknownValue = explicitUnknown > 0
    ? explicitUnknown
    : Math.max(0, totalTokens - knownVisibleTotal);
  const segmentValues = VISIBLE_SEGMENTS.map((segment) => ({
    segment,
    rawValue: segment.key === "unknown_tokens" && unknownValue > 0
      ? unknownValue
      : valueOf(composition, segment.key),
    value: segment.key === "unknown_tokens"
      ? unknownValue
      : safePositive(valueOf(composition, segment.key)),
  }));
  const visibleTotal = segmentValues.reduce((sum, item) => sum + item.value, 0);
  const denominator = Math.max(visibleTotal, 1);

  return (
    <div className="rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950 shadow-xs">
      <div className="border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-zinc-900 dark:text-zinc-50">上下文来源</h3>
            <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
              展示本次会话的 Token 主要来自哪里，帮助判断是在复用历史、生成回答，还是被工具返回内容撑大。
            </p>
          </div>
          <div className="text-right text-xs text-zinc-500 dark:text-zinc-400">
            <div>总 Token</div>
            <div className="font-mono text-sm font-bold text-blue-600 dark:text-blue-400">{formatTokens(totalTokens)}</div>
          </div>
        </div>
      </div>

      <div className="p-5">
        <div className="flex h-4 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800" title="Context composition">
          {segmentValues.map(({ segment, value }) => {
            if (value <= 0) return null;
            return (
              <div
                key={segment.key}
                className={segment.color}
                style={{ width: `${Math.max(percent(value, denominator) * 100, 1)}%` }}
                title={`${segment.label}: ${formatTokens(value)}`}
              />
            );
          })}
        </div>

        <div className="mt-5 space-y-3">
          {segmentValues.map(({ segment, rawValue, value }) => {
            const ratio = percent(value, denominator);
            return (
              <div key={segment.key} className="grid gap-2 md:grid-cols-[8rem_1fr_7rem_5rem] md:items-center">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                  <span className={`h-2.5 w-2.5 rounded-full ${segment.color}`} />
                  <span>{segment.label}</span>
                  {segment.isEstimated ? (
                    <span className="rounded-full bg-amber-50 px-1.5 py-0.5 text-[10px] text-amber-700 ring-1 ring-inset ring-amber-600/20 dark:bg-amber-900/30 dark:text-amber-300">
                      估算
                    </span>
                  ) : null}
                </div>
                <div className="h-2 rounded-full bg-zinc-100 dark:bg-zinc-800">
                  <div
                    className={`h-2 rounded-full ${segment.color}`}
                    style={{ width: `${Math.min(ratio * 100, 100)}%` }}
                  />
                </div>
                <div className="text-right font-mono text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                  {displayValue(rawValue)}
                </div>
                <div className="text-right font-mono text-xs text-zinc-500 dark:text-zinc-400">
                  {rawValue === null || rawValue === undefined ? "-" : `${(ratio * 100).toFixed(1)}%`}
                </div>
                <div className="md:col-start-2 md:col-span-3 text-[11px] text-zinc-500 dark:text-zinc-500">
                  {segment.description}
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-5 rounded-lg border border-zinc-200 bg-zinc-50 p-4 text-xs dark:border-zinc-800 dark:bg-zinc-900/30">
          <div className="font-semibold text-zinc-700 dark:text-zinc-300">估算说明</div>
          <p className="mt-1 text-zinc-500 dark:text-zinc-400">
            工具返回内容在缺少直接 token 用量时，会通过字符长度按 token→char 估算因子 1/3.5 换算，存在约 ±20% 误差；直接采集字段与估算字段请分开解读。
          </p>
        </div>
      </div>
    </div>
  );
}
