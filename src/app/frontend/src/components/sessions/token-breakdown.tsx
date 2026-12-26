import { formatTokens, formatPercent } from "@/lib/format";

interface TokenBreakdownProps {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  totalTokens: number;
}

interface TokenCardDef {
  key: string;
  label: string;
  shortLabel: string;
  swatch: string;
  tooltip: string;
}

const cards: TokenCardDef[] = [
  {
    key: "input",
    label: "输入",
    shortLabel: "新增输入",
    swatch: "#3b82f6",
    tooltip: "本次新提交给模型的内容，例如用户问题和本轮必须补充的上下文。",
  },
  {
    key: "output",
    label: "输出",
    shortLabel: "模型输出",
    swatch: "#a855f7",
    tooltip: "模型本次生成的内容，包含回答、思考过程以及工具调用指令。",
  },
  {
    key: "cacheRead",
    label: "缓存读取",
    shortLabel: "复用历史",
    swatch: "#06b6d4",
    tooltip: "本次复用了历史上下文缓存，通常表示系统在带着旧材料继续工作。",
  },
  {
    key: "cacheWrite",
    label: "缓存写入",
    shortLabel: "写入缓存",
    swatch: "#f97316",
    tooltip: "本次新增写入缓存的上下文，后续会话可能继续复用。",
  },
];

function donutGradient(parts: Array<{ value: number; color: string }>, total: number) {
  if (total <= 0) return "#e4e4e7";
  let cursor = 0;
  const stops: string[] = [];
  for (const part of parts) {
    if (part.value <= 0) continue;
    const start = (cursor / total) * 100;
    cursor += part.value;
    const end = (cursor / total) * 100;
    stops.push(`${part.color} ${start.toFixed(2)}% ${end.toFixed(2)}%`);
  }
  return `conic-gradient(${stops.join(", ")})`;
}

export function TokenBreakdown({
  inputTokens,
  outputTokens,
  cacheReadTokens,
  cacheWriteTokens,
  totalTokens,
}: TokenBreakdownProps) {
  const values: Record<string, number> = {
    input: inputTokens,
    output: outputTokens,
    cacheRead: cacheReadTokens,
    cacheWrite: cacheWriteTokens,
  };
  const parts = cards.map((card) => ({
    ...card,
    value: values[card.key],
  }));
  const dominant = parts.reduce((max, part) => (part.value > max.value ? part : max), parts[0]);
  const dominantPercent = formatPercent(dominant.value, totalTokens);
  const chartBackground = donutGradient(
    parts.map((part) => ({ value: part.value, color: part.swatch })),
    totalTokens,
  );

  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-950">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-zinc-900 dark:text-zinc-50">Token 花费组成</h3>
          <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-300">
            主要花费来源：<span className="font-semibold text-blue-600 dark:text-blue-400">{dominant.label}</span>
            <span className="text-zinc-400">（{dominantPercent}）</span>
          </p>
        </div>
        <div className="text-right">
          <div className="text-xs font-semibold text-zinc-500 dark:text-zinc-400">总计</div>
          <div className="font-mono text-xl font-bold text-blue-600 dark:text-blue-400">
            {formatTokens(totalTokens)}
          </div>
        </div>
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-[14rem_1fr] lg:items-center">
        <div className="flex justify-center">
          <div
            aria-label="Token 组成环形图"
            className="relative h-44 w-44 rounded-full"
            style={{ background: chartBackground }}
          >
            <div className="absolute inset-8 flex flex-col items-center justify-center rounded-full bg-white text-center shadow-inner dark:bg-zinc-950">
              <span className="text-xs font-semibold text-zinc-500 dark:text-zinc-400">最大占比</span>
              <span className="mt-1 text-lg font-bold text-zinc-900 dark:text-zinc-50">{dominant.label}</span>
              <span className="font-mono text-sm font-semibold text-blue-600 dark:text-blue-400">{dominantPercent}</span>
            </div>
          </div>
        </div>

        <div className="grid gap-2">
          {parts.map((part) => (
            <div
              key={part.key}
              className="grid grid-cols-[1fr_auto_auto] items-center gap-3 rounded-lg border border-zinc-100 bg-zinc-50 px-3 py-2.5 dark:border-zinc-800 dark:bg-zinc-900/40"
              title={part.tooltip}
            >
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: part.swatch }} />
                  <span className="text-sm font-semibold text-zinc-800 dark:text-zinc-100">{part.label}</span>
                  <span className="text-xs text-zinc-400 dark:text-zinc-500">{part.shortLabel}</span>
                </div>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">{part.tooltip}</p>
              </div>
              <div className="text-right font-mono text-sm font-bold text-blue-600 dark:text-blue-400">
                {formatTokens(part.value)}
              </div>
              <div className="w-16 text-right font-mono text-xs text-zinc-500 dark:text-zinc-400">
                {formatPercent(part.value, totalTokens)}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="mt-4 rounded-lg border border-zinc-200 bg-zinc-50 px-4 py-3 text-xs text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900/30 dark:text-zinc-400">
        <p>
          公式计算：总计 = 输入 + 输出 + 缓存读取 + 缓存写入。
        </p>
        <p className="mt-1">
          小比例项目会在环形图中变得很细，因此右侧始终保留精确数值和占比。
        </p>
      </div>
    </div>
  );
}
