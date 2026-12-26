const DISPLAY_NULL = "--";

export function formatTokens(value: number | null | undefined): string {
  if (value == null) return DISPLAY_NULL;
  return value.toLocaleString("en-US");
}

export function formatCost(
  value: number | { amount: number; currency?: string } | null | undefined,
): string {
  if (value == null) return DISPLAY_NULL;
  if (typeof value === "number") {
    return `≈¥${value.toFixed(2)}`;
  }
  const currency = value.currency || "CNY";
  const symbol = currency === "CNY" ? "≈¥" : `${currency} `;
  return `${symbol}${value.amount.toFixed(2)}`;
}

export function formatDateTime(value: string | null | undefined): string {
  if (!value) return DISPLAY_NULL;
  const d = new Date(value);
  if (isNaN(d.getTime())) return DISPLAY_NULL;
  return d.toLocaleString("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function formatPercent(part: number, total: number): string {
  if (total === 0) return "0%";
  const pct = (part / total) * 100;
  if (pct < 0.1) return "<0.1%";
  if (pct > 99.9) return ">99.9%";
  return `${pct.toFixed(1)}%`;
}

export function truncateMiddle(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value;
  const half = Math.floor((maxLength - 3) / 2);
  return `${value.slice(0, half)}...${value.slice(-half)}`;
}
