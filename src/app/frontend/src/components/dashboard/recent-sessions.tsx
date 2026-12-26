import Link from "next/link";
import type { SessionSummary } from "@/lib/api";
import { formatDateTime, formatTokens } from "@/lib/format";
import { EmptyState } from "@/components/empty-state";

interface RecentSessionsProps {
  sessions: SessionSummary[];
}

export function RecentSessions({ sessions }: RecentSessionsProps) {
  if (sessions.length === 0) {
    return (
      <EmptyState
        title="No sessions imported yet"
        description="Configure a log directory in Settings to start monitoring."
        className="border-0 py-12"
      />
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-zinc-200 dark:border-zinc-800">
            <th className="px-4 py-3 text-left font-medium text-zinc-500">Session</th>
            <th className="px-4 py-3 text-left font-medium text-zinc-500">Status</th>
            <th className="px-4 py-3 text-left font-medium text-zinc-500">Started</th>
            <th className="px-4 py-3 text-right font-medium text-zinc-500">Tokens</th>
            <th className="px-4 py-3 text-right font-medium text-zinc-500">Findings</th>
          </tr>
        </thead>
        <tbody>
          {sessions.map((s) => (
            <tr
              key={s.id}
              className="border-b border-zinc-100 hover:bg-zinc-50 dark:border-zinc-900 dark:hover:bg-zinc-950"
            >
              <td className="px-4 py-3 align-top">
                <div className="min-w-[16rem] max-w-[24rem]">
                  <Link
                    href={`/sessions/${s.id}`}
                    className="line-clamp-1 text-sm font-medium text-blue-600 hover:underline dark:text-blue-400"
                    title={s.id}
                  >
                    {s.display_title}
                  </Link>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-500">
                    {s.source_label ? <span className="font-mono">{s.source_label}</span> : null}
                    <span>{s.turn_count === 1 ? "1 turn" : `${s.turn_count} turns`}</span>
                  </div>
                </div>
              </td>
              <td className="px-4 py-3">
                <span
                  className={`inline-block rounded-full px-2 py-0.5 text-xs font-medium ${
                    s.status === "running"
                      ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300"
                      : s.status === "failed"
                        ? "bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300"
                        : "bg-zinc-100 text-zinc-600 dark:bg-zinc-800 dark:text-zinc-400"
                  }`}
                >
                  {s.status || "unknown"}
                </span>
              </td>
              <td className="px-4 py-3 text-zinc-500">{formatDateTime(s.started_at)}</td>
              <td className="px-4 py-3 text-right tabular-nums">
                {formatTokens(s.total_tokens)}
              </td>
              <td className="px-4 py-3 text-right">{s.finding_count}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
