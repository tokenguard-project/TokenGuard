import { cn } from "@/lib/utils";

interface StatCardProps {
  title: string;
  value: string;
  subtitle?: string;
  variant?: "default" | "warning" | "danger";
}

export function StatCard({ title, value, subtitle, variant = "default" }: StatCardProps) {
  return (
    <div className="rounded-lg border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950 hover:shadow-md transition-shadow">
      <p className="text-sm font-medium text-zinc-500 dark:text-zinc-400">{title}</p>
      <p
        className={cn(
          "mt-1 text-3xl font-extrabold tracking-tight",
          variant === "default" && "text-blue-600 dark:text-blue-400 font-mono",
          variant === "warning" && "text-amber-600 dark:text-amber-500 font-mono",
          variant === "danger" && "text-red-600 dark:text-red-500 font-mono",
        )}
      >
        {value}
      </p>
      {subtitle && (
        <p className="mt-1 text-xs font-medium text-zinc-400 dark:text-zinc-500">{subtitle}</p>
      )}
    </div>
  );
}
