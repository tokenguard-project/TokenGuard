interface EmptyStateProps {
  title: string;
  description: string;
  className?: string;
}

export function EmptyState({ title, description, className = "" }: EmptyStateProps) {
  return (
    <div
      className={`flex flex-col items-center justify-center rounded-lg border border-zinc-200 p-8 text-center dark:border-zinc-800 ${className}`}
    >
      <p className="text-sm font-medium text-zinc-500 dark:text-zinc-400">{title}</p>
      <p className="mt-1 max-w-md text-xs text-zinc-400 dark:text-zinc-500">{description}</p>
    </div>
  );
}
