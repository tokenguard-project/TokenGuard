export function Header() {
  return (
    <header className="flex h-14 items-center justify-between border-b border-zinc-200 bg-white px-6 dark:border-zinc-800 dark:bg-black">
      <h1 className="text-sm font-medium text-zinc-500 dark:text-zinc-400">
        Token 成本诊断台
      </h1>
      <span className="text-xs text-zinc-400">v0.1.0</span>
    </header>
  );
}
