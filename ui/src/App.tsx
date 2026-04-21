import { useState, useEffect } from "react";
import { Moon, Sun } from "lucide-react";
import { ChatPage } from "@/components/ChatPage";

export default function App() {
  const [dark, setDark] = useState(() =>
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches,
  );

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <header className="h-14 shrink-0 border-b border-[var(--color-border)]/40 flex items-center justify-between px-6 bg-[var(--color-bg-primary)]/70 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          {/* Gemma diamond icon */}
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-[var(--color-accent-primary)] to-[var(--color-accent-secondary)] flex items-center justify-center shadow-sm">
            <svg viewBox="0 0 24 24" className="w-4 h-4 text-white" fill="currentColor">
              <path d="M12 2L2 12l10 10 10-10L12 2zm0 3.5L18.5 12 12 18.5 5.5 12 12 5.5z" />
            </svg>
          </div>
          <div>
            <h1 className="text-sm font-semibold text-[var(--color-text-heading)] leading-tight">
              Gemma Edge
            </h1>
            <p className="text-[11px] text-[var(--color-text-muted)] leading-tight">
              Gemma 4 E4B &middot; CPU Inference
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-emerald-600 dark:text-emerald-400 bg-emerald-50 dark:bg-emerald-950/40 px-2.5 py-1 rounded-full border border-emerald-200 dark:border-emerald-800/40">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            Local
          </span>
          <button
            onClick={() => setDark((d) => !d)}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-[var(--color-text-muted)] hover:bg-[var(--color-bg-secondary)] transition-colors"
          >
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Chat */}
      <ChatPage />
    </div>
  );
}
