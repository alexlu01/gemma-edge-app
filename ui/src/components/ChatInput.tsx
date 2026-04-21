import { useRef, useCallback, type KeyboardEvent } from "react";
import { ArrowUp, Square } from "lucide-react";

interface Props {
  onSend: (content: string) => void;
  isStreaming: boolean;
  onStop: () => void;
}

export function ChatInput({ onSend, isStreaming, onStop }: Props) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const resize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, []);

  const submit = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    const val = el.value.trim();
    if (!val || isStreaming) return;
    onSend(val);
    el.value = "";
    el.style.height = "auto";
  }, [isStreaming, onSend]);

  const handleKey = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submit();
      }
    },
    [submit],
  );

  return (
    <div className="relative rounded-2xl border border-[var(--color-border)] bg-[var(--color-bg-primary)] shadow-sm focus-within:border-[var(--color-accent-primary)]/40 focus-within:shadow-lg focus-within:shadow-[var(--color-accent-primary)]/[0.06] transition-all duration-200">
      <textarea
        ref={textareaRef}
        onInput={resize}
        onKeyDown={handleKey}
        placeholder="Send a message..."
        rows={1}
        className="w-full px-5 pt-4 pb-14 text-[14px] bg-transparent resize-none outline-none text-[var(--color-text-primary)] placeholder:text-[var(--color-text-muted)]"
      />
      <div className="absolute bottom-3 left-5 right-3 flex items-center justify-between">
        <span className="text-[11px] text-[var(--color-text-muted)]">
          <kbd className="px-1.5 py-0.5 rounded border border-[var(--color-border)] text-[10px] font-mono">
            Enter
          </kbd>{" "}
          to send &middot;{" "}
          <kbd className="px-1.5 py-0.5 rounded border border-[var(--color-border)] text-[10px] font-mono">
            Shift+Enter
          </kbd>{" "}
          for newline
        </span>
        {isStreaming ? (
          <button
            onClick={onStop}
            className="w-9 h-9 rounded-xl bg-red-500 text-white flex items-center justify-center hover:bg-red-600 transition-colors"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : (
          <button
            onClick={submit}
            className="w-9 h-9 rounded-xl bg-[var(--color-accent-primary)] text-white flex items-center justify-center hover:opacity-90 transition-opacity disabled:bg-[var(--color-bg-tertiary)] disabled:text-[var(--color-text-muted)]"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        )}
      </div>
    </div>
  );
}
