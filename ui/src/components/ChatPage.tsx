import { useState, useRef, useEffect, useCallback } from "react";
import { Cpu, Zap, Code, Settings2, ShieldAlert } from "lucide-react";
import { MessageBubble, type Message, type RoutingInfo } from "./MessageBubble";
import { ChatInput } from "./ChatInput";
import {
  SettingsPanel,
  DEFAULT_SETTINGS,
  type InferenceSettings,
} from "./SettingsPanel";

const THINK_OPEN = "<|channel>thought\n";
const THINK_CLOSE = "<channel|>";

const SUGGESTIONS = [
  { icon: Cpu, text: "Explain how edge AI inference works" },
  { icon: Code, text: "Write a Python function to parse JSON logs" },
  { icon: Zap, text: "What makes Gemma 4 efficient on CPU?" },
  {
    icon: ShieldAlert,
    text: "Architect a real-time fraud detection system for 10M daily transactions",
  },
];

/**
 * Streaming parser for thinking mode.
 * Detects `<|channel>thought\n...<channel|>` blocks inline in streamed content.
 * Transparently passes through content when no thinking prefix is present,
 * so it is safe to always engage regardless of routing decision.
 */
function createThinkingParser() {
  let phase: "detecting" | "thinking" | "response" | "no-thinking" =
    "detecting";
  let raw = "";

  return {
    feed(delta: string): { thinking: string; content: string } {
      raw += delta;

      if (phase === "detecting") {
        if (raw.length < THINK_OPEN.length) {
          if (THINK_OPEN.startsWith(raw)) {
            return { thinking: "", content: "" };
          }
          phase = "no-thinking";
          return { thinking: "", content: raw };
        }
        if (raw.startsWith(THINK_OPEN)) {
          phase = "thinking";
        } else {
          phase = "no-thinking";
          return { thinking: "", content: raw };
        }
      }

      if (phase === "no-thinking") {
        return { thinking: "", content: raw };
      }

      if (phase === "thinking") {
        const closeIdx = raw.indexOf(THINK_CLOSE, THINK_OPEN.length);
        if (closeIdx === -1) {
          return { thinking: raw.slice(THINK_OPEN.length), content: "" };
        }
        phase = "response";
        return {
          thinking: raw.slice(THINK_OPEN.length, closeIdx),
          content: raw.slice(closeIdx + THINK_CLOSE.length),
        };
      }

      const closeIdx = raw.indexOf(THINK_CLOSE, THINK_OPEN.length);
      return {
        thinking: raw.slice(THINK_OPEN.length, closeIdx),
        content: raw.slice(closeIdx + THINK_CLOSE.length),
      };
    },
  };
}

const MAX_RESUME_ATTEMPTS = 3;

type ThinkingParser = ReturnType<typeof createThinkingParser>;

/**
 * Consume an SSE response body, feeding deltas to the thinking parser
 * and updating messages. Handles named `event: stream_id` and `event: routing`
 * events. Returns stream state for resume decisions.
 */
async function consumeSSEStream(
  res: Response,
  parser: ThinkingParser,
  setMessages: React.Dispatch<React.SetStateAction<Message[]>>,
  state: { streamId: string | null; cursor: number; routing: RoutingInfo | null },
): Promise<{ done: boolean }> {
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let namedEvent: "stream_id" | "routing" | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) return { done: false };

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      const trimmed = line.trim();

      if (trimmed === "event: stream_id") {
        namedEvent = "stream_id";
        continue;
      }
      if (trimmed === "event: routing") {
        namedEvent = "routing";
        continue;
      }

      if (!trimmed.startsWith("data: ")) continue;
      const payload = trimmed.slice(6);

      if (namedEvent === "stream_id") {
        namedEvent = null;
        try {
          const meta = JSON.parse(payload);
          state.streamId = meta.stream_id;
        } catch {
          // skip
        }
        continue;
      }

      if (namedEvent === "routing") {
        namedEvent = null;
        try {
          const routing = JSON.parse(payload) as RoutingInfo;
          state.routing = routing;
          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = { ...copy[copy.length - 1], routing };
            return copy;
          });
        } catch {
          // skip
        }
        continue;
      }

      if (payload === "[DONE]") return { done: true };

      state.cursor++;

      try {
        const data = JSON.parse(payload);
        const delta = data.choices?.[0]?.delta?.content;
        if (delta) {
          const result = parser.feed(delta);
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            copy[copy.length - 1] = {
              ...last,
              thinking: result.thinking || last.thinking,
              content: result.content,
            };
            return copy;
          });
        }
      } catch {
        // skip malformed chunks
      }
    }
  }
}

export function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [settings, setSettings] = useState<InferenceSettings>(() => {
    try {
      const saved = localStorage.getItem("gemma-edge-settings");
      if (!saved) return DEFAULT_SETTINGS;
      const parsed = JSON.parse(saved);
      // Migrate legacy `thinking: boolean` → depthMode
      if ("thinking" in parsed && !("depthMode" in parsed)) {
        parsed.depthMode = parsed.thinking ? "on" : "auto";
        delete parsed.thinking;
      }
      return { ...DEFAULT_SETTINGS, ...parsed };
    } catch {
      return DEFAULT_SETTINGS;
    }
  });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSettingsChange = useCallback((s: InferenceSettings) => {
    setSettings(s);
    localStorage.setItem("gemma-edge-settings", JSON.stringify(s));
  }, []);

  const handleSend = useCallback(
    async (content: string) => {
      const userMsg: Message = { role: "user", content };
      const assistantMsg: Message = { role: "assistant", content: "" };
      const updated = [...messages, userMsg, assistantMsg];
      setMessages(updated);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      // Always create parser — it passes through content unchanged when no
      // thinking prefix is detected, so it's safe regardless of routing.
      const parser = createThinkingParser();
      const state = {
        streamId: null as string | null,
        cursor: 0,
        routing: null as RoutingInfo | null,
      };

      try {
        const chatMessages = updated
          .filter((m) => m.content)
          .map(({ role, content }) => ({ role, content }));

        const apiMessages = settings.systemPrompt
          ? [
              { role: "system", content: settings.systemPrompt },
              ...chatMessages,
            ]
          : chatMessages;

        const res = await fetch("/api/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: "gemma-4-e4b",
            messages: apiMessages,
            max_tokens: settings.maxTokens,
            temperature: settings.temperature,
            top_p: settings.topP,
            top_k: settings.topK,
            repeat_penalty: settings.repeatPenalty,
            stream: true,
            routing_mode: settings.routingMode,
            depth_mode: settings.depthMode,
          }),
          signal: controller.signal,
        });

        if (!res.ok) {
          const err = await res.text();
          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = {
              role: "assistant",
              content: `Error: ${res.status} — ${err}`,
            };
            return copy;
          });
          setIsStreaming(false);
          return;
        }

        const result = await consumeSSEStream(res, parser, setMessages, state);
        if (result.done) return;

        for (let attempt = 0; attempt < MAX_RESUME_ATTEMPTS; attempt++) {
          if (!state.streamId || controller.signal.aborted) break;

          const resumeRes = await fetch(
            `/api/v1/chat/stream/${state.streamId}`,
            {
              headers: { "X-Stream-Cursor": String(state.cursor) },
              signal: controller.signal,
            },
          );

          if (!resumeRes.ok) break;

          const resumeResult = await consumeSSEStream(
            resumeRes,
            parser,
            setMessages,
            state,
          );
          if (resumeResult.done) return;
        }
      } catch (e) {
        if ((e as Error).name !== "AbortError") {
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            if (last && !last.content && !last.thinking) {
              const copy = [...prev];
              copy[copy.length - 1] = {
                role: "assistant",
                content: `Error: ${(e as Error).message}`,
              };
              return copy;
            }
            return prev;
          });
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [messages, settings],
  );

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const hasCustomSettings =
    JSON.stringify(settings) !== JSON.stringify(DEFAULT_SETTINGS);

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto">
        <div className="max-w-3xl mx-auto px-6 py-8">
          {messages.length === 0 ? (
            <EmptyState onSelect={handleSend} />
          ) : (
            <>
              {messages.map((msg, i) => (
                <MessageBubble
                  key={i}
                  message={msg}
                  isStreaming={isStreaming && i === messages.length - 1}
                />
              ))}
              <div ref={bottomRef} />
            </>
          )}
        </div>
      </div>

      {/* Input */}
      <div className="shrink-0 border-t border-[var(--color-border)]/40 bg-[var(--color-bg-primary)]">
        <div className="max-w-3xl mx-auto px-6 py-4">
          <div className="flex items-end gap-2">
            <div className="flex-1">
              <ChatInput
                onSend={handleSend}
                isStreaming={isStreaming}
                onStop={handleStop}
              />
            </div>
            <button
              onClick={() => setSettingsOpen(true)}
              className="relative w-9 h-9 mb-[1px] rounded-xl flex items-center justify-center text-[var(--color-text-muted)] hover:bg-[var(--color-bg-secondary)] hover:text-[var(--color-text-primary)] border border-[var(--color-border)] transition-colors shrink-0"
              title="Inference Settings"
            >
              <Settings2 className="w-4 h-4" />
              {hasCustomSettings && (
                <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-[var(--color-accent-primary)]" />
              )}
            </button>
          </div>
          <p className="text-center text-[11px] text-[var(--color-text-muted)] mt-2">
            Gemma 4 E4B on CPU · escalation via Databricks AI Gateway (OBO)
          </p>
        </div>
      </div>

      <SettingsPanel
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        onChange={handleSettingsChange}
      />
    </div>
  );
}

function EmptyState({ onSelect }: { onSelect: (text: string) => void }) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center">
      <div className="relative mb-8">
        <div className="w-24 h-24 rounded-full bg-gradient-to-br from-[var(--color-accent-primary)]/15 to-[var(--color-accent-secondary)]/10 blur-2xl absolute inset-0" />
        <div className="relative w-24 h-24 rounded-full bg-gradient-to-br from-[var(--color-accent-primary)] to-[var(--color-accent-secondary)] flex items-center justify-center shadow-lg shadow-[var(--color-accent-primary)]/20">
          <svg
            viewBox="0 0 24 24"
            className="w-10 h-10 text-white"
            fill="currentColor"
          >
            <path d="M12 2L2 12l10 10 10-10L12 2zm0 3.5L18.5 12 12 18.5 5.5 12 12 5.5z" />
          </svg>
        </div>
      </div>

      <h2 className="text-2xl font-bold text-[var(--color-text-heading)] tracking-tight mb-2">
        What can I help you with?
      </h2>
      <p className="text-sm text-[var(--color-text-muted)] mb-8 max-w-md">
        Gemma 4 E4B on CPU for fast queries, with automatic escalation to
        Claude Sonnet via AI Gateway for complex ones — governed per-user by
        Unity Catalog.
      </p>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-lg">
        {SUGGESTIONS.map(({ icon: Icon, text }) => (
          <button
            key={text}
            onClick={() => onSelect(text)}
            className="flex items-start gap-3 text-left px-4 py-3.5 rounded-xl border border-[var(--color-border)] bg-[var(--color-bg-primary)] hover:border-[var(--color-accent-primary)]/30 hover:shadow-lg hover:-translate-y-0.5 transition-all duration-200 group"
          >
            <Icon className="w-4 h-4 mt-0.5 text-[var(--color-text-muted)] group-hover:text-[var(--color-accent-primary)] transition-colors shrink-0" />
            <span className="text-sm text-[var(--color-text-primary)]">
              {text}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
