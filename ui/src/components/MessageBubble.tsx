import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Sparkles, ChevronRight, Brain, Cpu, Cloud } from "lucide-react";

export interface RoutingInfo {
  tier: "local" | "escalate";
  depth: "quick" | "deep";
  reason: string;
  model: string;
  source: string;
}

export interface Message {
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  routing?: RoutingInfo;
}

interface Props {
  message: Message;
  isStreaming?: boolean;
}

function ThinkingBlock({ thinking }: { thinking: string }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="mb-3">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 text-[12px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] transition-colors"
      >
        <ChevronRight
          className={`w-3.5 h-3.5 transition-transform ${expanded ? "rotate-90" : ""}`}
        />
        <Brain className="w-3.5 h-3.5" />
        <span>Thinking</span>
      </button>
      {expanded && (
        <div className="mt-2 pl-5 border-l-2 border-[var(--color-accent-primary)]/30">
          <div className="chat-prose text-[13px] text-[var(--color-text-muted)] leading-[1.6]">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {thinking}
            </ReactMarkdown>
          </div>
        </div>
      )}
    </div>
  );
}

function RoutingBadge({ routing }: { routing: RoutingInfo }) {
  const isLocal = routing.tier === "local";
  const Icon = isLocal ? Cpu : Cloud;
  const label = isLocal ? "Gemma 4 E4B" : routing.model;
  const sublabel = routing.depth === "deep" ? "thinking" : null;

  return (
    <span
      title={routing.reason}
      className={`inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-md border ${
        isLocal
          ? "bg-[var(--color-bg-tertiary)] text-[var(--color-text-muted)] border-[var(--color-border)]"
          : "bg-[var(--color-accent-primary)]/10 text-[var(--color-accent-primary)] border-[var(--color-accent-primary)]/30"
      }`}
    >
      <Icon className="w-3 h-3" />
      <span>{label}</span>
      {sublabel && <span className="opacity-70">· {sublabel}</span>}
    </span>
  );
}

export function MessageBubble({ message, isStreaming }: Props) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end mb-4">
        <div className="max-w-[80%]">
          <div className="rounded-2xl rounded-br-md bg-[var(--color-accent-primary)] text-white px-4 py-2.5 shadow-sm">
            <p className="whitespace-pre-wrap text-[14px] leading-[1.6]">
              {message.content}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const isThinking = isStreaming && !message.content && !!message.thinking;

  return (
    <div className="flex items-start gap-3 mb-4">
      <div className="w-8 h-8 rounded-full bg-gradient-to-br from-[var(--color-accent-primary)] to-[var(--color-accent-secondary)] flex items-center justify-center shadow-sm mt-0.5 shrink-0">
        <Sparkles className="h-4 w-4 text-white" />
      </div>
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xs font-semibold text-[var(--color-text-heading)]">
            {message.routing?.tier === "escalate" ? "Claude" : "Gemma"}
          </span>
          {message.routing && <RoutingBadge routing={message.routing} />}
        </div>
        <div className="chat-prose text-[var(--color-text-primary)] text-[14px] leading-[1.7]">
          {message.thinking && !isThinking && (
            <ThinkingBlock thinking={message.thinking} />
          )}
          {isThinking ? (
            <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)] text-[13px]">
              <Brain className="w-3.5 h-3.5 animate-pulse" />
              Thinking...
            </span>
          ) : message.content ? (
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {message.content}
            </ReactMarkdown>
          ) : isStreaming ? (
            <span className="inline-flex gap-1 items-center text-[var(--color-text-muted)]">
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--color-text-muted)] animate-bounce [animation-delay:0ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--color-text-muted)] animate-bounce [animation-delay:150ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--color-text-muted)] animate-bounce [animation-delay:300ms]" />
            </span>
          ) : null}
        </div>
      </div>
    </div>
  );
}
