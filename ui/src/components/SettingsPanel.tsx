import { X } from "lucide-react";

export const DEFAULT_SYSTEM_PROMPT =
  "You are a helpful assistant running as Gemma 4 E4B on CPU. " +
  "Be concise and direct. Avoid unnecessary preamble or filler. " +
  "Use markdown formatting when it aids readability. " +
  "If a question is ambiguous, give the most likely answer rather than listing every possibility.";

export type RoutingMode = "auto" | "local_only" | "always_escalate";
export type DepthMode = "auto" | "off" | "on";

export interface InferenceSettings {
  maxTokens: number;
  temperature: number;
  topP: number;
  topK: number;
  repeatPenalty: number;
  systemPrompt: string;
  routingMode: RoutingMode;
  depthMode: DepthMode;
}

export const DEFAULT_SETTINGS: InferenceSettings = {
  maxTokens: 1024,
  temperature: 0.7,
  topP: 0.9,
  topK: 40,
  repeatPenalty: 1.1,
  systemPrompt: DEFAULT_SYSTEM_PROMPT,
  routingMode: "auto",
  depthMode: "auto",
};

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
}: SliderRowProps) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <label className="text-[13px] font-medium text-[var(--color-text-primary)]">
          {label}
        </label>
        <span className="text-[13px] tabular-nums font-mono text-[var(--color-text-muted)] bg-[var(--color-bg-tertiary)] px-2 py-0.5 rounded">
          {format ? format(value) : value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 rounded-full appearance-none cursor-pointer accent-slider bg-[var(--color-bg-tertiary)]"
      />
      <div className="flex justify-between text-[10px] text-[var(--color-text-muted)]">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

interface SelectRowProps<T extends string> {
  label: string;
  description: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}

function SelectRow<T extends string>({
  label,
  description,
  value,
  options,
  onChange,
}: SelectRowProps<T>) {
  return (
    <div className="space-y-2">
      <div>
        <label className="text-[13px] font-medium text-[var(--color-text-primary)]">
          {label}
        </label>
        <p className="text-[11px] text-[var(--color-text-muted)] mt-0.5">
          {description}
        </p>
      </div>
      <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[var(--color-bg-tertiary)] border border-[var(--color-border)]">
        {options.map((opt) => (
          <button
            key={opt.value}
            onClick={() => onChange(opt.value)}
            className={`text-[12px] font-medium py-1.5 rounded-md transition-colors ${
              value === opt.value
                ? "bg-[var(--color-bg-primary)] text-[var(--color-text-heading)] shadow-sm"
                : "text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  );
}

interface Props {
  open: boolean;
  onClose: () => void;
  settings: InferenceSettings;
  onChange: (s: InferenceSettings) => void;
}

export function SettingsPanel({ open, onClose, settings, onChange }: Props) {
  if (!open) return null;

  const update = <K extends keyof InferenceSettings>(
    key: K,
    value: InferenceSettings[K],
  ) => onChange({ ...settings, [key]: value });

  const isDefault =
    JSON.stringify(settings) === JSON.stringify(DEFAULT_SETTINGS);

  return (
    <>
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-black/20 dark:bg-black/40 z-40 backdrop-blur-[2px]"
        onClick={onClose}
      />

      {/* Panel */}
      <div className="fixed right-0 top-0 bottom-0 w-80 bg-[var(--color-bg-primary)] border-l border-[var(--color-border)] z-50 shadow-2xl flex flex-col animate-slide-in">
        {/* Header */}
        <div className="flex items-center justify-between px-5 h-14 border-b border-[var(--color-border)]/40 shrink-0">
          <h2 className="text-sm font-semibold text-[var(--color-text-heading)]">
            Inference Settings
          </h2>
          <button
            onClick={onClose}
            className="w-8 h-8 rounded-lg flex items-center justify-center text-[var(--color-text-muted)] hover:bg-[var(--color-bg-secondary)] transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Settings */}
        <div className="flex-1 overflow-y-auto px-5 py-5 space-y-6">
          <SelectRow<RoutingMode>
            label="Routing"
            description="Where requests are handled. Auto lets the classifier decide."
            value={settings.routingMode}
            options={[
              { value: "auto", label: "Auto" },
              { value: "local_only", label: "Local" },
              { value: "always_escalate", label: "Escalate" },
            ]}
            onChange={(v) => update("routingMode", v)}
          />

          <SelectRow<DepthMode>
            label="Depth"
            description="Engage step-by-step reasoning. Auto defers to the classifier."
            value={settings.depthMode}
            options={[
              { value: "auto", label: "Auto" },
              { value: "off", label: "Off" },
              { value: "on", label: "On" },
            ]}
            onChange={(v) => update("depthMode", v)}
          />

          <div className="border-t border-[var(--color-border)]/40" />

          <SliderRow
            label="Max Tokens"
            value={settings.maxTokens}
            min={64}
            max={4096}
            step={64}
            onChange={(v) => update("maxTokens", v)}
          />
          <SliderRow
            label="Temperature"
            value={settings.temperature}
            min={0}
            max={2}
            step={0.05}
            onChange={(v) => update("temperature", v)}
            format={(v) => v.toFixed(2)}
          />
          <SliderRow
            label="Top P"
            value={settings.topP}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => update("topP", v)}
            format={(v) => v.toFixed(2)}
          />
          <SliderRow
            label="Top K"
            value={settings.topK}
            min={0}
            max={500}
            step={1}
            onChange={(v) => update("topK", v)}
          />
          <SliderRow
            label="Repeat Penalty"
            value={settings.repeatPenalty}
            min={1}
            max={2}
            step={0.05}
            onChange={(v) => update("repeatPenalty", v)}
            format={(v) => v.toFixed(2)}
          />

          {/* System Prompt */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-[13px] font-medium text-[var(--color-text-primary)]">
                System Prompt
              </label>
              {settings.systemPrompt !== DEFAULT_SYSTEM_PROMPT && (
                <button
                  onClick={() => update("systemPrompt", DEFAULT_SYSTEM_PROMPT)}
                  className="text-[11px] text-[var(--color-accent-primary)] hover:underline"
                >
                  Reset
                </button>
              )}
            </div>
            <textarea
              value={settings.systemPrompt}
              onChange={(e) => update("systemPrompt", e.target.value)}
              rows={4}
              className="w-full text-[13px] leading-relaxed px-3 py-2 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-secondary)] text-[var(--color-text-primary)] placeholder:text-[var(--color-text-muted)] resize-none outline-none focus:border-[var(--color-accent-primary)]/40 transition-colors"
              placeholder="Enter a system prompt..."
            />
          </div>

          <p className="text-[11px] text-[var(--color-text-muted)] leading-relaxed">
            Routing sends simple queries to local Gemma and complex ones to a
            governed Model Serving endpoint through AI Gateway. Depth engages
            thinking mode for multi-step reasoning.
          </p>
        </div>

        {/* Footer */}
        <div className="shrink-0 px-5 py-4 border-t border-[var(--color-border)]/40">
          <button
            onClick={() => onChange({ ...DEFAULT_SETTINGS })}
            disabled={isDefault}
            className="w-full text-[13px] font-medium py-2 rounded-lg border border-[var(--color-border)] text-[var(--color-text-primary)] hover:bg-[var(--color-bg-secondary)] transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            Reset to Defaults
          </button>
        </div>
      </div>
    </>
  );
}
