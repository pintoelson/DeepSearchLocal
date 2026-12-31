"use client";

import { useEffect, useState } from "react";
import { Brain, Check, Eye, EyeOff, KeyRound, Server, X } from "lucide-react";
import type {
  ModelsResponse,
  ProviderConfig,
  ProviderId,
  ThinkingLevel,
} from "@/lib/types";

const THINKING_LEVELS: { id: ThinkingLevel; label: string }[] = [
  { id: "off", label: "Off" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

interface ProviderModalProps {
  open: boolean;
  modelsInfo: ModelsResponse | null;
  value: ProviderConfig;
  devMode: boolean;
  onClose: () => void;
  onSave: (next: ProviderConfig) => void;
}

export function ProviderModal({
  open,
  modelsInfo,
  value,
  devMode,
  onClose,
  onSave,
}: ProviderModalProps) {
  const [provider, setProvider] = useState<ProviderId>(value.provider);
  const [model, setModel] = useState(value.model);
  const [baseUrl, setBaseUrl] = useState(value.baseUrl || "");
  const [apiKey, setApiKey] = useState(value.apiKey || "");
  const [rememberKey, setRememberKey] = useState(Boolean(value.rememberKeyLocally));
  const [thinkingLevel, setThinkingLevel] = useState<ThinkingLevel>(
    value.thinkingLevel ?? modelsInfo?.default_thinking_level ?? "off"
  );
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    if (open) {
      setProvider(value.provider);
      setModel(value.model);
      setBaseUrl(value.baseUrl || "");
      setApiKey(value.apiKey || "");
      setRememberKey(Boolean(value.rememberKeyLocally));
      setThinkingLevel(
        value.thinkingLevel ?? modelsInfo?.default_thinking_level ?? "off"
      );
      setShowKey(false);
    }
  }, [open, value, modelsInfo?.default_thinking_level]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const presets = modelsInfo?.providers || [
    {
      id: "ollama" as const,
      label: devMode ? "Ollama (Local)" : "Local AI (Private)",
      requires_api_key: false,
      default_base_url: "http://localhost:11434",
      has_env_key: false,
      suggested_models: modelsInfo?.ollama_models || [
        "deepsearch-3b:latest",
        "qwen2.5:3b",
      ],
    },
    {
      id: "openrouter" as const,
      label: "OpenRouter",
      requires_api_key: true,
      default_base_url: "https://openrouter.ai/api/v1",
      has_env_key: false,
      suggested_models: [
        "meta-llama/llama-3.3-70b-instruct",
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4o-mini",
      ],
    },
    {
      id: "openai" as const,
      label: "OpenAI",
      requires_api_key: true,
      default_base_url: "https://api.openai.com/v1",
      has_env_key: false,
      suggested_models: ["gpt-4o-mini", "gpt-4o"],
    },
    {
      id: "anthropic" as const,
      label: "Anthropic",
      requires_api_key: true,
      default_base_url: "https://api.anthropic.com",
      has_env_key: false,
      suggested_models: ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
    },
    {
      id: "custom" as const,
      label: "Custom OpenAI-Compatible",
      requires_api_key: false,
      default_base_url: "http://localhost:8000/v1",
      has_env_key: false,
      suggested_models: [],
    },
  ];

  const activePreset = presets.find((p) => p.id === provider) || presets[0];

  const handleSelectProvider = (nextId: ProviderId) => {
    setProvider(nextId);
    const nextPreset = presets.find((p) => p.id === nextId);
    if (nextPreset) {
      setBaseUrl(nextPreset.default_base_url);
      if (nextId === "ollama") {
        setModel(
          modelsInfo?.default_model ||
            nextPreset.suggested_models[0] ||
            "deepsearch-3b:latest"
        );
      } else if (nextPreset.suggested_models.length > 0) {
        setModel(nextPreset.suggested_models[0]);
      }
    }
  };

  const ollamaThinkingSupport =
    provider === "ollama"
      ? modelsInfo?.ollama_thinking_support?.[model.trim()]
      : undefined;
  const thinkingUnsupported = ollamaThinkingSupport === false;
  const effectiveThinkingLevel: ThinkingLevel = thinkingUnsupported
    ? "off"
    : thinkingLevel;

  const handleApply = (e: React.FormEvent) => {
    e.preventDefault();
    onSave({
      provider,
      model: model.trim() || "deepsearch-3b:latest",
      baseUrl: baseUrl.trim() || activePreset.default_base_url,
      apiKey: apiKey.trim() || undefined,
      rememberKeyLocally: rememberKey,
      thinkingLevel: effectiveThinkingLevel,
    });
    onClose();
  };

  return (
    <div
      className="no-print fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onMouseDown={onClose}
    >
      <form
        onSubmit={handleApply}
        onMouseDown={(e) => e.stopPropagation()}
        className="w-full max-w-lg rounded-md border border-hairline bg-panel shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
          <div className="flex items-center gap-2">
            <Server className="h-4 w-4 text-accent" />
            <h2 className="text-xs font-semibold tracking-tight text-ink-primary">
              {devMode ? "Agent Harness Model & Provider" : "AI Model Settings"}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-ink-muted hover:bg-elevated hover:text-ink-primary"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-4">
          {/* Provider Grid */}
          <div>
            <label className="mb-1.5 block font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
              Inference Provider
            </label>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {presets.map((p) => {
                const selected = p.id === provider;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => handleSelectProvider(p.id)}
                    className={`flex items-center justify-between rounded border px-2.5 py-1.5 text-left text-xs transition-colors ${
                      selected
                        ? "border-accent bg-elevated text-ink-primary font-medium"
                        : "border-hairline bg-rail text-ink-secondary hover:text-ink-primary"
                    }`}
                  >
                    <span className="truncate">{p.label}</span>
                    {selected && <Check className="h-3 w-3 shrink-0 text-accent" />}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Model Selection */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label className="font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
                Model Identifier
              </label>
              {provider === "ollama" && (
                <span className="font-mono text-[10px] text-ink-muted">
                  Ollama:{" "}
                  <span
                    className={
                      modelsInfo?.ollama_status === "online"
                        ? "text-emerald-400"
                        : "text-amber-400"
                    }
                  >
                    {modelsInfo?.ollama_status || "unknown"}
                  </span>
                </span>
              )}
            </div>

            <input
              type="text"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="e.g. deepsearch-3b:latest"
              className="w-full rounded border border-hairline bg-rail px-3 py-1.5 font-mono text-xs text-ink-primary focus:border-accent focus:outline-none"
            />

            {activePreset.suggested_models.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {activePreset.suggested_models.map((suggested) => (
                  <button
                    key={suggested}
                    type="button"
                    onClick={() => setModel(suggested)}
                    className={`rounded border px-2 py-0.5 font-mono text-[10.5px] transition-colors ${
                      model === suggested
                        ? "border-accent/60 bg-accent/15 text-accent"
                        : "border-hairline bg-rail text-ink-secondary hover:text-ink-primary"
                    }`}
                  >
                    {suggested}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Base URL */}
          <div>
            <label className="mb-1.5 block font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
              Endpoint Base URL
            </label>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder={activePreset.default_base_url}
              className="w-full rounded border border-hairline bg-rail px-3 py-1.5 font-mono text-xs text-ink-primary focus:border-accent focus:outline-none"
            />
          </div>

          {/* Thinking / Reasoning Level */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label className="flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
                <Brain className="h-3 w-3" />
                <span>Thinking Level</span>
              </label>
              {provider === "ollama" && ollamaThinkingSupport !== undefined && (
                <span
                  className={`font-mono text-[10px] ${
                    ollamaThinkingSupport ? "text-emerald-400" : "text-ink-muted"
                  }`}
                >
                  {ollamaThinkingSupport
                    ? "Thinking supported"
                    : "Not supported by model"}
                </span>
              )}
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {THINKING_LEVELS.map((level) => {
                const selected = effectiveThinkingLevel === level.id;
                const disabled = thinkingUnsupported && level.id !== "off";
                return (
                  <button
                    key={level.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => setThinkingLevel(level.id)}
                    className={`rounded border px-2 py-1 text-xs transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                      selected
                        ? "border-accent bg-elevated font-medium text-ink-primary"
                        : "border-hairline bg-rail text-ink-secondary hover:text-ink-primary"
                    }`}
                  >
                    {level.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* API Key (only shown for cloud or custom providers) */}
          {provider !== "ollama" && (
            <div className="space-y-2 rounded border border-hairline bg-rail/70 p-3">
              <div className="flex items-center justify-between">
                <label className="flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-wider text-ink-muted">
                  <KeyRound className="h-3 w-3" />
                  <span>API Key</span>
                </label>
                {activePreset.has_env_key && (
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                    .env key available
                  </span>
                )}
              </div>

              <div className="relative flex items-center">
                <input
                  type={showKey ? "text" : "password"}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={
                    activePreset.has_env_key
                      ? "Leave blank to use .env key"
                      : "Enter API key..."
                  }
                  autoComplete="off"
                  className="w-full rounded border border-hairline bg-panel py-1.5 pl-3 pr-9 font-mono text-xs text-ink-primary focus:border-accent focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((prev) => !prev)}
                  className="absolute right-2 text-ink-muted hover:text-ink-primary"
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                >
                  {showKey ? (
                    <EyeOff className="h-3.5 w-3.5" />
                  ) : (
                    <Eye className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>

              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-ink-secondary">
                <input
                  type="checkbox"
                  checked={rememberKey}
                  onChange={(e) => setRememberKey(e.target.checked)}
                  className="h-3 w-3 accent-[#5b8def]"
                />
                <span>
                  Remember key in local app storage (never written to session reports or traces)
                </span>
              </label>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-hairline px-4 py-2.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-hairline bg-rail px-3 py-1 text-xs text-ink-secondary hover:text-ink-primary"
          >
            Cancel
          </button>
          <button
            type="submit"
            className="rounded bg-accent px-3 py-1 text-xs font-medium text-white hover:opacity-90"
          >
            Apply Configuration
          </button>
        </div>
      </form>
    </div>
  );
}
