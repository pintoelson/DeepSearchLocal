"use client";

import type { RefObject } from "react";
import { ArrowUp, Brain, Cpu, SlidersHorizontal, Square } from "lucide-react";
import type { ProviderConfig } from "@/lib/types";

interface ComposerBarProps {
  inputRef: RefObject<HTMLTextAreaElement>;
  prompt: string;
  onPromptChange: (value: string) => void;
  maxIterations: number;
  onMaxIterationsChange: (value: number) => void;
  retainCollection: boolean;
  onRetainCollectionChange: (value: boolean) => void;
  providerConfig: ProviderConfig;
  isStreaming: boolean;
  devMode: boolean;
  onSubmit: () => void;
  onStop: () => void;
  onOpenProviderModal: () => void;
}

function formatCustomerModelLabel(config: ProviderConfig): string {
  const providerLabels: Record<ProviderConfig["provider"], string> = {
    ollama: "Local AI",
    openrouter: "OpenRouter",
    openai: "OpenAI",
    anthropic: "Anthropic",
    custom: "Custom AI",
  };
  return `${providerLabels[config.provider]} · ${config.model}`;
}

export function ComposerBar({
  inputRef,
  prompt,
  onPromptChange,
  maxIterations,
  onMaxIterationsChange,
  retainCollection,
  onRetainCollectionChange,
  providerConfig,
  isStreaming,
  devMode,
  onSubmit,
  onStop,
  onOpenProviderModal,
}: ComposerBarProps) {
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (!isStreaming && prompt.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <div className="no-print shrink-0 border-t border-hairline bg-rail px-4 py-3">
      <div className="mx-auto max-w-[820px] rounded-md border border-hairline bg-panel focus-within:border-accent/60">
        <textarea
          ref={inputRef}
          rows={2}
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isStreaming}
          placeholder={
            devMode
              ? "Ask DeepSearch-Local to investigate a topic... (Ctrl+Enter to run)"
              : "Ask a research question..."
          }
          className="w-full resize-none bg-transparent px-3.5 pt-2.5 pb-1.5 text-[13px] text-ink-primary placeholder:text-ink-muted focus:outline-none disabled:opacity-60"
        />

        {/* Bottom Control Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline/70 px-2.5 py-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {/* Model & Provider Picker Pill */}
            <button
              type="button"
              onClick={onOpenProviderModal}
              disabled={isStreaming}
              className={`inline-flex h-6 items-center gap-1.5 rounded border border-hairline bg-rail px-2 text-[11px] text-ink-secondary transition-colors hover:border-accent/50 hover:text-ink-primary disabled:opacity-50 ${
                devMode ? "font-mono" : ""
              }`}
              title={
                devMode
                  ? "Configure local Ollama or cloud LLM provider"
                  : "Choose AI model"
              }
            >
              <Cpu className="h-3 w-3 text-accent" />
              <span className="max-w-[220px] truncate">
                {devMode
                  ? `${providerConfig.provider} / ${providerConfig.model}`
                  : formatCustomerModelLabel(providerConfig)}
              </span>
            </button>

            {/* Thinking Level Indicator Pill */}
            <button
              type="button"
              onClick={onOpenProviderModal}
              disabled={isStreaming}
              className={`inline-flex h-6 items-center gap-1 rounded border border-hairline bg-rail px-2 text-[11px] transition-colors hover:border-accent/50 hover:text-ink-primary disabled:opacity-50 ${
                (providerConfig.thinkingLevel ?? "off") !== "off"
                  ? "border-accent/40 text-accent"
                  : "text-ink-secondary"
              } ${devMode ? "font-mono" : ""}`}
              title="Configure model thinking / reasoning level"
            >
              <Brain className="h-3 w-3" />
              <span>
                Think:{" "}
                {(providerConfig.thinkingLevel ?? "off").charAt(0).toUpperCase() +
                  (providerConfig.thinkingLevel ?? "off").slice(1)}
              </span>
            </button>

            {/* Reflection Depth Selector */}
            <label
              className={`inline-flex h-6 items-center gap-1.5 rounded border border-hairline bg-rail px-2 text-[11px] text-ink-secondary ${
                devMode ? "font-mono" : ""
              }`}
            >
              <SlidersHorizontal className="h-3 w-3 text-ink-muted" />
              <span>Depth</span>
              <select
                value={maxIterations}
                onChange={(e) => onMaxIterationsChange(Number(e.target.value))}
                disabled={isStreaming}
                className="bg-transparent text-ink-primary focus:outline-none"
              >
                {devMode ? (
                  <>
                    <option value={0} className="bg-panel">
                      0 (Single-pass)
                    </option>
                    <option value={1} className="bg-panel">
                      1 (Standard)
                    </option>
                    <option value={2} className="bg-panel">
                      2 (Deep)
                    </option>
                    <option value={3} className="bg-panel">
                      3 (Thorough)
                    </option>
                    <option value={5} className="bg-panel">
                      5 (Max)
                    </option>
                  </>
                ) : (
                  <>
                    <option value={0} className="bg-panel">
                      Quick
                    </option>
                    <option value={1} className="bg-panel">
                      Standard
                    </option>
                    {maxIterations === 2 && (
                      <option value={2} className="bg-panel">
                        Standard+
                      </option>
                    )}
                    <option value={3} className="bg-panel">
                      Deep
                    </option>
                    {maxIterations === 5 && (
                      <option value={5} className="bg-panel">
                        Max
                      </option>
                    )}
                  </>
                )}
              </select>
            </label>

            {/* Retain Qdrant Collection */}
            {devMode && (
              <label className="inline-flex h-6 cursor-pointer items-center gap-1.5 rounded border border-hairline bg-rail px-2 font-mono text-[11px] text-ink-secondary select-none hover:text-ink-primary">
                <input
                  type="checkbox"
                  checked={retainCollection}
                  onChange={(e) => onRetainCollectionChange(e.target.checked)}
                  disabled={isStreaming}
                  className="h-3 w-3 accent-[#5b8def]"
                />
                <span>Retain RAG</span>
              </label>
            )}
          </div>

          <div className="flex items-center gap-2">
            {isStreaming ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex h-6 items-center gap-1.5 rounded border border-rose-500/40 bg-rose-500/15 px-2.5 text-[11.5px] font-medium text-rose-300 transition-colors hover:bg-rose-500/25"
              >
                <Square className="h-2.5 w-2.5 fill-current" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={onSubmit}
                disabled={!prompt.trim()}
                className="inline-flex h-6 items-center gap-1 rounded bg-accent px-2.5 text-[11.5px] font-medium text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <span>{devMode ? "Run" : "Research"}</span>
                <ArrowUp className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
