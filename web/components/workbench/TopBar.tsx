"use client";

import {
  Activity,
  Code2,
  Download,
  FileText,
  Moon,
  PanelLeft,
  PanelRight,
  Printer,
  Sun,
} from "lucide-react";

interface TopBarProps {
  topic: string;
  isStreaming: boolean;
  activeNodeLabel: string;
  devMode: boolean;
  onToggleDevMode: () => void;
  readingTheme: "obsidian" | "paper";
  onToggleReadingTheme: () => void;
  leftOpen: boolean;
  onToggleLeft: () => void;
  rightOpen: boolean;
  onToggleRight: () => void;
  hasReport: boolean;
  traceUrl: string | null;
  onOpenTrace: () => void;
  onExportMarkdown: () => void;
  onPrintPdf: () => void;
}

export function TopBar({
  topic,
  isStreaming,
  activeNodeLabel,
  devMode,
  onToggleDevMode,
  readingTheme,
  onToggleReadingTheme,
  leftOpen,
  onToggleLeft,
  rightOpen,
  onToggleRight,
  hasReport,
  traceUrl,
  onOpenTrace,
  onExportMarkdown,
  onPrintPdf,
}: TopBarProps) {
  return (
    <header className="no-print flex h-10 shrink-0 items-center justify-between border-b border-hairline bg-rail px-3 select-none">
      {/* Left: Brand + Sidebar Toggle + Session Breadcrumb */}
      <div className="flex min-w-0 items-center gap-2">
        <button
          type="button"
          onClick={onToggleLeft}
          title="Toggle Sidebar (Ctrl+B)"
          className={`flex h-7 w-7 items-center justify-center rounded border text-ink-secondary transition-colors ${
            leftOpen
              ? "border-hairline bg-elevated text-ink-primary"
              : "border-transparent hover:bg-elevated hover:text-ink-primary"
          }`}
        >
          <PanelLeft className="h-3.5 w-3.5" />
        </button>

        <div className="flex items-center gap-1.5 pl-1">
          <span className="h-2 w-2 rounded-sm bg-accent" />
          <span className="text-xs font-semibold tracking-tight text-ink-primary">
            DeepSearch-Local
          </span>
        </div>

        <span className="text-ink-muted">/</span>

        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-3.5 w-3.5 shrink-0 text-ink-muted" />
          <span className="truncate text-xs text-ink-secondary max-w-[360px]">
            {topic || "Untitled Research Session"}
          </span>
        </div>

        {isStreaming && (
          <span
            className={`ml-2 inline-flex items-center gap-1.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-300 ${
              devMode ? "font-mono" : ""
            }`}
          >
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
            {activeNodeLabel}
          </span>
        )}
      </div>

      {/* Right: Actions & Inspector Toggle */}
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={onToggleReadingTheme}
          title={
            readingTheme === "obsidian"
              ? "Switch document canvas to Paper mode"
              : "Switch document canvas to Obsidian mode"
          }
          className="inline-flex h-7 items-center gap-1.5 rounded border border-hairline bg-panel px-2 text-[11px] text-ink-secondary transition-colors hover:bg-elevated hover:text-ink-primary"
        >
          {readingTheme === "obsidian" ? (
            <>
              <Sun className="h-3 w-3" />
              <span>Paper</span>
            </>
          ) : (
            <>
              <Moon className="h-3 w-3" />
              <span>Obsidian</span>
            </>
          )}
        </button>

        {devMode && traceUrl && (
          <button
            type="button"
            onClick={onOpenTrace}
            title="Open Arize Phoenix Trace"
            className="inline-flex h-7 items-center gap-1.5 rounded border border-hairline bg-panel px-2 font-mono text-[11px] text-ink-secondary transition-colors hover:border-accent/50 hover:bg-elevated hover:text-ink-primary"
          >
            <Activity className="h-3 w-3 text-accent" />
            <span>Phoenix Trace</span>
          </button>
        )}

        <button
          type="button"
          onClick={onToggleDevMode}
          title={
            devMode
              ? "Switch to Customer UI (Ctrl+Shift+D)"
              : "Enable Developer Mode (Ctrl+Shift+D)"
          }
          className={`inline-flex h-7 items-center gap-1 rounded border px-2 text-[11px] transition-colors ${
            devMode
              ? "border-accent/50 bg-accent/15 text-accent"
              : "border-hairline bg-panel text-ink-muted hover:bg-elevated hover:text-ink-primary"
          }`}
        >
          <Code2 className="h-3 w-3" />
          {devMode && <span className="font-mono">Dev</span>}
        </button>

        <button
          type="button"
          onClick={onExportMarkdown}
          disabled={!hasReport}
          title="Export Research Report (.md)"
          className="inline-flex h-7 items-center gap-1.5 rounded border border-hairline bg-panel px-2 text-[11px] text-ink-secondary transition-colors hover:bg-elevated hover:text-ink-primary disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Download className="h-3 w-3" />
          <span>Export .md</span>
        </button>

        <button
          type="button"
          onClick={onPrintPdf}
          disabled={!hasReport}
          title="Print or Export to PDF"
          className="inline-flex h-7 items-center gap-1.5 rounded border border-hairline bg-panel px-2 text-[11px] text-ink-secondary transition-colors hover:bg-elevated hover:text-ink-primary disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Printer className="h-3 w-3" />
          <span>PDF</span>
        </button>

        {devMode && (
          <>
            <div className="mx-1 h-4 w-px bg-hairline" />

            <button
              type="button"
              onClick={onToggleRight}
              title="Toggle Agent Inspector (Ctrl+J)"
              className={`flex h-7 w-7 items-center justify-center rounded border text-ink-secondary transition-colors ${
                rightOpen
                  ? "border-hairline bg-elevated text-ink-primary"
                  : "border-transparent hover:bg-elevated hover:text-ink-primary"
              }`}
            >
              <PanelRight className="h-3.5 w-3.5" />
            </button>
          </>
        )}
      </div>
    </header>
  );
}
