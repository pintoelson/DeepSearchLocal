"use client";

import { useState } from "react";
import {
  Activity,
  CheckCircle2,
  Circle,
  ExternalLink,
  Globe,
  Link2,
  Loader2,
  Search,
  XCircle,
} from "lucide-react";
import type { CitationMap, NodeStepState, PipelineNodeId } from "@/lib/types";

const CUSTOMER_STEP_LABELS: Record<PipelineNodeId, string> = {
  planner: "1. Planning",
  search_scrape: "2. Searching",
  ingestion: "3. Reading Sources",
  synthesis: "4. Writing Report",
  reflection: "5. Reviewing Gaps",
  compiler: "6. Finalizing",
};

interface AgentInspectorProps {
  steps: NodeStepState[];
  iteration: number;
  maxIterations: number;
  searchQueries: string[];
  scrapedUrls: string[];
  citationMap: CitationMap;
  highlightedCitation: string | null;
  inspectorLogs: string[];
  traceId: string | null;
  traceUrl: string | null;
  activeTab: "pipeline" | "sources" | "logs";
  devMode: boolean;
  onTabChange: (tab: "pipeline" | "sources" | "logs") => void;
  onOpenTrace: () => void;
}

function StepIcon({ status }: { status: NodeStepState["status"] }) {
  if (status === "completed") {
    return <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />;
  }
  if (status === "active") {
    return <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-accent" />;
  }
  if (status === "error") {
    return <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />;
  }
  return <Circle className="h-3.5 w-3.5 shrink-0 text-ink-muted" />;
}

function safeDomain(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

export function AgentInspector({
  steps,
  iteration,
  maxIterations,
  searchQueries,
  scrapedUrls,
  citationMap,
  highlightedCitation,
  inspectorLogs,
  traceId,
  traceUrl,
  activeTab,
  devMode,
  onTabChange,
  onOpenTrace,
}: AgentInspectorProps) {
  const [width, setWidth] = useState(340);
  const citationEntries = Object.values(citationMap).sort(
    (a, b) => Number(a.number) - Number(b.number)
  );

  const startResize = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = width;

    const onMove = (moveEvent: MouseEvent) => {
      const delta = startX - moveEvent.clientX;
      setWidth(Math.min(540, Math.max(280, startWidth + delta)));
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  return (
    <aside
      style={{ width }}
      className="no-print relative flex h-full shrink-0 flex-col border-l border-hairline bg-panel select-none"
    >
      {/* Left Resize Handle */}
      <div
        onMouseDown={startResize}
        title="Drag to resize inspector"
        className="absolute inset-y-0 left-0 z-10 w-1 cursor-col-resize hover:bg-accent/60"
      />

      {/* Tabs Header */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-hairline px-2">
        <div className="flex items-center gap-1">
          {(
            devMode
              ? ([
                  { id: "pipeline", label: "Pipeline" },
                  {
                    id: "sources",
                    label: `Sources (${citationEntries.length || scrapedUrls.length})`,
                  },
                  { id: "logs", label: "Logs" },
                ] as const)
              : ([
                  { id: "pipeline", label: "Progress" },
                  {
                    id: "sources",
                    label: `Sources (${citationEntries.length || scrapedUrls.length})`,
                  },
                ] as const)
          ).map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`rounded px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
                  active
                    ? "bg-elevated text-ink-primary"
                    : "text-ink-muted hover:text-ink-primary"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {devMode && (
          <span className="rounded border border-hairline bg-rail px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
            iter {iteration}/{maxIterations}
          </span>
        )}
      </div>

      {/* Tab Content */}
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {activeTab === "pipeline" && (
          <div className="space-y-4">
            {/* 6-Node LangGraph Execution Timeline */}
            <div>
              <div
                className={`mb-2 text-[10px] font-semibold uppercase tracking-wider text-ink-muted ${
                  devMode ? "font-mono" : ""
                }`}
              >
                {devMode ? "LangGraph Execution" : "Research Progress"}
              </div>
              <div className="space-y-1.5">
                {steps.map((step) => (
                  <div
                    key={step.id}
                    className={`rounded border px-2.5 py-2 transition-colors ${
                      step.status === "active"
                        ? "border-accent/40 bg-elevated"
                        : "border-hairline bg-rail/60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <StepIcon status={step.status} />
                        <span className="text-xs font-medium text-ink-primary">
                          {devMode ? step.label : CUSTOMER_STEP_LABELS[step.id]}
                        </span>
                      </div>
                      {devMode && (
                        <span className="font-mono text-[10px] text-ink-muted">
                          {step.status}
                        </span>
                      )}
                    </div>
                    {devMode && step.detail && (
                      <p className="mt-1 pl-5.5 font-mono text-[10.5px] leading-snug text-ink-secondary">
                        {step.detail}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Search Queries */}
            {devMode && searchQueries.length > 0 && (
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
                  <Search className="h-3 w-3" />
                  <span>Queries ({searchQueries.length})</span>
                </div>
                <div className="space-y-1">
                  {searchQueries.map((query, idx) => (
                    <div
                      key={`${idx}-${query}`}
                      className="rounded border border-hairline bg-rail px-2 py-1 font-mono text-[11px] text-ink-secondary"
                    >
                      {query}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Scraped URLs */}
            {scrapedUrls.length > 0 && (
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
                  <Globe className="h-3 w-3" />
                  <span>Scraped Pages ({scrapedUrls.length})</span>
                </div>
                <div className="space-y-1">
                  {scrapedUrls.map((url) => (
                    <a
                      key={url}
                      href={url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center justify-between gap-2 rounded border border-hairline bg-rail px-2 py-1 font-mono text-[10.5px] text-ink-secondary transition-colors hover:border-accent/40 hover:text-ink-primary"
                    >
                      <span className="truncate">{safeDomain(url)}</span>
                      <ExternalLink className="h-2.5 w-2.5 shrink-0 text-ink-muted" />
                    </a>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === "sources" && (
          <div className="space-y-2.5">
            {citationEntries.length > 0 ? (
              citationEntries.map((cite) => {
                const isHighlighted = highlightedCitation === cite.number;
                return (
                  <div
                    key={cite.number}
                    className={`rounded border p-2.5 transition-colors ${
                      isHighlighted
                        ? "border-accent bg-elevated"
                        : "border-hairline bg-rail"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                          [{cite.number}]
                        </span>
                        <span className="truncate text-xs font-medium text-ink-primary">
                          {cite.title || "Web Source"}
                        </span>
                      </div>
                      {cite.url && (
                        <a
                          href={cite.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="shrink-0 text-ink-muted hover:text-accent"
                          title={cite.url}
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>

                    {cite.url && (
                      <div className="mt-1 flex items-center gap-1 truncate font-mono text-[10px] text-ink-muted">
                        <Link2 className="h-2.5 w-2.5 shrink-0" />
                        <span className="truncate">{cite.url}</span>
                      </div>
                    )}

                    {cite.snippet && (
                      <p className="mt-2 border-l-2 border-hairline pl-2 text-[11px] leading-relaxed text-ink-secondary select-text">
                        {cite.snippet}
                      </p>
                    )}
                  </div>
                );
              })
            ) : scrapedUrls.length > 0 ? (
              <div className="space-y-1.5">
                <p className="text-[11.5px] text-ink-muted">
                  Compiled citation snippets will populate after synthesis completes. Scraped URLs so far:
                </p>
                {scrapedUrls.map((url) => (
                  <a
                    key={url}
                    href={url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="block truncate rounded border border-hairline bg-rail px-2 py-1.5 font-mono text-[11px] text-ink-secondary hover:text-ink-primary"
                  >
                    {url}
                  </a>
                ))}
              </div>
            ) : (
              <div className="py-6 text-center text-xs text-ink-muted">
                No retrieved sources in this session yet.
              </div>
            )}
          </div>
        )}

        {devMode && activeTab === "logs" && (
          <div className="space-y-3">
            {traceUrl && (
              <div className="flex items-center justify-between rounded border border-hairline bg-rail px-2.5 py-2">
                <div className="min-w-0">
                  <div className="font-mono text-[10px] uppercase text-ink-muted">
                    Arize Phoenix Trace
                  </div>
                  <div className="truncate font-mono text-[11px] text-ink-secondary">
                    {traceId || "active"}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onOpenTrace}
                  className="inline-flex items-center gap-1 rounded border border-hairline bg-panel px-2 py-1 font-mono text-[10.5px] text-ink-primary hover:border-accent/50 hover:bg-elevated"
                >
                  <Activity className="h-3 w-3 text-accent" />
                  <span>Inspect</span>
                </button>
              </div>
            )}

            <div className="rounded border border-hairline bg-rail p-2.5 font-mono text-[11px] leading-relaxed text-ink-secondary select-text">
              {inspectorLogs.length === 0 ? (
                <span className="text-ink-muted">
                  Planner, reflection JSON, and node transition logs stream here.
                </span>
              ) : (
                <pre className="whitespace-pre-wrap break-words">
                  {inspectorLogs.join("\n")}
                </pre>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
