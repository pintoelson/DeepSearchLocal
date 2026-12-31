"use client";

import { useMemo, useState, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { Code2, Eye, Sparkles, Terminal } from "lucide-react";
import type { CitationMap } from "@/lib/types";
import { normalizeInlineLatexSpacing } from "@/lib/markdown-utils";
import { remarkCitations } from "@/lib/remark-citations";
import { CitationPopover } from "./CitationPopover";

interface ReportCanvasProps {
  topic: string;
  markdown: string;
  citationMap: CitationMap;
  chunkPreviewMap?: CitationMap;
  isStreaming: boolean;
  activeSection: string | null;
  readingTheme: "obsidian" | "paper";
  devMode: boolean;
  onInspectSource: (citationId: string) => void;
  onQuickPrompt: (prompt: string) => void;
}

export function slugifyHeading(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}

function extractText(children: ReactNode): string {
  if (typeof children === "string") return children;
  if (Array.isArray(children)) return children.map(extractText).join("");
  if (children && typeof children === "object" && "props" in children) {
    return extractText((children as { props?: { children?: ReactNode } }).props?.children);
  }
  return "";
}

export function ReportCanvas({
  topic,
  markdown,
  citationMap,
  chunkPreviewMap = {},
  isStreaming,
  activeSection,
  readingTheme,
  devMode,
  onInspectSource,
  onQuickPrompt,
}: ReportCanvasProps) {
  const [viewMode, setViewMode] = useState<"rendered" | "raw">("rendered");
  const isPaper = readingTheme === "paper";
  const renderedMarkdown = useMemo(
    () => normalizeInlineLatexSpacing(markdown),
    [markdown]
  );

  const components = useMemo<Components>(() => {
    return {
      h2({ children, ...props }) {
        const text = extractText(children);
        return (
          <h2 id={slugifyHeading(text)} {...props}>
            {children}
          </h2>
        );
      },
      h3({ children, ...props }) {
        const text = extractText(children);
        return (
          <h3 id={slugifyHeading(text)} {...props}>
            {children}
          </h3>
        );
      },
      a({ href, children, ...props }) {
        return (
          <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
            {children}
          </a>
        );
      },
      span(props) {
        const record = props as Record<string, unknown>;
        const cid = record["data-citation-id"];
        if (typeof cid === "string" && cid.length > 0) {
          return (
            <CitationPopover
              citationId={cid}
              citationMap={citationMap}
              paperMode={isPaper}
              devMode={devMode}
              onInspectSource={devMode ? onInspectSource : undefined}
            />
          );
        }
        const chunkId = record["data-chunk-id"];
        if (typeof chunkId === "string" && chunkId.length > 0) {
          const previewMeta =
            chunkPreviewMap[chunkId] ??
            (chunkId.length >= 8 ? chunkPreviewMap[chunkId.slice(0, 8)] : undefined);
          const displayLabel = previewMeta?.number
            ? `[${previewMeta.number}]`
            : `[${chunkId.slice(0, 8)}]`;
          return (
            <CitationPopover
              citationId={previewMeta?.number || chunkId}
              displayLabel={displayLabel}
              resolvedMetadata={previewMeta}
              citationMap={citationMap}
              paperMode={isPaper}
              devMode={devMode}
              onInspectSource={devMode && previewMeta ? onInspectSource : undefined}
            />
          );
        }
        return <span {...props} />;
      },
    };
  }, [citationMap, chunkPreviewMap, devMode, isPaper, onInspectSource]);

  return (
    <div
      data-reading-theme={readingTheme}
      className={`print-only-container relative flex min-h-0 flex-1 flex-col overflow-hidden transition-colors ${
        isPaper ? "bg-[#fafaf8] text-[#1c1e24]" : "bg-canvas text-ink-primary"
      }`}
    >
      {/* Document Toolbar */}
      {markdown && (
        <div
          className={`no-print flex h-9 shrink-0 items-center justify-between border-b px-4 ${
            isPaper
              ? "border-[#e5e7ec] bg-[#f4f5f7]"
              : "border-hairline bg-canvas"
          }`}
        >
          <div className="flex items-center gap-2 font-mono text-[11px]">
            {isStreaming && activeSection ? (
              <span className={isPaper ? "text-slate-600" : "text-ink-secondary"}>
                Drafting: <strong className="font-semibold">{activeSection}</strong>
              </span>
            ) : (
              <span className={isPaper ? "text-slate-500" : "text-ink-muted"}>
                {Object.keys(citationMap).length} verified citations
              </span>
            )}
          </div>

          <div
            className={`inline-flex rounded border p-0.5 ${
              isPaper
                ? "border-[#dcdde3] bg-white"
                : "border-hairline bg-rail"
            }`}
          >
            <button
              type="button"
              onClick={() => setViewMode("rendered")}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] transition-colors ${
                viewMode === "rendered"
                  ? isPaper
                    ? "bg-slate-200 text-slate-900 font-medium"
                    : "bg-elevated text-ink-primary font-medium"
                  : isPaper
                  ? "text-slate-500 hover:text-slate-800"
                  : "text-ink-muted hover:text-ink-primary"
              }`}
            >
              <Eye className="h-3 w-3" />
              <span>Document</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode("raw")}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] transition-colors ${
                viewMode === "raw"
                  ? isPaper
                    ? "bg-slate-200 text-slate-900 font-medium"
                    : "bg-elevated text-ink-primary font-medium"
                  : isPaper
                  ? "text-slate-500 hover:text-slate-800"
                  : "text-ink-muted hover:text-ink-primary"
              }`}
            >
              <Code2 className="h-3 w-3" />
              <span>Markdown</span>
            </button>
          </div>
        </div>
      )}

      {/* Scrollable Document Area */}
      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-7 md:px-10">
        {!markdown && !isStreaming ? (
          <div className="mx-auto flex h-full max-w-2xl flex-col justify-center">
            <div className="border-l-2 border-accent pl-4">
              <div
                className={`text-[11px] uppercase tracking-wider text-ink-muted ${
                  devMode ? "font-mono" : ""
                }`}
              >
                {devMode ? "Local Research Workbench" : "Private Research Assistant"}
              </div>
              <h1 className="mt-1 text-xl font-semibold tracking-tight text-ink-primary">
                {devMode
                  ? "Autonomous Deep Research on Local Hardware"
                  : "Deep Research, Completely Private"}
              </h1>
              <p className="mt-2 text-xs leading-relaxed text-ink-secondary">
                {devMode
                  ? "Enter a research topic below. The LangGraph state machine will decompose queries, scrape SSRF-guarded sources, run CPU-offloaded Qdrant hybrid RAG + reranking, synthesize grounded sections, and compile sequential citations."
                  : "Ask any question to search the web, read sources, and compile a cited research brief—running locally on your machine."}
              </p>
            </div>

            <div className="mt-6 grid gap-2 sm:grid-cols-2">
              {(devMode
                ? [
                    "Compare FlashAttention-3 vs PagedAttention memory bottlenecks on consumer GPUs",
                    "Analyze QLoRA NF4 quantization trade-offs for 3B tool-calling models",
                  ]
                : [
                    "Compare grid-scale battery storage technologies: LFP vs sodium-ion vs flow batteries",
                    "Summarize recent empirical studies on remote work productivity and team collaboration",
                  ]
              ).map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => onQuickPrompt(sample)}
                  className="flex items-start gap-2 rounded border border-hairline bg-panel p-3 text-left text-xs text-ink-secondary transition-colors hover:border-accent/50 hover:bg-elevated hover:text-ink-primary"
                >
                  {devMode ? (
                    <Terminal className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
                  ) : (
                    <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
                  )}
                  <span className="leading-snug">{sample}</span>
                </button>
              ))}
            </div>

            {devMode && (
              <div className="mt-6 flex flex-wrap gap-x-5 gap-y-1.5 font-mono text-[11px] text-ink-muted">
                <span>Ctrl+Enter Run</span>
                <span>Ctrl+B Toggle Sidebar</span>
                <span>Ctrl+J Toggle Inspector</span>
                <span>Ctrl+K Focus Prompt</span>
              </div>
            )}
          </div>
        ) : !markdown && isStreaming ? (
          <div className="mx-auto max-w-[780px] space-y-3">
            <h1
              className={`border-b pb-3 text-2xl font-semibold tracking-tight ${
                isPaper
                  ? "border-[#e2e4ea] text-[#111318]"
                  : "border-hairline text-ink-primary"
              }`}
            >
              {topic}
            </h1>
            <div className="flex items-center gap-2 font-mono text-xs text-ink-secondary">
              <span className="h-2 w-2 animate-pulse rounded-full bg-accent" />
              <span>Preparing evidence index before drafting sections...</span>
            </div>
          </div>
        ) : viewMode === "raw" ? (
          <pre
            className={`mx-auto max-w-[780px] whitespace-pre-wrap rounded border p-4 font-mono text-xs leading-relaxed ${
              isPaper
                ? "border-[#e2e4ea] bg-white text-[#1c1e24]"
                : "border-hairline bg-rail text-ink-primary"
            }`}
          >
            {markdown}
          </pre>
        ) : (
          <article
            className={`workbench-prose mx-auto max-w-[780px] ${
              isPaper ? "workbench-prose-paper" : ""
            }`}
          >
            <ReactMarkdown
              remarkPlugins={[remarkGfm, remarkMath, remarkCitations]}
              rehypePlugins={[rehypeKatex]}
              components={components}
            >
              {renderedMarkdown}
            </ReactMarkdown>
          </article>
        )}
      </div>
    </div>
  );
}
