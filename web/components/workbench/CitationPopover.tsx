"use client";

import { useEffect, useRef, useState } from "react";
import { ExternalLink, Quote, X } from "lucide-react";
import type { CitationMap } from "@/lib/types";

interface CitationPopoverProps {
  citationId: string;
  citationMap: CitationMap;
  displayLabel?: string;
  resolvedMetadata?: CitationMap[string];
  paperMode?: boolean;
  devMode?: boolean;
  onInspectSource?: (citationId: string) => void;
}

function safeHostname(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

export function CitationPopover({
  citationId,
  citationMap,
  displayLabel,
  resolvedMetadata,
  paperMode = false,
  devMode = false,
  onInspectSource,
}: CitationPopoverProps) {
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [placement, setPlacement] = useState<{ alignRight: boolean; openUp: boolean }>({
    alignRight: false,
    openUp: false,
  });
  const containerRef = useRef<HTMLSpanElement>(null);
  const openTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const metadata =
    resolvedMetadata || citationMap[citationId] || citationMap[`[${citationId}]`];
  const badgeText = displayLabel || `[${citationId}]`;

  const clearTimers = () => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const updatePlacement = () => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const alignRight = rect.left + 336 > window.innerWidth;
    const openUp = rect.bottom + 240 > window.innerHeight && rect.top > 240;
    setPlacement({ alignRight, openUp });
  };

  useEffect(() => clearTimers, []);

  useEffect(() => {
    if (!open) return;

    const handleOutside = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
        setPinned(false);
      }
    };
    const handleEsc = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        setPinned(false);
      }
    };

    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleEsc);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleEsc);
    };
  }, [open]);

  const handleMouseEnter = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    if (open) return;
    openTimerRef.current = window.setTimeout(() => {
      updatePlacement();
      setOpen(true);
    }, 80);
  };

  const handleMouseLeave = () => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (pinned) return;
    closeTimerRef.current = window.setTimeout(() => {
      setOpen(false);
    }, 150);
  };

  return (
    <span
      ref={containerRef}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      className="relative inline-block align-baseline"
    >
      <button
        type="button"
        onClick={() => {
          clearTimers();
          updatePlacement();
          if (pinned && open) {
            setPinned(false);
            setOpen(false);
          } else {
            setPinned(true);
            setOpen(true);
            onInspectSource?.(citationId);
          }
        }}
        className={`mx-0.5 inline-flex items-center rounded border px-1 py-0 font-mono text-[11px] font-medium leading-4 transition-colors ${
          paperMode
            ? "border-blue-300 bg-blue-50 text-blue-700 hover:bg-blue-100"
            : "border-accent/35 bg-accent/10 text-accent hover:bg-accent/20"
        }`}
        aria-label={metadata?.title || `Citation ${badgeText}`}
      >
        {badgeText}
      </button>

      {open && (
        <span
          role="dialog"
          aria-label={`Citation ${citationId}`}
          className={`no-print absolute z-40 block w-80 rounded border border-hairline bg-panel p-3 text-left text-ink-primary shadow-2xl ${
            placement.alignRight ? "right-0" : "left-0"
          } ${placement.openUp ? "bottom-6" : "top-6"}`}
        >
          <span className="flex items-start justify-between gap-2 border-b border-hairline pb-2">
            <span className="flex min-w-0 items-center gap-1.5">
              <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                {metadata?.number ? `[${metadata.number}]` : badgeText}
              </span>
              <span className="truncate text-xs font-semibold text-ink-primary">
                {metadata?.title || "Source Evidence"}
              </span>
            </span>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                setPinned(false);
              }}
              className="rounded p-0.5 text-ink-muted hover:bg-elevated hover:text-ink-primary"
              aria-label="Close citation popover"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </span>

          {metadata ? (
            <span className="mt-2 block space-y-2">
              {metadata.url && (
                <a
                  href={metadata.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex max-w-full items-center gap-1 truncate font-mono text-[10.5px] text-accent hover:underline"
                >
                  <span className="truncate">{safeHostname(metadata.url)}</span>
                  <ExternalLink className="h-2.5 w-2.5 shrink-0" />
                </a>
              )}

              {metadata.snippet && (
                <span className="flex gap-1.5 rounded border border-hairline bg-rail p-2 text-[11.5px] leading-relaxed text-ink-secondary">
                  <Quote className="mt-0.5 h-3 w-3 shrink-0 text-ink-muted" />
                  <span className="line-clamp-5">{metadata.snippet}</span>
                </span>
              )}

              {devMode && metadata.chunk_id && (
                <span className="block font-mono text-[10px] text-ink-muted">
                  chunk: {metadata.chunk_id}
                </span>
              )}
            </span>
          ) : (
            <span className="mt-2 block text-[11.5px] text-ink-muted">
              Citation metadata resolves when compilation finishes.
            </span>
          )}
        </span>
      )}
    </span>
  );
}
