"use client";

import { Clock, FileText, Hash, Plus, Trash2 } from "lucide-react";
import type { SessionSummary } from "@/lib/types";

interface LeftSidebarProps {
  sessions: SessionSummary[];
  activeSessionId: string | null;
  outline: string[];
  activeSection: string | null;
  isStreaming: boolean;
  onNewSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
  onJumpToSection: (heading: string) => void;
}

function formatRelativeDate(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) {
    return "";
  }
  return dt.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });
}

export function LeftSidebar({
  sessions,
  activeSessionId,
  outline,
  activeSection,
  isStreaming,
  onNewSession,
  onSelectSession,
  onDeleteSession,
  onJumpToSection,
}: LeftSidebarProps) {
  return (
    <aside className="no-print flex h-full w-60 shrink-0 flex-col border-r border-hairline bg-rail select-none">
      {/* New Session Action */}
      <div className="flex items-center justify-between border-b border-hairline px-3 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
          Workspace
        </span>
        <button
          type="button"
          onClick={onNewSession}
          disabled={isStreaming}
          className="inline-flex items-center gap-1 rounded border border-hairline bg-panel px-2 py-1 text-[11px] font-medium text-ink-primary transition-colors hover:bg-elevated disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Plus className="h-3 w-3 text-accent" />
          <span>New</span>
        </button>
      </div>

      {/* Document Outline Section */}
      {outline.length > 0 && (
        <div className="border-b border-hairline px-2 py-2.5">
          <div className="mb-1.5 flex items-center justify-between px-1.5">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
              Outline ({outline.length})
            </span>
          </div>
          <nav className="max-h-48 space-y-0.5 overflow-y-auto pr-1">
            {outline.map((sectionTitle, idx) => {
              const isActive = activeSection === sectionTitle;
              return (
                <button
                  key={`${idx}-${sectionTitle}`}
                  type="button"
                  onClick={() => onJumpToSection(sectionTitle)}
                  className={`flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-[11.5px] transition-colors ${
                    isActive
                      ? "bg-elevated text-ink-primary"
                      : "text-ink-secondary hover:bg-panel hover:text-ink-primary"
                  }`}
                >
                  <Hash className="h-3 w-3 shrink-0 text-ink-muted" />
                  <span className="truncate">{sectionTitle}</span>
                </button>
              );
            })}
          </nav>
        </div>
      )}

      {/* Saved Sessions History */}
      <div className="flex min-h-0 flex-1 flex-col px-2 py-2.5">
        <div className="mb-1.5 flex items-center justify-between px-1.5">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-ink-muted">
            Sessions ({sessions.length})
          </span>
        </div>

        <div className="min-h-0 flex-1 space-y-0.5 overflow-y-auto pr-0.5">
          {sessions.length === 0 ? (
            <div className="px-2 py-4 text-[11.5px] text-ink-muted">
              Completed research dossiers appear here automatically.
            </div>
          ) : (
            sessions.map((item) => {
              const isSelected = activeSessionId === item.session_id;
              return (
                <div
                  key={item.session_id}
                  className={`group flex items-start justify-between gap-1 rounded border px-2 py-1.5 transition-colors ${
                    isSelected
                      ? "border-accent/40 bg-elevated text-ink-primary"
                      : "border-transparent text-ink-secondary hover:border-hairline hover:bg-panel hover:text-ink-primary"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectSession(item.session_id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="flex items-center gap-1.5">
                      <FileText className="h-3 w-3 shrink-0 text-ink-muted" />
                      <span className="truncate text-xs font-medium">
                        {item.topic}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-ink-muted">
                      <span>{formatRelativeDate(item.created_at)}</span>
                      <span>·</span>
                      <span className="inline-flex items-center gap-0.5">
                        <Clock className="h-2.5 w-2.5" />
                        {item.wall_clock_seconds}s
                      </span>
                      <span>·</span>
                      <span>{item.citation_count} cites</span>
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteSession(item.session_id);
                    }}
                    title="Delete session"
                    className="mt-0.5 rounded p-1 text-ink-muted opacity-0 transition-opacity hover:bg-rail hover:text-rose-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
