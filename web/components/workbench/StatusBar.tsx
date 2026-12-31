"use client";

import { useEffect, useRef, useState } from "react";
import { ExternalLink, RotateCw, X } from "lucide-react";
import type {
  DependencyHealth,
  HealthResponse,
  ProviderConfig,
  ServiceName,
} from "@/lib/types";

interface StatusBarProps {
  health: HealthResponse | null;
  providerConfig: ProviderConfig;
  elapsedSeconds: number | null;
  citationCount: number;
  iterationLabel: string;
  devMode: boolean;
  onStartService: (service: ServiceName) => void;
  onOpenPhoenix: (url: string) => void;
}

function StatusDot({ status }: { status?: string }) {
  if (status === "starting") {
    return (
      <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
    );
  }
  const color =
    status === "online"
      ? "bg-emerald-400"
      : status === "degraded"
      ? "bg-amber-400"
      : status === "disabled"
      ? "bg-zinc-500"
      : "bg-rose-400";
  return <span className={`inline-block h-1.5 w-1.5 rounded-full ${color}`} />;
}

function statusLabel(dep?: DependencyHealth): string {
  if (!dep) return "probing";
  if (dep.status === "starting") return "starting...";
  return dep.status;
}

export function StatusBar({
  health,
  providerConfig,
  elapsedSeconds,
  citationCount,
  iterationLabel,
  devMode,
  onStartService,
  onOpenPhoenix,
}: StatusBarProps) {
  const deps = health?.dependencies;
  const [openPopover, setOpenPopover] = useState<ServiceName | null>(null);
  const barRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!openPopover) return;
    const onOutside = (e: MouseEvent) => {
      if (barRef.current && !barRef.current.contains(e.target as Node)) {
        setOpenPopover(null);
      }
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenPopover(null);
    };
    document.addEventListener("mousedown", onOutside);
    document.addEventListener("keydown", onEsc);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      document.removeEventListener("keydown", onEsc);
    };
  }, [openPopover]);

  const serviceList: {
    id: ServiceName;
    label: string;
    dep?: DependencyHealth;
  }[] = [
    { id: "ollama", label: "Ollama", dep: deps?.ollama },
    { id: "qdrant", label: "Qdrant", dep: deps?.qdrant },
    { id: "phoenix", label: "Phoenix", dep: deps?.telemetry },
  ];

  const handlePillClick = (item: {
    id: ServiceName;
    label: string;
    dep?: DependencyHealth;
  }) => {
    const status = item.dep?.status;
    if (!status || status === "offline" || status === "disabled") {
      onStartService(item.id);
      return;
    }
    if (status === "error") {
      setOpenPopover((prev) => (prev === item.id ? null : item.id));
      return;
    }
    if (status === "online" && item.id === "phoenix" && item.dep?.url) {
      onOpenPhoenix(item.dep.url);
      return;
    }
    setOpenPopover((prev) => (prev === item.id ? null : item.id));
  };

  const coreDeps = [
    { id: "ollama" as const, dep: deps?.ollama },
    { id: "qdrant" as const, dep: deps?.qdrant },
  ];
  const anyCoreStarting = coreDeps.some((d) => d.dep?.status === "starting");
  const offlineCoreDeps = coreDeps.filter(
    (d) => d.dep && d.dep.status !== "online" && d.dep.status !== "starting"
  );
  const allCoreOnline =
    Boolean(deps) && coreDeps.every((d) => d.dep?.status === "online");
  const customerStatus = allCoreOnline
    ? "online"
    : anyCoreStarting
    ? "starting"
    : offlineCoreDeps.length > 0
    ? "offline"
    : undefined;

  const handleCustomerStart = () => {
    for (const item of offlineCoreDeps) {
      onStartService(item.id);
    }
  };

  return (
    <footer
      ref={barRef}
      className={`no-print relative flex h-6 shrink-0 items-center justify-between border-t border-hairline bg-rail px-3 text-[10.5px] text-ink-muted select-none ${
        devMode ? "font-mono" : ""
      }`}
    >
      {/* Left: Interactive Infrastructure Health Pills */}
      {!devMode ? (
        <div className="flex items-center gap-2">
          {allCoreOnline ? (
            <span className="inline-flex items-center gap-1.5 px-1.5 py-0.5 text-ink-secondary">
              <StatusDot status="online" />
              <span>Ready</span>
            </span>
          ) : anyCoreStarting || !deps ? (
            <span className="inline-flex items-center gap-1.5 px-1.5 py-0.5">
              <StatusDot status={customerStatus} />
              <span>
                {anyCoreStarting
                  ? "Starting local engine..."
                  : "Checking local engine..."}
              </span>
            </span>
          ) : (
            <button
              type="button"
              onClick={handleCustomerStart}
              className="inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 text-amber-300 transition-colors hover:bg-elevated hover:text-ink-primary"
            >
              <StatusDot status="offline" />
              <span>Local engine offline — Start</span>
            </button>
          )}
        </div>
      ) : (
        <div className="flex items-center gap-2">
        {serviceList.map((item) => {
          const status = item.dep?.status;
          const isClickableOffline =
            !status || status === "offline" || status === "disabled" || status === "error";
          const title =
            status === "online" && item.id === "phoenix"
              ? `Open Arize Phoenix UI (${item.dep?.url})`
              : isClickableOffline
              ? `Click to start ${item.label}${item.dep?.detail ? ` (${item.dep.detail})` : ""}`
              : `${item.label}: ${statusLabel(item.dep)} (${item.dep?.url || ""})`;

          return (
            <div key={item.id} className="relative">
              <button
                type="button"
                onClick={() => handlePillClick(item)}
                title={title}
                className={`inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 transition-colors hover:bg-elevated hover:text-ink-primary ${
                  status === "error" ? "text-rose-300" : ""
                }`}
              >
                <StatusDot status={status} />
                <span>
                  {item.label}: {statusLabel(item.dep)}
                </span>
              </button>

              {openPopover === item.id && (
                <div className="absolute bottom-7 left-0 z-50 w-72 rounded border border-hairline bg-panel p-2.5 text-left text-ink-primary shadow-2xl">
                  <div className="flex items-center justify-between border-b border-hairline pb-1.5">
                    <div className="flex items-center gap-1.5">
                      <StatusDot status={status} />
                      <span className="text-[11px] font-semibold">
                        {item.label} ({statusLabel(item.dep)})
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setOpenPopover(null)}
                      className="rounded p-0.5 text-ink-muted hover:bg-elevated hover:text-ink-primary"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>

                  {item.dep?.url && (
                    <div className="mt-1.5 truncate text-[10px] text-ink-muted">
                      {item.dep.url}
                    </div>
                  )}

                  {item.dep?.detail && (
                    <p className="mt-1.5 rounded border border-rose-500/30 bg-rose-500/10 p-1.5 text-[10.5px] leading-snug text-rose-200 select-text">
                      {item.dep.detail}
                    </p>
                  )}

                  <div className="mt-2 flex items-center justify-end gap-1.5">
                    {item.id === "phoenix" && status === "online" && item.dep?.url && (
                      <button
                        type="button"
                        onClick={() => {
                          onOpenPhoenix(item.dep!.url);
                          setOpenPopover(null);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-hairline bg-rail px-2 py-0.5 text-[10.5px] text-ink-primary hover:border-accent/50"
                      >
                        <ExternalLink className="h-2.5 w-2.5" />
                        <span>Open UI</span>
                      </button>
                    )}

                    {status !== "online" && status !== "starting" && (
                      <button
                        type="button"
                        onClick={() => {
                          onStartService(item.id);
                          setOpenPopover(null);
                        }}
                        className="inline-flex items-center gap-1 rounded bg-accent px-2 py-0.5 text-[10.5px] font-medium text-white hover:opacity-90"
                      >
                        <RotateCw className="h-2.5 w-2.5" />
                        <span>Start {item.label}</span>
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          );
        })}
        </div>
      )}

      {/* Right: Session Telemetry */}
      <div className="flex items-center gap-3">
        {devMode && (
          <>
            <span>
              {providerConfig.provider}/{providerConfig.model}
            </span>
            <span>·</span>
            <span>think:{providerConfig.thinkingLevel ?? "off"}</span>
            <span>·</span>
            <span>{iterationLabel}</span>
            <span>·</span>
          </>
        )}
        <span>
          {citationCount} {devMode ? "citations" : citationCount === 1 ? "source" : "sources"}
        </span>
        {elapsedSeconds !== null && (
          <>
            <span>·</span>
            <span>{elapsedSeconds.toFixed(1)}s</span>
          </>
        )}
      </div>
    </footer>
  );
}
