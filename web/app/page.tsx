"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteSessionById,
  exportMarkdownFile,
  fetchHealth,
  fetchModels,
  fetchSessionById,
  fetchSessions,
  openPhoenixWindow,
  startService,
} from "@/lib/api-client";
import {
  applySynthesisChunk,
  assembleReportMarkdown,
  createEmptySectionDraftState,
  mergeChunkPreviewMap,
  type SectionDraftState,
} from "@/lib/report-sections";
import { streamResearchSession } from "@/lib/sse-client";
import type {
  AgentStatusEvent,
  CitationMap,
  HealthResponse,
  ModelsResponse,
  NodeStepState,
  PipelineNodeId,
  ProviderConfig,
  ServiceName,
  SessionSummary,
} from "@/lib/types";
import { AgentInspector } from "@/components/workbench/AgentInspector";
import { ComposerBar } from "@/components/workbench/ComposerBar";
import { LeftSidebar } from "@/components/workbench/LeftSidebar";
import { ProviderModal } from "@/components/workbench/ProviderModal";
import { ReportCanvas, slugifyHeading } from "@/components/workbench/ReportCanvas";
import { StatusBar } from "@/components/workbench/StatusBar";
import { TopBar } from "@/components/workbench/TopBar";

const INITIAL_STEPS: NodeStepState[] = [
  { id: "planner", label: "1. Planner", status: "pending" },
  { id: "search_scrape", label: "2. Search & Scrape", status: "pending" },
  { id: "ingestion", label: "3. Dynamic Ingestion", status: "pending" },
  { id: "synthesis", label: "4. Synthesis Loop", status: "pending" },
  { id: "reflection", label: "5. Gap & Reflection", status: "pending" },
  { id: "compiler", label: "6. Report Compiler", status: "pending" },
];

const PROVIDER_STORAGE_KEY = "deepsearch.provider_config.v1";
const DEV_MODE_STORAGE_KEY = "deepsearch.dev_mode.v1";

const CUSTOMER_NODE_LABELS: Record<PipelineNodeId, string> = {
  planner: "Planning research",
  search_scrape: "Searching sources",
  ingestion: "Reading sources",
  synthesis: "Writing report",
  reflection: "Reviewing gaps",
  compiler: "Finalizing brief",
};

function sanitizeFilename(topic: string): string {
  const base = topic
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 60);
  return `${base || "research-report"}.md`;
}

export default function WorkbenchPage() {
  // Layout & Theme State
  const [devMode, setDevMode] = useState(false);
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(false);
  const [readingTheme, setReadingTheme] = useState<"obsidian" | "paper">("obsidian");
  const [inspectorTab, setInspectorTab] = useState<"pipeline" | "sources" | "logs">("pipeline");
  const [providerModalOpen, setProviderModalOpen] = useState(false);

  // Infrastructure & Model Configuration
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelsInfo, setModelsInfo] = useState<ModelsResponse | null>(null);
  const [providerConfig, setProviderConfig] = useState<ProviderConfig>({
    provider: "ollama",
    model: "deepsearch-3b:latest",
    baseUrl: "http://localhost:11434",
    thinkingLevel: "off",
  });

  // Sessions & Active Research State
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [topic, setTopic] = useState("");
  const [prompt, setPrompt] = useState("");
  const [maxIterations, setMaxIterations] = useState(2);
  const [retainCollection, setRetainCollection] = useState(false);

  // Live Pipeline & Report State
  const [isStreaming, setIsStreaming] = useState(false);
  const [reportMarkdown, setReportMarkdown] = useState("");
  const [citationMap, setCitationMap] = useState<CitationMap>({});
  const [chunkPreviewMap, setChunkPreviewMap] = useState<CitationMap>({});
  const [highlightedCitation, setHighlightedCitation] = useState<string | null>(null);
  const [steps, setSteps] = useState<NodeStepState[]>(INITIAL_STEPS);
  const [outline, setOutline] = useState<string[]>([]);
  const [activeSection, setActiveSection] = useState<string | null>(null);
  const [searchQueries, setSearchQueries] = useState<string[]>([]);
  const [scrapedUrls, setScrapedUrls] = useState<string[]>([]);
  const [iteration, setIteration] = useState(0);
  const [activeMaxIterations, setActiveMaxIterations] = useState(2);
  const [traceId, setTraceId] = useState<string | null>(null);
  const [traceUrl, setTraceUrl] = useState<string | null>(null);
  const [inspectorLogs, setInspectorLogs] = useState<string[]>([]);
  const [elapsedSeconds, setElapsedSeconds] = useState<number | null>(null);

  const composerRef = useRef<HTMLTextAreaElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const runStartTimeRef = useRef<number | null>(null);
  const prevOllamaStatusRef = useRef<string | undefined>(undefined);
  const topicRef = useRef<string>("");
  const outlineRef = useRef<string[]>([]);
  const sectionDraftRef = useRef<SectionDraftState>(createEmptySectionDraftState());

  const refreshSessions = useCallback(async () => {
    try {
      const list = await fetchSessions();
      setSessions(list);
    } catch {
      // Backend might still be starting up in Tauri
    }
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const modelsData = await fetchModels();
      setModelsInfo(modelsData);
      let restored: ProviderConfig | null = null;
      try {
        const raw = window.localStorage.getItem(PROVIDER_STORAGE_KEY);
        if (raw) restored = JSON.parse(raw) as ProviderConfig;
      } catch {
        restored = null;
      }
      if (restored?.model) {
        setProviderConfig({
          ...restored,
          thinkingLevel:
            restored.thinkingLevel ?? modelsData.default_thinking_level ?? "off",
        });
      } else {
        setProviderConfig({
          provider: modelsData.default_provider,
          model: modelsData.default_model,
          baseUrl: modelsData.ollama_base_url,
          thinkingLevel: modelsData.default_thinking_level ?? "off",
        });
      }
    } catch {
      // Ignore transient errors while Ollama/FastAPI warms up
    }
  }, []);

  // Poll health + load models & sessions on mount (fast 1.5s polling while booting or starting services)
  useEffect(() => {
    let cancelled = false;
    let bootLoaded = false;

    const pollHealth = async () => {
      try {
        const healthData = await fetchHealth();
        if (cancelled) return;
        setHealth(healthData);

        const nextOllamaStatus = healthData.dependencies.ollama.status;
        if (
          prevOllamaStatusRef.current !== "online" &&
          nextOllamaStatus === "online" &&
          bootLoaded
        ) {
          void refreshModels();
        }
        prevOllamaStatusRef.current = nextOllamaStatus;

        if (!bootLoaded) {
          bootLoaded = true;
          await Promise.all([refreshModels(), refreshSessions()]);
        }
      } catch {
        if (!cancelled) setHealth(null);
      }
    };

    void pollHealth();
    return () => {
      cancelled = true;
    };
  }, [refreshModels, refreshSessions]);

  const anyServiceStarting = Boolean(
    health &&
      (health.dependencies.ollama.status === "starting" ||
        health.dependencies.qdrant.status === "starting" ||
        health.dependencies.telemetry.status === "starting")
  );

  useEffect(() => {
    let cancelled = false;
    const intervalMs = !health || anyServiceStarting ? 1500 : 15000;

    const timer = window.setInterval(async () => {
      try {
        const healthData = await fetchHealth();
        if (cancelled) return;
        setHealth(healthData);

        const nextOllamaStatus = healthData.dependencies.ollama.status;
        if (
          prevOllamaStatusRef.current !== "online" &&
          nextOllamaStatus === "online"
        ) {
          void refreshModels();
        }
        prevOllamaStatusRef.current = nextOllamaStatus;
      } catch {
        if (!cancelled) setHealth(null);
      }
    }, intervalMs);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [health, anyServiceStarting, refreshModels]);

  // Live elapsed timer during active streaming
  useEffect(() => {
    if (!isStreaming) return;
    const timer = window.setInterval(() => {
      if (runStartTimeRef.current !== null) {
        setElapsedSeconds((Date.now() - runStartTimeRef.current) / 1000);
      }
    }, 200);
    return () => window.clearInterval(timer);
  }, [isStreaming]);

  // Global IDE keyboard shortcuts
  const toggleDevMode = useCallback(() => {
    setDevMode((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(DEV_MODE_STORAGE_KEY, String(next));
      } catch {
        // Ignore storage errors
      }
      if (!next) {
        setRightOpen(false);
        setInspectorTab((tab) => (tab === "logs" ? "sources" : tab));
      }
      return next;
    });
  }, []);

  useEffect(() => {
    try {
      const stored = window.localStorage.getItem(DEV_MODE_STORAGE_KEY);
      if (stored === "true") {
        setDevMode(true);
        setRightOpen(true);
      }
    } catch {
      // Ignore storage errors
    }
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey)) return;
      if (e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        toggleDevMode();
      } else if (e.key.toLowerCase() === "b") {
        e.preventDefault();
        setLeftOpen((prev) => !prev);
      } else if (e.key.toLowerCase() === "j") {
        if (devMode) {
          e.preventDefault();
          setRightOpen((prev) => !prev);
        }
      } else if (e.key.toLowerCase() === "k") {
        e.preventDefault();
        composerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [toggleDevMode, devMode]);

  const handleSaveProviderConfig = (next: ProviderConfig) => {
    setProviderConfig(next);
    try {
      const toPersist: ProviderConfig = {
        provider: next.provider,
        model: next.model,
        baseUrl: next.baseUrl,
        rememberKeyLocally: next.rememberKeyLocally,
        thinkingLevel: next.thinkingLevel ?? "off",
        ...(next.rememberKeyLocally && next.apiKey ? { apiKey: next.apiKey } : {}),
      };
      window.localStorage.setItem(PROVIDER_STORAGE_KEY, JSON.stringify(toPersist));
    } catch {
      // Ignore storage errors
    }
  };

  const resetWorkbenchForRun = (nextTopic: string) => {
    topicRef.current = nextTopic;
    outlineRef.current = [];
    sectionDraftRef.current = createEmptySectionDraftState();
    setActiveSessionId(null);
    setTopic(nextTopic);
    setReportMarkdown("");
    setCitationMap({});
    setChunkPreviewMap({});
    setHighlightedCitation(null);
    setOutline([]);
    setActiveSection(null);
    setSearchQueries([]);
    setScrapedUrls([]);
    setIteration(0);
    setActiveMaxIterations(maxIterations);
    setTraceId(null);
    setTraceUrl(null);
    setInspectorLogs([]);
    setSteps(INITIAL_STEPS.map((s) => ({ ...s, status: "pending", detail: undefined })));
  };

  const handleNewSession = () => {
    if (isStreaming) return;
    resetWorkbenchForRun("");
    setPrompt("");
    setElapsedSeconds(null);
    composerRef.current?.focus();
  };

  const handleSelectSession = async (sessionId: string) => {
    if (isStreaming) return;
    try {
      const record = await fetchSessionById(sessionId);
      setActiveSessionId(record.session_id);
      setTopic(record.topic);
      setReportMarkdown(record.final_report);
      setCitationMap(record.citation_map || {});
      setHighlightedCitation(null);
      setOutline(record.outline || []);
      setActiveSection(null);
      setSearchQueries(record.search_queries || []);
      setScrapedUrls(record.scraped_urls || []);
      setIteration(record.iterations);
      setActiveMaxIterations(record.max_iterations);
      setTraceId(record.trace_id || null);
      setTraceUrl(record.trace_url || null);
      setElapsedSeconds(record.wall_clock_seconds);
      setSteps(
        INITIAL_STEPS.map((s) => ({
          ...s,
          status: "completed",
          detail: "Loaded from saved dossier",
        }))
      );
      setInspectorLogs([
        `[session:${record.session_id}] Loaded saved dossier (${record.provider}/${record.model}, ${record.wall_clock_seconds}s)`,
      ]);
    } catch (err) {
      setInspectorLogs((prev) => [
        ...prev,
        `[error] Failed to load session ${sessionId}: ${String(err)}`,
      ]);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await deleteSessionById(sessionId);
      setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
      if (activeSessionId === sessionId) {
        handleNewSession();
      }
    } catch (err) {
      setInspectorLogs((prev) => [
        ...prev,
        `[error] Failed to delete session: ${String(err)}`,
      ]);
    }
  };

  const updateStepFromStatus = (evt: AgentStatusEvent) => {
    const nodeId = evt.node as PipelineNodeId;
    const isStarted = evt.phase === "started";

    setSteps((prev) => {
      const idx = prev.findIndex((s) => s.id === nodeId);
      if (idx === -1) return prev;
      return prev.map((step, i) => {
        if (i === idx) {
          return {
            ...step,
            status: isStarted ? "active" : "completed",
            detail: evt.status,
          };
        }
        // Reset downstream steps back to pending when reflection loops to search_scrape
        if (nodeId === "search_scrape" && isStarted && i > idx) {
          return { ...step, status: "pending", detail: undefined };
        }
        return step;
      });
    });
  };

  const handleRunResearch = async (overrideTopic?: string) => {
    const targetTopic = (overrideTopic ?? prompt).trim();
    if (!targetTopic || isStreaming) return;

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    resetWorkbenchForRun(targetTopic);
    setPrompt("");
    setIsStreaming(true);
    if (devMode) {
      setRightOpen(true);
    }
    runStartTimeRef.current = Date.now();
    setElapsedSeconds(0);

    try {
      await streamResearchSession({
        topic: targetTopic,
        maxIterations,
        retainCollection,
        providerConfig,
        signal: controller.signal,
        onStatus: (evt) => {
          if (evt.trace_id) setTraceId(evt.trace_id);
          if (evt.trace_url) setTraceUrl(evt.trace_url);
          if (evt.outline?.length) {
            outlineRef.current = evt.outline;
            setOutline(evt.outline);
          }
          if (evt.search_queries?.length) setSearchQueries(evt.search_queries);
          if (evt.scraped_urls?.length) setScrapedUrls(evt.scraped_urls);
          if (typeof evt.iteration === "number") setIteration(evt.iteration);
          if (evt.section) setActiveSection(evt.section);

          updateStepFromStatus(evt);
          setInspectorLogs((prev) => [...prev, `[${evt.node}] ${evt.status}`]);
        },
        onSynthesisTokens: (chunk, meta) => {
          if (meta.section) setActiveSection(meta.section);
          sectionDraftRef.current = applySynthesisChunk(sectionDraftRef.current, {
            chunk,
            section: meta.section,
            replace: meta.replace,
          });
          setReportMarkdown(
            assembleReportMarkdown({
              topic: topicRef.current,
              outline: outlineRef.current,
              state: sectionDraftRef.current,
            })
          );
        },
        onInspectorLogTokens: (chunk, node) => {
          setInspectorLogs((prev) => {
            const prefix = `[${node}:stream] `;
            if (prev.length > 0 && prev[prev.length - 1].startsWith(prefix)) {
              const updated = [...prev];
              updated[updated.length - 1] = updated[updated.length - 1] + chunk;
              return updated;
            }
            return [...prev, `${prefix}${chunk}`];
          });
        },
        onChunkPreview: (chunks) => {
          setChunkPreviewMap((prev) => mergeChunkPreviewMap(prev, chunks));
        },
        onCitationMap: (map) => {
          setCitationMap(map);
        },
        onDone: (evt) => {
          if (evt.final_report) {
            setReportMarkdown(evt.final_report);
          }
          setChunkPreviewMap({});
          setActiveSessionId(evt.session_id);
          setElapsedSeconds(evt.wall_clock_seconds);
          setActiveSection(null);
          setSteps((prev) => prev.map((s) => ({ ...s, status: "completed" })));
          setInspectorLogs((prev) => [
            ...prev,
            `[done] Completed in ${evt.wall_clock_seconds}s (${evt.iterations} reflection iterations)`,
          ]);
          void refreshSessions();
        },
        onError: (evt) => {
          setInspectorLogs((prev) => [
            ...prev,
            `[error:${evt.node || "agent"}] ${evt.error}`,
          ]);
          setSteps((prev) =>
            prev.map((s) =>
              s.id === evt.node ? { ...s, status: "error", detail: evt.error } : s
            )
          );
          setInspectorTab("logs");
        },
      });
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        setInspectorLogs((prev) => [...prev, "[aborted] Research run stopped by user."]);
      } else {
        setInspectorLogs((prev) => [...prev, `[error] ${String(err)}`]);
        setInspectorTab("logs");
      }
    } finally {
      setIsStreaming(false);
      abortControllerRef.current = null;
    }
  };

  const handleStopResearch = () => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
  };

  const handleJumpToSection = (heading: string) => {
    setActiveSection(heading);
    const id = slugifyHeading(heading);
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  const handleInspectSource = (citationId: string) => {
    if (!devMode) return;
    setHighlightedCitation(citationId);
    setRightOpen(true);
    setInspectorTab("sources");
  };

  const handleExportMarkdown = async () => {
    if (!reportMarkdown) return;
    await exportMarkdownFile(sanitizeFilename(topic), reportMarkdown);
  };

  const handlePrintPdf = () => {
    if (!reportMarkdown) return;
    window.print();
  };

  const handleOpenTrace = () => {
    if (!traceUrl) return;
    void openPhoenixWindow(traceUrl);
  };

  const handleStartService = async (service: ServiceName) => {
    setHealth((prev) => {
      if (!prev) return prev;
      const deps = { ...prev.dependencies };
      if (service === "ollama") {
        deps.ollama = { ...deps.ollama, status: "starting", detail: undefined };
      } else if (service === "qdrant") {
        deps.qdrant = { ...deps.qdrant, status: "starting", detail: undefined };
      } else {
        deps.telemetry = { ...deps.telemetry, status: "starting", detail: undefined };
      }
      return { ...prev, dependencies: deps };
    });

    try {
      await startService(service);
      const h = await fetchHealth();
      setHealth(h);
    } catch (err) {
      setInspectorLogs((prev) => [
        ...prev,
        `[service:${service}] Failed to trigger start: ${String(err)}`,
      ]);
    }
  };

  const activeNode = steps.find((s) => s.status === "active");
  const activeNodeBaseLabel = activeNode
    ? devMode
      ? activeNode.label
      : CUSTOMER_NODE_LABELS[activeNode.id]
    : devMode
    ? "Running"
    : "Researching";
  const activeNodeLabel = activeNode
    ? activeSection && activeNode.id === "synthesis"
      ? `${activeNodeBaseLabel}: ${activeSection}`
      : activeNodeBaseLabel
    : activeNodeBaseLabel;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-rail text-ink-primary">
      <TopBar
        topic={topic}
        isStreaming={isStreaming}
        activeNodeLabel={activeNodeLabel}
        devMode={devMode}
        onToggleDevMode={toggleDevMode}
        readingTheme={readingTheme}
        onToggleReadingTheme={() =>
          setReadingTheme((prev) => (prev === "obsidian" ? "paper" : "obsidian"))
        }
        leftOpen={leftOpen}
        onToggleLeft={() => setLeftOpen((prev) => !prev)}
        rightOpen={rightOpen}
        onToggleRight={() => setRightOpen((prev) => !prev)}
        hasReport={Boolean(reportMarkdown)}
        traceUrl={traceUrl}
        onOpenTrace={handleOpenTrace}
        onExportMarkdown={handleExportMarkdown}
        onPrintPdf={handlePrintPdf}
      />

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {leftOpen && (
          <LeftSidebar
            sessions={sessions}
            activeSessionId={activeSessionId}
            outline={outline}
            activeSection={activeSection}
            isStreaming={isStreaming}
            onNewSession={handleNewSession}
            onSelectSession={handleSelectSession}
            onDeleteSession={handleDeleteSession}
            onJumpToSection={handleJumpToSection}
          />
        )}

        <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
          <ReportCanvas
            topic={topic}
            markdown={reportMarkdown}
            citationMap={citationMap}
            chunkPreviewMap={chunkPreviewMap}
            isStreaming={isStreaming}
            activeSection={activeSection}
            readingTheme={readingTheme}
            devMode={devMode}
            onInspectSource={handleInspectSource}
            onQuickPrompt={(sample) => {
              setPrompt(sample);
              composerRef.current?.focus();
            }}
          />

          <ComposerBar
            inputRef={composerRef}
            prompt={prompt}
            onPromptChange={setPrompt}
            maxIterations={maxIterations}
            onMaxIterationsChange={setMaxIterations}
            retainCollection={retainCollection}
            onRetainCollectionChange={setRetainCollection}
            providerConfig={providerConfig}
            isStreaming={isStreaming}
            devMode={devMode}
            onSubmit={() => void handleRunResearch()}
            onStop={handleStopResearch}
            onOpenProviderModal={() => setProviderModalOpen(true)}
          />
        </main>

        {devMode && rightOpen && (
          <AgentInspector
            steps={steps}
            iteration={iteration}
            maxIterations={activeMaxIterations}
            searchQueries={searchQueries}
            scrapedUrls={scrapedUrls}
            citationMap={citationMap}
            highlightedCitation={highlightedCitation}
            inspectorLogs={inspectorLogs}
            traceId={traceId}
            traceUrl={traceUrl}
            activeTab={inspectorTab}
            devMode={devMode}
            onTabChange={setInspectorTab}
            onOpenTrace={handleOpenTrace}
          />
        )}
      </div>

      <StatusBar
        health={health}
        providerConfig={providerConfig}
        elapsedSeconds={elapsedSeconds}
        citationCount={Object.keys(citationMap).length}
        iterationLabel={`iter ${iteration}/${activeMaxIterations}`}
        devMode={devMode}
        onStartService={(svc) => void handleStartService(svc)}
        onOpenPhoenix={(url) => void openPhoenixWindow(url)}
      />

      <ProviderModal
        open={providerModalOpen}
        modelsInfo={modelsInfo}
        value={providerConfig}
        devMode={devMode}
        onClose={() => setProviderModalOpen(false)}
        onSave={handleSaveProviderConfig}
      />
    </div>
  );
}
