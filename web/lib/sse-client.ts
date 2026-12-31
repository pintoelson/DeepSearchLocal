import { getApiBaseUrl } from "./api-client";
import type {
  AgentStatusEvent,
  ChunkPreviewItem,
  CitationMap,
  DoneEvent,
  ErrorEvent,
  ProviderConfig,
  TokenEvent,
} from "./types";

export interface SynthesisTokenMeta {
  section?: string | null;
  iteration: number;
  isRevision: boolean;
  replace: boolean;
}

export interface StreamResearchParams {
  topic: string;
  maxIterations: number;
  retainCollection: boolean;
  providerConfig: ProviderConfig;
  signal: AbortSignal;
  onStatus: (event: AgentStatusEvent) => void;
  onSynthesisTokens: (chunk: string, meta: SynthesisTokenMeta) => void;
  onInspectorLogTokens: (chunk: string, node: string) => void;
  onChunkPreview?: (chunks: ChunkPreviewItem[]) => void;
  onCitationMap: (map: CitationMap) => void;
  onDone: (event: DoneEvent) => void;
  onError: (event: ErrorEvent) => void;
}

/**
 * Consumes POST /api/research/stream via Fetch ReadableStream + TextDecoder
 * and batches high-frequency token updates at display refresh rate (rAF).
 */
export async function streamResearchSession(params: StreamResearchParams): Promise<void> {
  const {
    topic,
    maxIterations,
    retainCollection,
    providerConfig,
    signal,
    onStatus,
    onSynthesisTokens,
    onInspectorLogTokens,
    onChunkPreview,
    onCitationMap,
    onDone,
    onError,
  } = params;

  let synthBuffer = "";
  let synthSection: string | null | undefined = null;
  let synthIteration = 0;
  let synthIsRevision = false;
  let synthReplace = false;
  let logBuffer = "";
  let logNode = "agent";
  let rafId: number | null = null;
  const startedSynthesisPasses = new Set<string>();
  const seenSections = new Set<string>();

  const flushBuffers = () => {
    rafId = null;
    if (synthBuffer.length > 0) {
      const payload = synthBuffer;
      const section = synthSection ?? null;
      const iteration = synthIteration;
      const isRevision = synthIsRevision;
      const replace = synthReplace;
      const passKey = `${section ?? ""}::${iteration}`;

      synthBuffer = "";
      synthReplace = false;
      startedSynthesisPasses.add(passKey);
      if (section !== null) {
        seenSections.add(section);
      }

      onSynthesisTokens(payload, {
        section,
        iteration,
        isRevision,
        replace,
      });
    }
    if (logBuffer.length > 0) {
      const payload = logBuffer;
      const node = logNode;
      logBuffer = "";
      onInspectorLogTokens(payload, node);
    }
  };

  const scheduleFlush = () => {
    if (rafId === null && typeof window !== "undefined") {
      rafId = window.requestAnimationFrame(flushBuffers);
    }
  };

  try {
    const body: Record<string, unknown> = {
      topic,
      max_iterations: maxIterations,
      retain_collection: retainCollection,
      provider: providerConfig.provider,
      model: providerConfig.model,
    };
    if (providerConfig.baseUrl?.trim()) {
      body.base_url = providerConfig.baseUrl.trim();
    }
    if (providerConfig.apiKey?.trim()) {
      body.api_key = providerConfig.apiKey.trim();
    }
    if (providerConfig.thinkingLevel) {
      body.thinking_level = providerConfig.thinkingLevel;
    }

    const response = await fetch(`${getApiBaseUrl()}/api/research/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok || !response.body) {
      const errText = await response.text().catch(() => "");
      throw new Error(errText || `Research stream failed with HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let residual = "";
    let currentEvent = "message";
    let dataLines: string[] = [];

    const dispatchFrame = () => {
      if (dataLines.length === 0) {
        currentEvent = "message";
        return;
      }
      const rawData = dataLines.join("\n");
      const evt = currentEvent;
      currentEvent = "message";
      dataLines = [];

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }

      if (evt === "token") {
        const tok = parsed as TokenEvent;
        const node = tok.node || "synthesis";
        if (node === "synthesis" || node === "agent") {
          if (!tok.token) {
            return;
          }
          const nextSection = tok.section ?? null;
          const nextIteration = typeof tok.iteration === "number" ? tok.iteration : 0;
          const nextIsRevision = Boolean(tok.is_revision);
          const forceReplace = Boolean(tok.replace);

          const keyChanged =
            nextSection !== synthSection ||
            nextIteration !== synthIteration ||
            nextIsRevision !== synthIsRevision;

          if ((keyChanged || forceReplace) && synthBuffer.length > 0) {
            flushBuffers();
          }

          if (keyChanged || forceReplace || synthBuffer.length === 0) {
            synthSection = nextSection;
            synthIteration = nextIteration;
            synthIsRevision = nextIsRevision;

            const passKey = `${nextSection ?? ""}::${nextIteration}`;
            if (forceReplace) {
              synthReplace = true;
            } else if (!startedSynthesisPasses.has(passKey)) {
              synthReplace =
                nextIsRevision || (nextSection !== null && seenSections.has(nextSection));
            } else {
              synthReplace = false;
            }
          }

          synthBuffer += tok.token;
        } else {
          if (logNode !== node && logBuffer.length > 0) {
            flushBuffers();
          }
          logNode = node;
          logBuffer += tok.token;
        }
        scheduleFlush();
      } else if (evt === "agent_status") {
        onStatus(parsed as AgentStatusEvent);
      } else if (evt === "chunk_preview") {
        if (Array.isArray(parsed)) {
          onChunkPreview?.(parsed as ChunkPreviewItem[]);
        }
      } else if (evt === "citation_map") {
        onCitationMap(parsed as CitationMap);
      } else if (evt === "done") {
        flushBuffers();
        onDone(parsed as DoneEvent);
      } else if (evt === "error") {
        flushBuffers();
        onError(parsed as ErrorEvent);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }

      residual += decoder.decode(value, { stream: true });
      const lines = residual.split(/\r?\n/);
      residual = lines.pop() ?? "";

      for (const line of lines) {
        if (line === "") {
          dispatchFrame();
          continue;
        }
        if (line.startsWith(":")) {
          continue;
        }
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }

    if (residual.length > 0) {
      if (residual.startsWith("data:")) {
        dataLines.push(residual.slice(5).trimStart());
      }
      dispatchFrame();
    }
    flushBuffers();
  } finally {
    if (rafId !== null && typeof window !== "undefined") {
      window.cancelAnimationFrame(rafId);
    }
  }
}
