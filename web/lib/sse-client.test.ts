import test from "node:test";
import assert from "node:assert/strict";
import { streamResearchSession, type SynthesisTokenMeta } from "./sse-client";
import {
  applySynthesisChunk,
  assembleReportMarkdown,
  createEmptySectionDraftState,
} from "./report-sections";

function createSseStream(frames: Array<{ event: string; data: unknown }>): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  const payload = frames
    .map((f) => `event: ${f.event}\ndata: ${JSON.stringify(f.data)}\n\n`)
    .join("");
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(payload));
      controller.close();
    },
  });
}

test("streamResearchSession separates sections and marks replace only on first batch of revision", async () => {
  const frames = [
    {
      event: "agent_status",
      data: {
        node: "planner",
        phase: "completed",
        status: "Done",
        iteration: 0,
        max_iterations: 2,
        search_queries: [],
        scraped_urls: [],
        outline: ["1. Intro", "2. Memory", "3. Latency"],
        sections_completed: 0,
      },
    },
    {
      event: "chunk_preview",
      data: [
        {
          chunk_id: "chunk_p1",
          title: "FlashAttention-3",
          url: "https://arxiv.org/html/2407.08608v2",
          snippet: "Preview snippet",
        },
      ],
    },
    // Iteration 0
    { event: "token", data: { token: "Intro ", node: "synthesis", section: "1. Intro", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "draft.", node: "synthesis", section: "1. Intro", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "Memory v0.", node: "synthesis", section: "2. Memory", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "Latency v0.", node: "synthesis", section: "3. Latency", iteration: 0, is_revision: false } },
    // Iteration 1 revision on section 2 only
    { event: "token", data: { token: "Memory ", node: "synthesis", section: "2. Memory", iteration: 1, is_revision: true } },
    { event: "token", data: { token: "revised ", node: "synthesis", section: "2. Memory", iteration: 1, is_revision: true } },
    { event: "token", data: { token: "v1.", node: "synthesis", section: "2. Memory", iteration: 1, is_revision: true } },
    {
      event: "done",
      data: {
        session_id: "abc123",
        topic: "Attention Study",
        final_report: "# Attention Study\n\nFinal",
        iterations: 2,
        wall_clock_seconds: 1.5,
      },
    },
  ];

  const received: Array<{ chunk: string; meta: SynthesisTokenMeta }> = [];
  const originalFetch = globalThis.fetch;
  const originalWindow = (globalThis as Record<string, unknown>).window;

  // Simulate browser rAF queueing all frames in one tick before flushing
  let pendingRafCallback: ((ts: number) => void) | null = null;
  (globalThis as Record<string, unknown>).window = {
    requestAnimationFrame(cb: (ts: number) => void) {
      pendingRafCallback = cb;
      return 1;
    },
    cancelAnimationFrame() {
      pendingRafCallback = null;
    },
  };

  globalThis.fetch = (async () =>
    new Response(createSseStream(frames), {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })) as typeof fetch;

  let draftState = createEmptySectionDraftState();
  let outline: string[] = [];
  const previews: unknown[] = [];

  try {
    await streamResearchSession({
      topic: "Attention Study",
      maxIterations: 2,
      retainCollection: false,
      providerConfig: { provider: "ollama", model: "deepsearch-3b:latest" },
      signal: new AbortController().signal,
      onStatus: (evt) => {
        if (evt.outline?.length) outline = evt.outline;
      },
      onSynthesisTokens: (chunk, meta) => {
        received.push({ chunk, meta });
        draftState = applySynthesisChunk(draftState, {
          chunk,
          section: meta.section,
          replace: meta.replace,
        });
        // Flush pending rAF if scheduled during multi-chunk simulation
        if (pendingRafCallback) {
          pendingRafCallback = null;
        }
      },
      onInspectorLogTokens: () => {},
      onChunkPreview: (chunks) => {
        previews.push(...chunks);
      },
      onCitationMap: () => {},
      onDone: () => {},
      onError: () => {},
    });
  } finally {
    globalThis.fetch = originalFetch;
    if (originalWindow === undefined) {
      delete (globalThis as Record<string, unknown>).window;
    } else {
      (globalThis as Record<string, unknown>).window = originalWindow;
    }
  }

  assert.equal(previews.length, 1);
  assert.deepEqual(received, [
    {
      chunk: "Intro draft.",
      meta: { section: "1. Intro", iteration: 0, isRevision: false, replace: false },
    },
    {
      chunk: "Memory v0.",
      meta: { section: "2. Memory", iteration: 0, isRevision: false, replace: false },
    },
    {
      chunk: "Latency v0.",
      meta: { section: "3. Latency", iteration: 0, isRevision: false, replace: false },
    },
    {
      chunk: "Memory revised v1.",
      meta: { section: "2. Memory", iteration: 1, isRevision: true, replace: true },
    },
  ]);

  const assembled = assembleReportMarkdown({
    topic: "Attention Study",
    outline,
    state: draftState,
  });
  assert.equal(
    assembled,
    [
      "# Attention Study",
      "## 1. Intro\n\nIntro draft.",
      "## 2. Memory\n\nMemory revised v1.",
      "## 3. Latency\n\nLatency v0.",
    ].join("\n\n")
  );
});

test("streamResearchSession resets replace flag after first rAF flush of a revised section and handles single-section revisions", async () => {
  const frames = [
    { event: "token", data: { token: "Pass0.", node: "synthesis", section: "1. Core", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "Pass1 part1 ", node: "synthesis", section: "1. Core", iteration: 1, is_revision: true } },
    { event: "token", data: { token: "part2.", node: "synthesis", section: "1. Core", iteration: 1, is_revision: true } },
    { event: "token", data: { token: "Pass2.", node: "synthesis", section: "1. Core", iteration: 2, is_revision: true } },
  ];

  const received: Array<{ chunk: string; meta: SynthesisTokenMeta }> = [];
  const originalFetch = globalThis.fetch;
  const originalWindow = (globalThis as Record<string, unknown>).window;

  const encoder = new TextEncoder();
  let controllerRef!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controllerRef = controller;
    },
  });

  let rafCb: ((ts: number) => void) | null = null;
  (globalThis as Record<string, unknown>).window = {
    requestAnimationFrame(cb: (ts: number) => void) {
      rafCb = cb;
      return 1;
    },
    cancelAnimationFrame() {
      rafCb = null;
    },
  };

  globalThis.fetch = (async () =>
    new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })) as typeof fetch;

  try {
    const runPromise = streamResearchSession({
      topic: "Single Section",
      maxIterations: 3,
      retainCollection: false,
      providerConfig: { provider: "ollama", model: "deepsearch-3b:latest" },
      signal: new AbortController().signal,
      onStatus: () => {},
      onSynthesisTokens: (chunk, meta) => {
        received.push({ chunk, meta });
      },
      onInspectorLogTokens: () => {},
      onCitationMap: () => {},
      onDone: () => {},
      onError: () => {},
    });

    const pushFrame = (f: { event: string; data: unknown }) => {
      controllerRef.enqueue(encoder.encode(`event: ${f.event}\ndata: ${JSON.stringify(f.data)}\n\n`));
    };

    pushFrame(frames[0]);
    pushFrame(frames[1]);
    await new Promise((r) => setTimeout(r, 10));
    if (rafCb) (rafCb as (ts: number) => void)(0);

    pushFrame(frames[2]);
    await new Promise((r) => setTimeout(r, 10));
    if (rafCb) (rafCb as (ts: number) => void)(0);

    pushFrame(frames[3]);
    controllerRef.close();
    await runPromise;
  } finally {
    globalThis.fetch = originalFetch;
    if (originalWindow === undefined) {
      delete (globalThis as Record<string, unknown>).window;
    } else {
      (globalThis as Record<string, unknown>).window = originalWindow;
    }
  }

  assert.deepEqual(received, [
    {
      chunk: "Pass0.",
      meta: { section: "1. Core", iteration: 0, isRevision: false, replace: false },
    },
    {
      chunk: "Pass1 part1 ",
      meta: { section: "1. Core", iteration: 1, isRevision: true, replace: true },
    },
    {
      chunk: "part2.",
      meta: { section: "1. Core", iteration: 1, isRevision: true, replace: false },
    },
    {
      chunk: "Pass2.",
      meta: { section: "1. Core", iteration: 2, isRevision: true, replace: true },
    },
  ]);
});

test("streamResearchSession honors explicit replace=true on mid-pass section_sync token events", async () => {
  const frames = [
    { event: "token", data: { token: "Good prose. ", node: "synthesis", section: "1. Core", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "Newly Retrieved Evidence Passages: raw", node: "synthesis", section: "1. Core", iteration: 0, is_revision: false } },
    { event: "token", data: { token: "Good prose.", node: "synthesis", section: "1. Core", iteration: 0, is_revision: false, replace: true } },
    { event: "token", data: { token: "Insufficient verified evidence.", node: "synthesis", section: "2. Missing", iteration: 0, is_revision: false, replace: true } },
  ];

  const received: Array<{ chunk: string; meta: SynthesisTokenMeta }> = [];
  let draftState = createEmptySectionDraftState();
  const originalFetch = globalThis.fetch;
  const originalWindow = (globalThis as Record<string, unknown>).window;

  const encoder = new TextEncoder();
  let controllerRef!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controllerRef = controller;
    },
  });

  let rafCb: ((ts: number) => void) | null = null;
  (globalThis as Record<string, unknown>).window = {
    requestAnimationFrame(cb: (ts: number) => void) {
      rafCb = cb;
      return 1;
    },
    cancelAnimationFrame() {
      rafCb = null;
    },
  };

  globalThis.fetch = (async () =>
    new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })) as typeof fetch;

  try {
    const runPromise = streamResearchSession({
      topic: "Section Sync",
      maxIterations: 1,
      retainCollection: false,
      providerConfig: { provider: "ollama", model: "deepsearch-3b:latest" },
      signal: new AbortController().signal,
      onStatus: () => {},
      onSynthesisTokens: (chunk, meta) => {
        received.push({ chunk, meta });
        draftState = applySynthesisChunk(draftState, {
          chunk,
          section: meta.section,
          replace: meta.replace,
        });
      },
      onInspectorLogTokens: () => {},
      onCitationMap: () => {},
      onDone: () => {},
      onError: () => {},
    });

    const pushFrame = (f: { event: string; data: unknown }) => {
      controllerRef.enqueue(encoder.encode(`event: ${f.event}\ndata: ${JSON.stringify(f.data)}\n\n`));
    };

    pushFrame(frames[0]);
    pushFrame(frames[1]);
    await new Promise((r) => setTimeout(r, 10));
    if (rafCb) (rafCb as (ts: number) => void)(0);

    pushFrame(frames[2]);
    pushFrame(frames[3]);
    controllerRef.close();
    await runPromise;
  } finally {
    globalThis.fetch = originalFetch;
    if (originalWindow === undefined) {
      delete (globalThis as Record<string, unknown>).window;
    } else {
      (globalThis as Record<string, unknown>).window = originalWindow;
    }
  }

  assert.equal(received[1].meta.replace, true);
  assert.equal(received[1].chunk, "Good prose.");
  assert.equal(received[2].meta.replace, true);
  assert.equal(draftState.sections["1. Core"], "Good prose.");
  assert.equal(draftState.sections["2. Missing"], "Insufficient verified evidence.");
});
