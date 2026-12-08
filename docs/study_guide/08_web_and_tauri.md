# Chapter 08 — Next.js Workbench UI, Custom Citation Markdown & Tauri v2 Desktop Shell

> **Progress:** `78% → 88%`  
> **Layer Role:** Implements the IDE-style 3-pane research workbench (`web/`) with 60 FPS `requestAnimationFrame`-batched SSE consumption, live & post-compile interactive citations, KaTeX math rendering, Obsidian/Paper reading themes, and an optional Rust Tauri v2 native desktop shell (`src-tauri/`).  
> **Prerequisites:** [07_api_backend.md](./07_api_backend.md)  
> **Downstream Consumers:** End users (browser at `:3000` or desktop Tauri binary) and [11_verification_and_tests.md](./11_verification_and_tests.md) (`web/lib/*.test.ts`).

---

## 1. Conceptual References

- **Frontend Streaming, MDAST & Static Export Theory:** [web/web_jargon_explainer.md](../../web/web_jargon_explainer.md#L1-L170)
- **Tauri Sidecar, IPC & ACLs:** [src-tauri/tauri_jargon_explainer.md](../../src-tauri/tauri_jargon_explainer.md#L1-L125)
- **Directory Inventories:** [web/lib/README.md](../../web/lib/README.md#L1-L9), [web/components/README.md](../../web/components/README.md#L1-L11)

> [!NOTE]
> **Tauri Packaging Scope:** [src-tauri/tauri.conf.json](../../src-tauri/tauri.conf.json#L26-L28) keeps `"bundle": {"active": false}` and [src-tauri/src/lib.rs](../../src-tauri/src/lib.rs#L17-L71) locates the repo tree via `find_project_root()` (`api/main.py` + `pyproject.toml`), meaning Tauri currently runs as a workspace-backed desktop wrapper (`cargo tauri dev`) rather than a self-contained installer with a PyInstaller sidecar.

---

## 2. Ordered Reading Checklist

Read from build configs and shared types -> streaming & Markdown libs -> Workbench coordinator & components -> Tauri Rust host:

1. [web/next.config.mjs](../../web/next.config.mjs#L1-L10), [web/tsconfig.json](../../web/tsconfig.json#L1-L26), [web/tailwind.config.ts](../../web/tailwind.config.ts#L1-L48), [web/postcss.config.js](../../web/postcss.config.js#L1-L6), [web/.eslintrc.json](../../web/.eslintrc.json#L1-L3)
2. [web/lib/types.ts](../../web/lib/types.ts#L1-L152) — Shared TypeScript contracts matching FastAPI SSE payloads
3. [web/lib/api-client.ts](../../web/lib/api-client.ts#L1-L128) — REST helpers + Tauri IPC/Dialog bridges
4. [web/lib/sse-client.ts](../../web/lib/sse-client.ts#L1-L257) — Fetch `ReadableStream` SSE parser + `rAF` batcher
5. [web/lib/report-sections.ts](../../web/lib/report-sections.ts#L1-L183) — Section draft state machine & live `chunk_preview` numbering
6. [web/lib/remark-citations.ts](../../web/lib/remark-citations.ts#L1-L84) & [web/lib/markdown-utils.ts](../../web/lib/markdown-utils.ts#L1-L37) — MDAST citation & KaTeX helpers
7. [web/app/layout.tsx](../../web/app/layout.tsx#L1-L22), [web/app/globals.css](../../web/app/globals.css#L1-L292), [web/app/page.tsx](../../web/app/page.tsx#L1-L653) — Master workbench state
8. Workbench UI components (`web/components/workbench/`): `TopBar.tsx`, `LeftSidebar.tsx`, `ComposerBar.tsx`, `ReportCanvas.tsx`, `CitationPopover.tsx`, `AgentInspector.tsx`, `ProviderModal.tsx`, `StatusBar.tsx`
9. Tauri v2 shell (`src-tauri/`): `Cargo.toml`, `tauri.conf.json`, `tauri.dev.conf.json`, `capabilities/default.json`, `build.rs`, `src/main.rs`, `src/lib.rs`

---

## 3. Frontend Stream & AST Data Flow

```mermaid
flowchart TD
    Page["web/app/page.tsx<br/>(WorkbenchPage state + AbortController)"] --> SSE["web/lib/sse-client.ts<br/>Fetch ReadableStream + TextDecoder + rAF"]
    SSE -- "token (synthesis/agent)" --> Draft["web/lib/report-sections.ts<br/>applySynthesisChunk() + assembleReportMarkdown()"]
    SSE -- "chunk_preview" --> Prev["mergeChunkPreviewMap()<br/>(live [^chunk_id] badges)"]
    SSE -- "citation_map" --> CiteMap["Final CitationMap ([1], [2])"]
    SSE -- "token (planner/reflect)" --> Logs["AgentInspector Logs Tab"]
    SSE -- "agent_status" --> Steps["Pipeline 6-Step Progress + Outline + URLs"]

    Draft --> Canvas["ReportCanvas.tsx"]
    Prev --> Canvas
    CiteMap --> Canvas
    Canvas --> MathPad["normalizeInlineLatexSpacing()"] --> Remark["react-markdown + remarkGfm + remarkMath + remarkCitations"] --> Popover["CitationPopover.tsx"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 Frontend Build Configs & Root Shell

- **[web/next.config.mjs](../../web/next.config.mjs) (10L):** Sets `output: "export"` (`L4`) and `images: { unoptimized: true }` (`L5-L7`) so Next.js compiles to static HTML/JS/CSS in `web/out/`—required by both Tauri's `frontendDist` and FastAPI's optional `SERVE_STATIC_WEB` mount.
- **[web/tailwind.config.ts](../../web/tailwind.config.ts) (48L):** Defines the dark IDE palette tokens (`rail: #0c0d10`, `canvas: #111216`, `panel: #16181e`, `elevated: #1e212a`, `hairline: #242732`, `accent: #5b8def`, `ink.*`) and Inter / JetBrains Mono font stacks.
- **[web/tsconfig.json](../../web/tsconfig.json) (26L), [postcss.config.js](../../web/postcss.config.js) (6L), [.eslintrc.json](../../web/.eslintrc.json) (3L):** Strict TypeScript with `@/*` path alias (`L21`), Tailwind + Autoprefixer, and `next/core-web-vitals` linting.
- **[web/app/layout.tsx](../../web/app/layout.tsx) (22L) & [web/app/globals.css](../../web/app/globals.css) (292L):** Server Component shell exporting Next.js `metadata` (`L4-L7`), importing `katex/dist/katex.min.css` globally (`L2`), custom scrollbar styles (`L30-L46`), `.workbench-prose` (Obsidian dark) and `.workbench-prose-paper` (light reading theme) styles (`L49-L237`), and `@media print` academic PDF layout rules hiding `.no-print` chrome (`L240-L292`).

---

### 4.2 Core Client & Markdown Libraries (`web/lib/`)

- **[web/lib/types.ts](../../web/lib/types.ts) (152L):** Mirrors FastAPI schemas (`ProviderId`, `ProviderPreset`, `ModelsResponse`, `ServiceName`, `DependencyHealth`, `HealthResponse`, `CitationMetadata`, `ChunkPreviewItem`, `AgentStatusEvent`, `TokenEvent`, `DoneEvent`, `ErrorEvent`, `SessionSummary`, `SessionRecord`, `PipelineNodeId`, `NodeStepState`). Notice `ProviderConfig.rememberKeyLocally` (`L26`) is strictly client-side.

- **[web/lib/api-client.ts](../../web/lib/api-client.ts) (128L):**
  - `getApiBaseUrl` (`L9-L15`): Uses `NEXT_PUBLIC_API_URL` or defaults to `"http://127.0.0.1:8000"`.
  - `isTauriRuntime` (`L17-L19`): Checks `"__TAURI_INTERNALS__" in window`.
  - REST wrappers (`L21-L82`): `fetchHealth`, `startService`, `fetchModels`, `fetchSessions`, `fetchSessionById`, `deleteSessionById` (`cache: "no-store"`).
  - Dual-environment native bridges (`L84-L128`):
    - `exportMarkdownFile(filename, content)` uses dynamic imports of `@tauri-apps/plugin-dialog` (`save`) + `@tauri-apps/plugin-fs` (`writeTextFile`) in Tauri, falling back gracefully to a browser `Blob` anchor download (`L105-L114`).
    - `openPhoenixWindow(url)` calls Tauri IPC `invoke("open_phoenix_window", { url })` or falls back to `window.open(..., "_blank", "noopener,noreferrer")` (`L117-L128`).

- **[web/lib/sse-client.ts](../../web/lib/sse-client.ts) (257L):**
  - Exports `SynthesisTokenMeta`, `StreamResearchParams`, and `streamResearchSession`.
  - **Design Rationale ("Why"):** Native browser `EventSource` only supports `GET` requests without request bodies or custom cancellation hooks; `streamResearchSession` drives `POST /api/research/stream` via `fetch` + `response.body.getReader()` + streaming `TextDecoder("utf-8")` (`L118-L135`).
  - **Frame Parsing (`L135-L250`):** Splits incoming chunks on `/\r?\n/`, tracks `event:` and multiline `data:` lines, skips SSE keepalive comments (`:`), and calls `dispatchFrame()` on blank lines (plus handles trailing non-newline-terminated frames on EOF at `L245-L250`).
  - **60 FPS Batching & Section Boundary Flushing (`L54-L101`, `L156-L201`):**
    - Synthesis (`node === "synthesis" || node === "agent"`) and inspector log (`planner`, `reflection`) tokens buffer separately and flush once per `window.requestAnimationFrame` (`scheduleFlush`).
    - Whenever `(section, iteration, isRevision)` changes or `tok.replace` is True, `flushBuffers()` executes synchronously first (`L173-L175`) so tokens never leak across section headers!
    - Uses `startedSynthesisPasses` (`"${section}::${iteration}"`) and `seenSections` (`L62-L63`, `L182-L190`) to decide `synthReplace`: either explicit `replace: true` (`section_sync`), an explicit revision (`nextIsRevision`), or a section key seen in an earlier pass overwrites the old draft on its first token batch instead of appending duplicate prose!

- **[web/lib/report-sections.ts](../../web/lib/report-sections.ts) (183L):**
  - `SectionDraftState`, `SynthesisChunkUpdate`, & `createEmptySectionDraftState()` + `applySynthesisChunk` (`L26-L54`): Immutably updates `sections[section]` (or `preamble` when `section` is null) in append or `replace` mode while recording first-seen insertion order in `fallbackOrder`.
  - `formatSectionMarkdown` & `assembleReportMarkdown` (`L71-L112`): Orders sections by `outline` first, then `fallbackOrder`, matching Python `compiler_node` (`/^##(?!#)\s+/` guard at `L61` so H3 drafts still receive `## {title}`).
  - `canonicalizePreviewUrl` (`L114-L125`) & `mergeChunkPreviewMap` (`L131-L183`): Deduplicates streaming `chunk_preview` URLs using the exact same normalization rules as Python `_normalize_reference_url` (`agent/nodes/compile.py`) and indexes both full `chunk_id` and `cid.slice(0, 8)` (`L177-L179`) so `[^chunk_id]` tags render numbered interactive badges while streaming!

- **[web/lib/remark-citations.ts](../../web/lib/remark-citations.ts) (84L):**
  - Defines `MdastNode`, `SKIP_CITATION_PARENTS` (`L8-L14`), and custom Remark AST plugin `remarkCitations` matching `/\[(?:\^([a-zA-Z0-9_-]+)|(\d+))\]/g` (`L21`) inside `text` nodes while skipping `code`, `inlineCode`, `link`, `linkReference`, and `definition` parents.
  - Emits safe MDAST nodes (`hName: "span"` with `data-chunk-id` or `data-citation-id` at `L51-L59`) rather than injecting raw HTML, keeping `react-markdown` safe without `rehype-raw`.

- **[web/lib/markdown-utils.ts](../../web/lib/markdown-utils.ts) (37L):**
  - Exact TypeScript counterpart (`CODE_SEGMENT_REGEX`, `INLINE_MATH_REGEX`, `normalizeInlineLatexSpacing`) to Python `normalize_inline_latex_spacing` (`agent/nodes/compile.py#L44-L63`), padding `$...$` math adjacent to prose tokens while leaving fenced/inline code blocks, `$$...$$`, `\$`, and currency (`$50`) untouched.

---

### 4.3 Master Coordinator: [web/app/page.tsx](../../web/app/page.tsx) (653 lines)

Coordinates adaptive health polling, local provider config persistence, session replay, and live SSE streaming.

- **Adaptive Health Polling & Auto-Refresh** ([page.tsx](../../web/app/page.tsx#L147-L216))
  - Initial mount probes `/health`, then triggers `refreshModels()` and `refreshSessions()` (`L167-L170`).
  - Interval polls every `1500 ms` while `!health || anyServiceStarting`, throttling down to `15000 ms` once dependencies settle (`L191`). Whenever Ollama transitions to `"online"`, `refreshModels()` reloads installed Ollama tags (`L159-L163`, `L200-L205`).
- **Keyboard Shortcuts, Constants & Local Storage** ([page.tsx](../../web/app/page.tsx#L1-L262))
  - Defines `INITIAL_STEPS` and `PROVIDER_STORAGE_KEY = "deepsearch.provider_config.v1"` plus `sanitizeFilename` for `.md` downloads.
  - `Ctrl/Cmd+B` toggles `LeftSidebar`, `Ctrl/Cmd+J` toggles `AgentInspector`, `Ctrl/Cmd+K` focuses `ComposerBar`.
  - `handleSaveProviderConfig` (`L248-L262`) persists config under `PROVIDER_STORAGE_KEY` and strips `apiKey` unless `rememberKeyLocally` is checked (`L256`).
- **Research Lifecycle (`handleRunResearch`, `updateStepFromStatus`)** ([page.tsx](../../web/app/page.tsx#L345-L482))
  - Creates a fresh `AbortController` (`L373-L375`), resets refs/state (`resetWorkbenchForRun` at `L264-L284`), and starts a 200ms elapsed timer (`L219-L227`).
  - `updateStepFromStatus` (`L345-L367`): Marks active/completed steps and—when `"search_scrape"` restarts during a reflection cycle—resets downstream steps (`ingestion`..`compiler`) back to `"pending"` (`L361-L363`).
  - `onDone` (`L438-L452`): Swaps in authoritative `evt.final_report`, clears temporary `chunkPreviewMap({})`, marks all 6 steps `"completed"`, and calls `refreshSessions()`.
  - `handleSelectSession` (`L294-L328`): Hydrates saved dossiers cleanly into the exact same UI state without re-running the agent.

---

### 4.4 Workbench Components (`web/components/workbench/`)

- **[TopBar.tsx](../../web/components/workbench/TopBar.tsx) (164L):** (`TopBarProps`) Displays sidebar toggles, topic breadcrumb, live amber pulsing active node pill (`activeNodeLabel`), Obsidian/Paper theme toggle, conditional Phoenix Trace button, `.md` export, and browser Print/PDF trigger.
- **[LeftSidebar.tsx](../../web/components/workbench/LeftSidebar.tsx) (156L):** (`LeftSidebarProps`, `formatRelativeDate`) Shows `"New"` reset button (disabled while streaming), clickable `Outline` navigation jumping via `slugifyHeading`, and saved `Sessions` history cards with hover delete (`e.stopPropagation()` at `L140`).
- **[ComposerBar.tsx](../../web/components/workbench/ComposerBar.tsx) (143L):** (`ComposerBarProps`) `Ctrl/Cmd+Enter` prompt textarea (`L36-L43`), provider modal pill, `Depth` selector (`maxIterations`: `0, 1, 2, 3, 5`), `Retain RAG` checkbox (`retainCollection`), and `Run`/`Stop` button.
- **[ReportCanvas.tsx](../../web/components/workbench/ReportCanvas.tsx) (280L):** (`ReportCanvasProps`)
  - Renders three states: empty onboarding with quick-prompt buttons (`L196-L235`), early-run pulsing placeholder (`L236-L251`), and Raw Markdown vs. `ReactMarkdown` (`remarkGfm`, `remarkMath`, `remarkCitations`, `rehypeKatex` at `L252-L275`).
  - Custom `h2`/`h3` renderers extract heading text (`extractText`) to inject `id={slugifyHeading(text)}` (`L63-L78`) for sidebar outline jumps; custom `span` renderer (`L86-L119`) dispatches `data-citation-id` -> `CitationPopover(citationMap)` and `data-chunk-id` -> `CitationPopover(chunkPreviewMap)` (supporting both full and 8-char chunk IDs).
- **[CitationPopover.tsx](../../web/components/workbench/CitationPopover.tsx) (142L):** (`CitationPopoverProps`) Renders clickable `[N]` / `[chunk]` badges that open an outside-click/Esc-dismissible floating card (`L38-L61`) showing source title, `safeHostname` external link, quoted `snippet` (`line-clamp-5`), and `chunk_id`, while highlighting the source in `AgentInspector` (`onInspectSource`).
- **[AgentInspector.tsx](../../web/components/workbench/AgentInspector.tsx) (341L):** (`AgentInspectorProps`, `StepIcon`, `safeDomain`) Left-edge drag-resizable drawer (`280–540 px`, `L69-L90`) with three tabs: `Pipeline` (6 node cards, search queries, scraped domains), `Sources` (compiled `citationMap` sorted numerically or fallback `scrapedUrls` during streaming), and `Logs` (Phoenix trace deep-link card + raw node token log stream).
- **[ProviderModal.tsx](../../web/components/workbench/ProviderModal.tsx) (325L):** (`ProviderModalProps`) Configures `ollama`, `openrouter`, `openai`, `anthropic`, and `custom` providers, showing live Ollama status, `.env key available` badge (`has_env_key`), masked API key input, and opt-in `rememberKeyLocally` checkbox.
- **[StatusBar.tsx](../../web/components/workbench/StatusBar.tsx) (225L):** (`StatusBarProps`, `StatusDot`, `statusLabel`) Bottom 24px bar with interactive `Ollama`, `Qdrant`, and `Phoenix` pills (`online`, `starting...`, `offline`, `disabled`, `error`)—one-clicking `offline`/`disabled` calls `onStartService`, clicking `online` Phoenix opens the trace UI, and clicking `error` opens a diagnostic detail popover (`L86-L105`, `L141-L201`).

---

### 4.5 Tauri v2 Desktop Shell (`src-tauri/`)

- **Manifests & Capabilities:**
  - [src-tauri/Cargo.toml](../../src-tauri/Cargo.toml) (20L): Crate `deepsearch-local-desktop` using `tauri = "2"`, `tauri-plugin-dialog`, `tauri-plugin-fs`, `serde`, `serde_json`.
  - [src-tauri/tauri.conf.json](../../src-tauri/tauri.conf.json) (30L) & [tauri.dev.conf.json](../../src-tauri/tauri.dev.conf.json) (6L): Builds static `../web/out` via `npm --prefix web run build` (or `npm --prefix web run dev` on `:3000` in dev mode) for main window (`1440x900`, min `1024x680`, `"csp": null`).
  - [src-tauri/capabilities/default.json](../../src-tauri/capabilities/default.json) (11L): Restricts `core:default`, `dialog:allow-save`, and `fs:allow-write-text-file` strictly to windows `["main", "phoenix-trace"]`.
  - [src-tauri/build.rs](../../src-tauri/build.rs) (3L) & [src-tauri/src/main.rs](../../src-tauri/src/main.rs) (5L): Standard Tauri v2 build script and binary entrypoint delegating to `deepsearch_local_desktop_lib::run()`.
- **[src-tauri/src/lib.rs](../../src-tauri/src/lib.rs) (151 lines):**
  - `is_port_open("127.0.0.1:8000")` (`L10-L15`): Probes localhost with a `250 ms` `TcpStream` timeout; if FastAPI is already running, Tauri reuses it (`BackendProcess` remains `None` at `L41-L43`).
  - `find_project_root()` (`L17-L38`): Walks parent directories from `current_dir()` and `current_exe()` searching for `api/main.py` and `pyproject.toml`.
  - `spawn_fastapi_backend()` (`L40-L71`): Prefers `.venv/bin/uvicorn` over `uv run uvicorn`, binding `127.0.0.1:8000` with silenced stdout/stderr (`Stdio::null()`).
  - `open_phoenix_window(app, url)` (`L74-L98`): Validates that `url` starts with `http://127.0.0.1:` or `http://localhost:` (`L76-L78`), reuses any existing `"phoenix-trace"` window (`L84-L88`), or creates a `1280x820` external WebView window.
  - `terminate_gracefully` (`L100-L120`) & `run()` (`L123-L151`): On `RunEvent::Exit`, sends `kill -TERM` and polls `try_wait()` for up to `2.5s` (`25 * 100 ms`) so FastAPI's lifespan handler shuts down Phoenix and owned services before falling back to `SIGKILL`.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 08 (Next.js Workbench & Tauri v2 Shell)** in `DeepSearchLocal`. Read `web/lib/sse-client.ts`, `web/lib/report-sections.ts`, `web/lib/remark-citations.ts`, `web/app/page.tsx`, and `src-tauri/src/lib.rs`. Explain: (1) why `sse-client.ts` replaces `EventSource` with `ReadableStream` + `rAF` and flushes buffers on section changes, (2) how `remarkCitations` + `ReportCanvas` render both live `[^chunk_id]` tags and final `[1]` tags safely, and (3) how `src-tauri/src/lib.rs` spawns and shuts down FastAPI cleanly without hijacking an existing dev server. Quiz me on 3 edge cases afterwards.

### Self-Check Questions

1. **Why can't `web/lib/sse-client.ts` use the browser's built-in `EventSource` class?**
   <details>
   <summary>Answer</summary>
   <code>EventSource</code> only supports HTTP <code>GET</code> requests without JSON request bodies (<code>topic</code>, <code>max_iterations</code>, <code>provider</code>, <code>api_key</code>) and lacks <code>AbortSignal</code> cancellation support. Using <code>fetch</code> + <code>ReadableStream</code> supports <code>POST</code> JSON payloads and immediate stream cancellation.
   </details>

2. **How does `sse-client.ts` prevent revised sections or `section_sync` corrections from duplicating text in `ReportCanvas`?**
   <details>
   <summary>Answer</summary>
   It flushes any queued buffer before switching `(section, iteration, isRevision)`, then sets `replace: true` on the first flushed batch whenever `tok.replace` is set, `isRevision` is true, or `seenSections` already contains that section key—causing `applySynthesisChunk` to overwrite that section instead of appending.
   </details>

3. **How does `src-tauri/src/lib.rs` protect both an already-running FastAPI dev server and the `open_phoenix_window` IPC command?**
   <details>
   <summary>Answer</summary>
   <code>spawn_fastapi_backend</code> probes <code>127.0.0.1:8000</code> first and returns <code>None</code> if already open so <code>RunEvent::Exit</code> never kills an external backend. Meanwhile, <code>open_phoenix_window</code> rejects any URL not starting with <code>http://127.0.0.1:</code> or <code>http://localhost:</code> so IPC cannot open arbitrary remote sites.
   </details>
