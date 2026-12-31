# Technical Explainer: Next.js 14 Reactive UI, SSE Stream Parsing & Interactive Citations

This document breaks down the frontend architecture, reactive stream processing algorithms, Markdown AST transformations, and design rationale behind **Section 3.7 (Next.js Web Workbench)** of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Fully Implemented — Phase 5 (PRD Section 3.7)**  
> The Next.js 14 App Router workbench (`web/app/layout.tsx`, `web/app/page.tsx`), modular workbench components (`web/components/workbench/*`), Fetch `ReadableStream` SSE consumer (`web/lib/sse-client.ts`), section-aware markdown assembler (`web/lib/report-sections.ts`), AST citation plugin (`web/lib/remark-citations.ts`), and Tauri desktop helpers (`web/lib/api-client.ts`) are implemented and verified by `npm test` (`tsx --test lib/*.test.ts`).

---

## 1. The Core Frontend Challenge: Real-Time Streaming Without UI Thrashing

A deep research frontend faces unique reactive state challenges that do not occur in traditional web applications:

1. **High-Frequency Stream Thrashing:**
   During report drafting, a local 3B SLM streams 30–40 tokens per second. If every single token triggered an immediate React state update, React would execute 30–40 full Markdown AST parses and virtual DOM reconciliations per second, causing stutter and main-thread contention.
2. **Multi-Channel State Demultiplexing & Section Revisions:**
   The frontend must parse one incoming SSE byte stream into independent UI stores:
   - Streaming synthesis prose (`token` events for `synthesis`/`agent`, including `replace: true` `section_sync` corrections and targeted revision loops)
   - Node-level reasoning logs (`token` events from `planner`, `reflection`, etc.)
   - Live evidence previews (`chunk_preview` events) and pipeline milestones (`agent_status`)
   - Final numbered citations (`citation_map`) and completion metadata (`done`)
3. **Dual-Phase Citation Hydration:**
   During live synthesis, the SLM emits temporary chunk hashes (`[^c8a1f29b4e10]`). After compilation, `compiler_node` converts them to sequential numbers (`[1]`, `[2]`). The Markdown AST pipeline must hydrate **both** formats into interactive clickable popovers seamlessly.

---

## 2. Next.js 14+ App Router & Workbench Architecture

The web dashboard is built on **Next.js 14** (`14.2.15`) using the App Router and static export compatibility for Tauri:

```mermaid
flowchart TD
    subgraph Server_Boundary [Server Boundary: React Server Component]
        Layout["app/layout.tsx\nDark Shell, katex.min.css, globals.css, Metadata"]
    end
    
    subgraph Client_Boundary [Client Boundary: 'use client' Workbench]
        Page["app/page.tsx (WorkbenchPage)\nSession, Health Polling, Provider & Stream Coordinator"]
        
        TopBar["components/workbench/TopBar.tsx\nSidebar Toggles, Theme (Obsidian/Paper), Dev Mode Toggle, Export"]
        LeftSidebar["components/workbench/LeftSidebar.tsx\nSaved Sessions History & Outline Navigation"]
        ReportCanvas["components/workbench/ReportCanvas.tsx\nStreamed Markdown + KaTeX + Remark Citations + Raw Toggle"]
        CitationPopover["components/workbench/CitationPopover.tsx\nHover-to-Preview & Click-to-Pin Source Card"]
        AgentInspector["components/workbench/AgentInspector.tsx\nProgress/Pipeline, Sources & Dev-Mode Logs Tabs"]
        ComposerBar["components/workbench/ComposerBar.tsx\nPrompt Input, Depth Presets & Dev-Mode RAG Toggle"]
        StatusBar["components/workbench/StatusBar.tsx\nAggregated Engine Health (Customer) or Service Pills (Dev)"]
        ProviderModal["components/workbench/ProviderModal.tsx\nOllama / OpenRouter / OpenAI / Anthropic / Custom Picker"]
    end
    
    Layout --> Page
    Page --> TopBar & LeftSidebar & ReportCanvas & AgentInspector & ComposerBar & StatusBar & ProviderModal
    ReportCanvas --> CitationPopover
```

### Server vs. Client Component Separation
- **Root Layout (`app/layout.tsx` — Server Component):** Injects `katex/dist/katex.min.css`, `globals.css`, page metadata (including `manifest.json` and `web/public/` icons), and the dark base viewport layout without shipping client-side state logic.
- **Interactive Workbench (`app/page.tsx` & `components/workbench/*` — `'use client'`):** Manages health polling (`1.5 s` while booting/starting services, `15 s` steady-state), persisted provider settings in `localStorage`, session loading, and live SSE streaming.

---

## 3. High-Throughput SSE Stream Processing: `ReadableStream` & `rAF` Batching

### Why Fetch + `ReadableStream` Instead of Native `EventSource`?
The browser's native `EventSource` API only supports `GET` requests and cannot send a JSON `POST` body (`topic`, `max_iterations`, `retain_collection`, `provider`, `model`, transient `api_key`) or use custom `AbortSignal` cancellation headers.

DeepSearch-Local uses **Fetch API with `ReadableStream`** (`web/lib/sse-client.ts`):

```mermaid
flowchart LR
    Network["POST /api/research/stream"] --> Reader[ReadableStreamDefaultReader]
    Reader --> Decoder["TextDecoder ('utf-8', stream: true)"]
    Decoder --> Parser["SSE Frame Parser (event: / data:)"]
    Parser --> Dispatcher{Event Type?}
    
    Dispatcher -- "event: token (synthesis)" --> SynthBuffer["rAF Synth Buffer -> report-sections.ts"]
    Dispatcher -- "event: token (other nodes)" --> LogBuffer["rAF Log Buffer -> AgentInspector Logs"]
    Dispatcher -- "event: agent_status" --> StatusState["Pipeline Steps, Outline, Trace URL"]
    Dispatcher -- "event: chunk_preview" --> PreviewState["chunkPreviewMap (Live [^chunk_id] Popovers)"]
    Dispatcher -- "event: citation_map" --> CitationState["Final Numbered Citation Registry"]
    Dispatcher -- "event: done / error" --> Finalize["Flush Buffers & Refresh Sessions"]
    
    SynthBuffer --> DOM["Flush to ReportCanvas @ <= 60 FPS"]
```

### Preventing React Re-Render Thrashing via `requestAnimationFrame`
In `web/lib/sse-client.ts`:
- Incoming synthesis tokens accumulate in `synthBuffer` (and non-synthesis node tokens in `logBuffer`).
- A `requestAnimationFrame` (`rAF`) callback flushes buffered text at most once per display frame (~16.6 ms / 60 FPS).
- Whenever the active `(section, iteration, isRevision)` tuple changes or a `replace: true` (`section_sync`) frame arrives, `sse-client.ts` flushes pending tokens first so section boundaries stay exact.
- `web/lib/report-sections.ts` (`applySynthesisChunk`, `assembleReportMarkdown`) tracks per-section drafts across iterations so revised sections replace only their target section in place while preserving the rest of the report.

---

## 4. Interactive Citations & Math: Markdown AST Pipeline

A core UX feature in DeepSearch-Local is **live and post-compile interactive citations** paired with safe inline LaTeX spacing.

### The AST Transformation Pipeline (`ReportCanvas.tsx` + `remark-citations.ts`)
`web/components/workbench/ReportCanvas.tsx` renders Markdown through `react-markdown` (`v10`) with `remark-gfm`, `remark-math`, `remarkCitations`, and `rehype-katex` (after running `normalizeInlineLatexSpacing` from `web/lib/markdown-utils.ts`):

```mermaid
flowchart TD
    RawMD[Streamed or Final Markdown] --> MathPad["normalizeInlineLatexSpacing()\nEnsure spaces around inline $...$"]
    MathPad --> Remark["Remark Parser + remark-gfm + remark-math"]
    Remark --> CustomRule["remarkCitations() Plugin\nMatches /\\[(?:\\^([a-zA-Z0-9_-]+)|(\\d+))\\]/g"]
    CustomRule --> ASTNode["Emit <span> with data-citation-id or data-chunk-id\n(Skips code, inlineCode, link, definition)"]
    ASTNode --> Rehype["rehype-katex Math Processor"]
    Rehype --> ReactNode["CitationPopover Component\nReads citationMap or chunkPreviewMap"]
```

### `CitationPopover` Interaction (`web/components/workbench/CitationPopover.tsx`)
- **Dual Lookup:** Resolves compiled markers (`[1]`) from `citationMap` and live streaming markers (`[^c8a1f29b4e10]`) from `chunkPreviewMap` (matching full 12-char IDs or 8-char prefixes).
- **Hover-to-Preview & Click-to-Pin:** Hovering over a citation pill opens the floating evidence card after an 80 ms intent delay (with a 150 ms close grace timeout so the cursor can move into the card to click the source link). Clicking pins the card open, notifies `onInspectSource` in `AgentInspector`, and stays open until clicked outside or dismissed with `Escape`.
- **Viewport-Aware Placement & `devMode` Gating:** Computes `alignRight` / `openUp` from `getBoundingClientRect()` to avoid edge clipping, and hides internal `chunk_id` metadata unless Developer Mode (`devMode`) is active.
- **Dual Reading Themes & Raw View:** `ReportCanvas.tsx` supports both **Obsidian** (dark) and **Paper** (light) reading themes as well as a **Rendered / Raw** Markdown view toggle.

---

## 5. Live Agent Inspector & Customer vs. Developer Mode (`AgentInspector.tsx`)

By default (`devMode = false`), the workbench presents a **Customer-Centric UI** (`deepsearch.dev_mode.v1` in `localStorage`, toggled via `TopBar` or `Ctrl/Cmd+Shift+D`):
- **Customer Mode:** Collapses the right inspector until a run starts or a citation is clicked, displays plain-language **Progress** and **Sources** tabs, uses `Quick`/`Standard`/`Deep` depth presets in `ComposerBar`, and aggregates `Ollama`/`Qdrant` into a single `Ready` / `Local engine offline — Start` status indicator in `StatusBar`.
- **Developer Mode (`devMode = true`):** Exposes all three tabs in `web/components/workbench/AgentInspector.tsx`:
  1. **Pipeline:** Visualizes all 6 LangGraph nodes (`1. Planner`, `2. Search & Scrape`, `3. Dynamic Ingestion`, `4. Synthesis Loop`, `5. Gap & Reflection`, `6. Report Compiler`), active section index, iteration counter (`iter X/Y`), and executed search queries.
  2. **Sources:** Lists scraped URLs and indexed evidence chunks (`chunkPreviewMap` / `citationMap`) so users can cross-reference claims directly.
  3. **Logs:** Streams real-time node JSON/reasoning output (`planner`, `reflection`) buffered via `sse-client.ts`, alongside the `Arize Phoenix Trace` deep-link.

---

## 6. Document Export & Tauri Desktop Integration (`web/lib/api-client.ts`)

1. **Export to Markdown (`.md`):**
   `exportMarkdownFile(filename, content)` checks `isTauriRuntime()` (`"__TAURI_INTERNALS__" in window`):
   - **Desktop (Tauri v2):** Opens a native OS Save dialog via `@tauri-apps/plugin-dialog` and writes the file with `@tauri-apps/plugin-fs` (`writeTextFile`).
   - **Browser:** Triggers a standard client-side `Blob` download (`text/markdown;charset=utf-8`).
2. **Print / Export to PDF:** Uses browser/WebView print with `.no-print` utility classes hiding chrome and controls.
3. **Execution Trace Deep-Link:** `openPhoenixWindow(url)` calls Tauri IPC `invoke("open_phoenix_window", { url })` inside the desktop app (opening the dedicated `phoenix-trace` window) or `window.open(...)` in the browser.

---

## 7. Implemented Frontend Module Reference

| Module Path | Status | Responsibility |
| :--- | :--- | :--- |
| `web/app/layout.tsx` | **Implemented** | Root Server Component shell importing `katex/dist/katex.min.css`, `globals.css`, and metadata (icons + `manifest.json`). |
| `web/app/page.tsx` | **Implemented** | `WorkbenchPage` coordinating sessions, health polling, provider config, and SSE runs. |
| `web/lib/sse-client.ts` | **Implemented** | Fetch `ReadableStream` SSE parser with `rAF` batching and `section_sync`/`chunk_preview` handling. |
| `web/lib/api-client.ts` | **Implemented** | REST helpers (`/health`, `/api/models`, `/api/sessions`, `/api/services`) + Tauri export/trace bridges. |
| `web/lib/report-sections.ts` | **Implemented** | Section-aware draft assembly and live `chunk_preview` merging across revision loops. |
| `web/lib/remark-citations.ts` | **Implemented** | Custom Remark plugin converting `[1]` and `[^chunk_id]` tokens into interactive citation spans. |
| `web/lib/markdown-utils.ts` | **Implemented** | `normalizeInlineLatexSpacing()` ensuring KaTeX parses inline `$...$` expressions reliably. |
| `web/lib/types.ts` | **Implemented** | TypeScript interfaces for SSE events, health, models (`ThinkingLevel`, `ollama_thinking_support`), sessions, and citations. |
| `web/components/workbench/` | **Implemented** | `TopBar`, `LeftSidebar`, `ReportCanvas`, `CitationPopover`, `AgentInspector`, `ComposerBar` (incl. `Think:` pill), `StatusBar`, `ProviderModal` (incl. Thinking Level selector). |

---

## 8. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **React Server Component (RSC)** | Component executed on server/build with zero client-side React state overhead. | Renders `web/app/layout.tsx` root shell and static CSS imports. |
| **Client Component (`'use client'`)** | React component running in the browser/WebView managing hooks and events. | Powers `WorkbenchPage` and all `web/components/workbench/*` modules. |
| **ReadableStream** | Web Streams API interface reading chunked HTTP response bytes incrementally. | Consumes `POST /api/research/stream` in `web/lib/sse-client.ts`. |
| **TextDecoder** | Browser utility decoding raw `Uint8Array` chunks into UTF-8 strings (`stream: true`). | Safely decodes multi-byte UTF-8 SSE frames across TCP chunk boundaries. |
| **Re-render Thrashing** | Performance bottleneck where rapid state updates overwhelm React reconciliation. | Prevented by batching tokens in `requestAnimationFrame` (~60 FPS). |
| **`requestAnimationFrame`** | Browser API scheduling a callback right before the next display repaint. | Synchronizes token flushes to the monitor refresh rate in `sse-client.ts`. |
| **Remark / MDAST** | Markdown parser and Abstract Syntax Tree representation for plugins. | `remarkCitations` walks text nodes (skipping code/links) to tag `[1]` and `[^chunk_id]`. |
| **Interactive Popover** | Floating card toggled by clicking an inline citation badge. | `CitationPopover.tsx` displays title, hostname link, and retrieved snippet. |
| **KaTeX** | Fast math typesetting library rendering LaTeX formulas in the browser. | Paired with `remark-math` + `rehype-katex` inside `ReportCanvas.tsx`. |
| **Static Export (`web/out`)** | Next.js build output containing pure HTML/CSS/JS without a Node.js server. | Served natively by Tauri v2 (`src-tauri/`) or optionally by FastAPI (`SERVE_STATIC_WEB`). |
