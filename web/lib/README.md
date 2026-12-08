# Web Library Directory

Frontend utility, AST, and streaming client modules (`web/lib/`):
- `api-client.ts`: REST client (`/health`, `/api/models`, `/api/sessions`, `/api/services`) plus Tauri desktop bridges (`isTauriRuntime`, `exportMarkdownFile`, `openPhoenixWindow`).
- `sse-client.ts`: Fetch `ReadableStream` SSE consumer parsing `agent_status`, `token`, `chunk_preview`, `citation_map`, `done`, and `error` events with `requestAnimationFrame` token batching.
- `report-sections.ts`: Section-aware draft assembly and live `chunk_preview` merging across cyclic revision iterations.
- `remark-citations.ts`: Custom Remark MDAST plugin transforming `[1]` and `[^chunk_id]` markers into interactive citation spans.
- `markdown-utils.ts`: `normalizeInlineLatexSpacing()` helper preventing KaTeX delimiters from colliding with adjacent prose tokens.
- `types.ts`: Shared TypeScript interfaces for SSE payloads, health checks, providers, sessions, and citations.
