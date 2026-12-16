# DeepSearch-Local — 0% to 100% Codebase Study Guide

> **Progress:** `0% → 10%` (Big Picture, End-to-End Trace, Architecture DAG & Full Repo Syllabus)  
> **Repository Root:** `DeepSearchLocal` ([`README.md`](../../README.md#L1-L160))  
> **How to Use This Guide:** Read this index (`0% → 10%`) first to build a complete mental model of a single query moving through every plane of the system. Then work sequentially through **Chapters `01` → `11` (`10% → 100%`)** with your editor and an AI study partner open side-by-side, and use [**Chapter `12`**](./12_tech_design_decisions.md) as a companion **Architecture & Tech Stack Defense** reference ("Why Ollama, Qdrant, LangGraph, FastEmbed, etc., and why NOT alternatives?"). Every chapter gives an **Ordered Reading Checklist**, exact line-anchored explanations (`#Lx-Ly`), **Design Rationale ("Why")**, **Subtle Invariants**, a **Copy-Paste AI Tutor Prompt**, and **Self-Check Questions**.

> [!NOTE]
> Existing explanatory docs in the repository — [`README.md`](../../README.md#L1-L160), [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L1-L357), [`future_works.md`](../../future_works.md#L1-L90), and the ten module `*_jargon_explainer.md` files — serve as conceptual companions alongside these line-anchored chapters.

---

## 1. 0% → 10%: End-to-End Trace of One Research Request

Trace what happens from the instant a user submits `"FlashAttention-3 vs PagedAttention"` in the browser until the final interactive report renders and persists on disk:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Web as Next.js Workbench<br/>(web/)
    participant API as FastAPI Orchestrator<br/>(api/routes/research.py)
    participant Tel as Arize Phoenix<br/>(telemetry/)
    participant Graph as LangGraph Agent<br/>(agent/graph.py)
    participant Tools as Search & SSRF Scraper<br/>(mcp_server/tools/)
    participant RAG as CPU Hybrid RAG<br/>(rag/ & Qdrant)

    User->>Web: Submit topic + ProviderConfig
    Web->>API: POST /api/research/stream (SSE)
    API->>Tel: telemetry.trace_research(topic, session_id)
    API->>Graph: astream(..., stream_mode="updates")
    Graph->>Tools: planner queries -> web_search + fetch_page_markdown
    Tools-->>Graph: SSRF-verified Markdown pages
    Graph->>RAG: Chunk (hash ID) + CPU bge-small/BM25 -> Qdrant
    loop Per Outline Section (+ Targeted Revisions)
        Graph->>RAG: Hybrid RRF (top_k=15) -> CPU bge-reranker-base (top_n=4)
        Graph-->>API: stream_context tokens [^chunk_id] + chunk_preview
        API-->>Web: event: token / event: chunk_preview (rAF batched)
        Graph->>Graph: reflection_node checks gaps (<= max_iterations)
    end
    Graph->>RAG: compiler_node resolves [^chunk_id] -> [1], drops collection
    API-->>Web: event: citation_map + event: done + JSON save
    Web-->>User: ReportCanvas + CitationPopover + Phoenix Trace Link
```

### Concrete Call Chain Across Modules

1. **Optional Native Shell & UI Boot ([`src-tauri/src/lib.rs`](../../src-tauri/src/lib.rs#L1-L151), [`web/app/page.tsx`](../../web/app/page.tsx#L1-L653)):**
   - If launched as a desktop app, Tauri spawns `uvicorn api.main:create_app` if port `8000` is closed and terminates it gracefully on exit.
   - Submitting a topic in `ComposerBar` triggers `streamResearchSession()` ([`web/lib/sse-client.ts`](../../web/lib/sse-client.ts#L1-L257)), opening a `fetch` SSE stream to `POST /api/research/stream`.
2. **FastAPI Orchestration & Dependency Setup ([`api/routes/research.py`](../../api/routes/research.py#L425-L476), [`api/service_manager.py`](../../api/service_manager.py#L54-L330)):**
   - `stream_research` validates `ResearchRequest` (`max_iterations` bounded `0..5`), initializes lazy singletons (`EphemeralVectorStore`, `HybridRetriever`, `CrossEncoderReranker`), applies per-request LLM overrides (`_apply_request_llm_overrides`), and starts an OpenInference root span via [`TelemetryManager`](../../telemetry/manager.py#L55-L354).
   - Multi-channel SSE pushes `agent_status` (node progress + Phoenix `trace_url`), `token` (node/section/iteration/revision tagged via `stream_context`), `chunk_preview` (live pre-compile hover snippets), `citation_map`, and `done`/`error`.
3. **Planning & SSRF-Hardened Retrieval ([`agent/nodes/planner.py`](../../agent/nodes/planner.py#L15-L54), [`agent/nodes/search.py`](../../agent/nodes/search.py#L117-L218)):**
   - `planner_node` prompts `AgentLLM` ([`agent/llm.py`](../../agent/llm.py#L214-L514)) to produce a numbered outline and multi-query search plan.
   - `search_scrape_node` runs all unexecuted queries via [`web_search`](../../mcp_server/tools/search.py#L359-L466) (DuckDuckGo with exponential backoff, falling back to SearXNG or Tavily), ranks candidates round-robin across queries (`_rank_candidates_round_robin`), and scrapes HTML via [`fetch_page_markdown`](../../mcp_server/tools/scraper.py#L68-L144) guarded at DNS and every HTTP redirect hop by [`validate_url_ssrf`](../../mcp_server/tools/ssrf.py#L70-L142).
4. **CPU-Offloaded Dynamic Indexing ([`agent/nodes/ingest.py`](../../agent/nodes/ingest.py#L16-L72), [`rag/`](../../rag/__init__.py#L1-L18)):**
   - `ingestion_node` splits scraped Markdown with [`RecursiveMarkdownChunker`](../../rag/chunking.py#L11-L253) (attaching heading breadcrumbs and deterministic 12-char `chunk_id`s), embeds dense (`BAAI/bge-small-en-v1.5`, 384d) and sparse (`Qdrant/bm25`) vectors on **CPU ONNX Runtime** via [`CPUEmbeddingPipeline`](../../rag/embeddings.py#L12-L124), and upserts points into an isolated ephemeral Qdrant collection ([`EphemeralVectorStore`](../../rag/vector_store.py#L22-L236)).
5. **Section-by-Section Grounded Synthesis ([`agent/nodes/synth.py`](../../agent/nodes/synth.py#L144-L403)):**
   - Iterates over either all outline sections (pass 0) or only `sections_to_revise` (revision passes).
   - Queries [`HybridRetriever`](../../rag/hybrid_retriever.py#L16-L153) (server-side RRF `top_k=15`), narrows via [`CrossEncoderReranker`](../../rag/reranker.py#L15-L85) (`top_n=4`), drops chunks below threshold, streams prose with inline temporary tags `[^chunk_id]` via `stream_context`, strips any echoed prompt blocks (`sanitize_synthesized_section`), warns on uncovered sub-terms, and appends used chunks into `section_contexts`.
6. **Cyclic Reflection & Targeted Revision ([`agent/nodes/reflect.py`](../../agent/nodes/reflect.py#L53-L170), [`agent/graph.py`](../../agent/graph.py#L28-L163)):**
   - Audits drafted sections against the outline in full-text non-truncating batches sized to the active Ollama `num_ctx` (`compute_reflect_batch_chars`).
   - If gaps remain and `current_iter < max_iterations`, increments `iteration_count`, filters follow-up queries to stay on topic (`_filter_on_topic_queries`), and `should_continue_research` loops back to `"search_scrape"` while `iteration_count <= max_iterations`.
7. **Two-Pass Citation Compilation & Storage ([`agent/nodes/compile.py`](../../agent/nodes/compile.py#L66-L222), [`api/session_store.py`](../../api/session_store.py#L56-L131)):**
   - `compiler_node` strips any residual prompt leaks, resolves valid `[^chunk_id]` markers sequentially to `[1]`, `[2]`, **leaves unmatched `[^tag]` markers untouched** (so eval benchmarks detect hallucinated tags), deduplicates bibliography entries by normalized URL (`#fragment` stripped), fixes adjacent inline LaTeX spacing (`normalize_inline_latex_spacing`), deletes the temporary Qdrant collection unless `retain_collection=True`, and FastAPI persists a [`SessionRecord`](../../api/session_store.py#L20-L39) atomically to `data/sessions/<session_id>.json`.
8. **60 FPS Streaming UI ([`web/lib/report-sections.ts`](../../web/lib/report-sections.ts#L1-L183), [`web/components/workbench/ReportCanvas.tsx`](../../web/components/workbench/ReportCanvas.tsx#L1-L280)):**
   - `sse-client.ts` buffers burst tokens per `requestAnimationFrame`, marks `replace=true` once on revised sections or `section_sync` corrections, and `remarkCitations` ([`web/lib/remark-citations.ts`](../../web/lib/remark-citations.ts#L1-L84)) transforms both live `[^chunk_id]` tags and compiled `[1]` markers into clickable React buttons backed by `CitationPopover`.

---

## 2. Chapter Dependency DAG (`10% → 100%`)

```mermaid
flowchart TD
    C00["00: Index & E2E Trace (0-10%)"] --> C01["01: Infra, Config & Modelfile (10-15%)"]
    C01 --> C02["02: Tools, SSRF & MCP Server (15-25%)"]
    C01 --> C03["03: CPU Hybrid RAG Engine (25-35%)"]
    C01 --> C06["06: Arize Phoenix Telemetry (62-68%)"]
    C02 & C03 & C06 --> C04["04: LangGraph Core, State, LLM & Prompts (35-50%)"]
    C04 --> C05["05: Six Graph Nodes & Compiler (50-62%)"]
    C05 & C06 --> C07["07: FastAPI SSE, Services & Sessions (68-78%)"]
    C07 --> C08["08: Next.js Workbench & Tauri Shell (78-88%)"]
    C01 -.-> C09["09: Synthetic Data & QLoRA Pipeline (88-93%)"]
    C09 -. "Merged GGUF / Modelfile" .-> C01
    C03 & C05 & C09 --> C10["10: Retrieval, Tasks & Ragas Eval (93-97%)"]
    C02 & C05 & C07 & C08 & C09 & C10 --> C11["11: Verification & 210 Tests (97-100%)"]
```

---

## 3. Core Hardware & Architectural Invariants

1. **Strict 6 GB VRAM Segregation:** Every embedding (`bge-small-en-v1.5`), sparse BM25 (`Qdrant/bm25`), and cross-encoder (`bge-reranker-base`) workload runs exclusively on **CPU / ONNX Runtime** so the entire GPU VRAM budget (`~2.8–3.2 GB` inference, `~4.8–5.4 GB` QLoRA training) belongs to the 3B SLM (`Q4_K_M` GGUF, `num_ctx=4096`).
2. **Bounded 4,096-Token Windows:** Prompts use XML delimiters, drop unused instructions, batch reflection dynamically (`compute_reflect_batch_chars`), and inject a per-call `think: False` override for `qwen3.5` Ollama models so thinking tokens do not exhaust short step budgets.
3. **Two-Pass Grounded Citations:** Synthesis emits raw hash IDs (`[^chunk_id]`) drawn strictly from retrieved Qdrant payloads; compilation deterministically resolves valid IDs to `[1], [2]` by normalized URL while preserving unresolved tags untouched for transparent auditing.
4. **Defense-in-Depth Ephemeral Isolation:** Every HTTP fetch resolves DNS and checks private/loopback/metadata IP ranges on every redirect hop; every research run stores chunks inside a throwaway Qdrant `session_<id>` collection torn down at compile time; Phoenix SQLite telemetry runs fail-open (`launch_app` errors never crash research).

---

## 4. Complete 0%–100% Syllabus & File Inventory

### Study Guide Chapters

| Progress | Chapter | Layer Focus | Companion Jargon / Reference Docs |
| :--- | :--- | :--- | :--- |
| `0% → 10%` | [`00_INDEX.md`](./00_INDEX.md) | E2E trace, architecture DAG, invariants, full repo inventory | [`README.md`](../../README.md#L1-L160), [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L1-L357), [`future_works.md`](../../future_works.md#L1-L90) |
| `10% → 15%` | [`01_infra_and_config.md`](./01_infra_and_config.md) | `pyproject.toml`, Docker Qdrant, `.env.example`, `Modelfile` | — |
| `15% → 25%` | [`02_tools_and_mcp.md`](./02_tools_and_mcp.md) | SSRF guard, Trafilatura scraper, DDG/SearXNG/Tavily, MCP server | [`mcp_server/README.md`](../../mcp_server/README.md#L1-L280), [`mcp_server_jargon_explainer.md`](../../mcp_server/mcp_server_jargon_explainer.md#L1-L287) |
| `25% → 35%` | [`03_rag_engine.md`](./03_rag_engine.md) | Markdown chunker, FastEmbed CPU dense+BM25, Qdrant RRF, reranker | [`rag_jargon_explainer.md`](../../rag/rag_jargon_explainer.md#L1-L375) |
| `35% → 50%` | [`04_agent_core.md`](./04_agent_core.md) | `ResearchState` reducers, `StateGraph`, `AgentLLM`, XML prompts | [`agent_jargon_explainer.md`](../../agent/agent_jargon_explainer.md#L1-L280) |
| `50% → 62%` | [`05_agent_nodes.md`](./05_agent_nodes.md) | Planner, Search, Ingest, Synth loop, Reflect, Two-Pass Compiler | [`agent_jargon_explainer.md`](../../agent/agent_jargon_explainer.md#L1-L280) |
| `62% → 68%` | [`06_telemetry.md`](./06_telemetry.md) | Embedded Phoenix SQLite launcher, OpenInference & OTel spans | [`llmops_jargon_explainer.md`](../../telemetry/llmops_jargon_explainer.md#L1-L259) |
| `68% → 78%` | [`07_api_backend.md`](./07_api_backend.md) | FastAPI app, `ServiceManager`, `SessionStore`, SSE routes | [`api_jargon_explainer.md`](../../api/api_jargon_explainer.md#L1-L214) |
| `78% → 88%` | [`08_web_and_tauri.md`](./08_web_and_tauri.md) | Next.js App Router workbench, `rAF` SSE, AST citations, Tauri Rust | [`web_jargon_explainer.md`](../../web/web_jargon_explainer.md#L1-L170), [`tauri_jargon_explainer.md`](../../src-tauri/tauri_jargon_explainer.md#L1-L125) |
| `88% → 93%` | [`09_finetuning_pipeline.md`](./09_finetuning_pipeline.md) | Frontier distillation, `-100` collator, NF4 QLoRA, GGUF export | [`finetuning/README.md`](../../finetuning/README.md#L1-L259), [`finetuning_jargon_explainer.md`](../../finetuning/finetuning_jargon_explainer.md#L1-L335) |
| `93% → 97%` | [`10_evaluation_suite.md`](./10_evaluation_suite.md) | Task eval, LLM judge, retrieval ablation, harness, section Ragas | [`eval_jargon_explainer.md`](../../eval/eval_jargon_explainer.md#L1-L208), [`ragas_jargon_explainer.md`](../../eval/ragas_jargon_explainer.md#L1-L170) |
| `97% → 100%` | [`11_verification_and_tests.md`](./11_verification_and_tests.md) | 23 Python test files (205 tests) + 4 TS test files (12 tests) | [`pyproject.toml#L68-L70`](../../pyproject.toml#L68-L70), [`web/package.json#L10`](../../web/package.json#L10) |
| `Companion` | [`12_tech_design_decisions.md`](./12_tech_design_decisions.md) | Full-stack tech choices, "Why NOT X?" matrices, VRAM/CPU math, defense Q&As | [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L1-L357), [`future_works.md`](../../future_works.md#L1-L90) |

### Complete Tracked-File-to-Chapter Mapping (`git ls-files`)

Every tracked file in the repository maps to an owning study unit below:

| Directory / File Group | Tracked Files & Line Counts | Owning Chapter |
| :--- | :--- | :--- |
| **Root Infra & Docs** | [`pyproject.toml`](../../pyproject.toml#L1-L70) (70L), [`docker-compose.yml`](../../docker-compose.yml#L1-L17) (17L), [`.env.example`](../../.env.example#L1-L52) (52L), [`Modelfile`](../../Modelfile#L1-L27) (27L), [`.gitignore`](../../.gitignore#L1-L86) (86L), [`data/.gitkeep`](../../data/.gitkeep) (0L) | [`01_infra_and_config.md`](./01_infra_and_config.md) (+ [`00_INDEX.md`](./00_INDEX.md) for `README.md` 160L, `deepsearch_local_prd.md` 357L, `future_works.md` 90L) |
| **`mcp_server/` (Tools & MCP)** | [`__init__.py`](../../mcp_server/__init__.py#L1) (1L), [`server.py`](../../mcp_server/server.py#L1-L92) (92L), [`tools/__init__.py`](../../mcp_server/tools/__init__.py#L1-L16) (16L), [`tools/models.py`](../../mcp_server/tools/models.py#L1-L14) (14L), [`tools/ssrf.py`](../../mcp_server/tools/ssrf.py#L1-L192) (192L), [`tools/scraper.py`](../../mcp_server/tools/scraper.py#L1-L144) (144L), [`tools/search.py`](../../mcp_server/tools/search.py#L1-L466) (466L) + `README.md` (280L), `mcp_server_jargon_explainer.md` (287L) | [`02_tools_and_mcp.md`](./02_tools_and_mcp.md) |
| **`rag/` (CPU Hybrid RAG)** | [`__init__.py`](../../rag/__init__.py#L1-L18) (18L), [`models.py`](../../rag/models.py#L1-L80) (80L), [`chunking.py`](../../rag/chunking.py#L1-L253) (253L), [`embeddings.py`](../../rag/embeddings.py#L1-L124) (124L), [`vector_store.py`](../../rag/vector_store.py#L1-L236) (236L), [`hybrid_retriever.py`](../../rag/hybrid_retriever.py#L1-L153) (153L), [`reranker.py`](../../rag/reranker.py#L1-L85) (85L) + `rag_jargon_explainer.md` (375L) | [`03_rag_engine.md`](./03_rag_engine.md) |
| **`agent/` Core & Prompts** | [`__init__.py`](../../agent/__init__.py#L1-L14) (14L), [`state.py`](../../agent/state.py#L1-L59) (59L), [`graph.py`](../../agent/graph.py#L1-L163) (163L), [`llm.py`](../../agent/llm.py#L1-L573) (573L), [`prompts/__init__.py`](../../agent/prompts/__init__.py#L1-L30) (30L), [`planner_prompts.py`](../../agent/prompts/planner_prompts.py#L1-L37) (37L), [`synth_prompts.py`](../../agent/prompts/synth_prompts.py#L1-L150) (150L), [`reflect_prompts.py`](../../agent/prompts/reflect_prompts.py#L1-L107) (107L) + `agent_jargon_explainer.md` (280L) | [`04_agent_core.md`](./04_agent_core.md) |
| **`agent/nodes/`** | [`__init__.py`](../../agent/nodes/__init__.py#L1-L17) (17L), [`planner.py`](../../agent/nodes/planner.py#L1-L54) (54L), [`search.py`](../../agent/nodes/search.py#L1-L218) (218L), [`ingest.py`](../../agent/nodes/ingest.py#L1-L72) (72L), [`synth.py`](../../agent/nodes/synth.py#L1-L403) (403L), [`reflect.py`](../../agent/nodes/reflect.py#L1-L170) (170L), [`compile.py`](../../agent/nodes/compile.py#L1-L222) (222L) | [`05_agent_nodes.md`](./05_agent_nodes.md) |
| **`telemetry/`** | [`__init__.py`](../../telemetry/__init__.py#L1-L14) (14L), [`manager.py`](../../telemetry/manager.py#L1-L359) (359L), [`spans.py`](../../telemetry/spans.py#L1-L306) (306L) + `llmops_jargon_explainer.md` (259L) | [`06_telemetry.md`](./06_telemetry.md) |
| **`api/`** | [`__init__.py`](../../api/__init__.py#L1) (1L), [`main.py`](../../api/main.py#L1-L160) (160L), [`llm_client.py`](../../api/llm_client.py#L1-L204) (204L), [`service_manager.py`](../../api/service_manager.py#L1-L341) (341L), [`session_store.py`](../../api/session_store.py#L1-L142) (142L), [`routes/__init__.py`](../../api/routes/__init__.py#L1-L7) (7L), [`routes/models.py`](../../api/routes/models.py#L1-L103) (103L), [`routes/services.py`](../../api/routes/services.py#L1-L25) (25L), [`routes/sessions.py`](../../api/routes/sessions.py#L1-L51) (51L), [`routes/research.py`](../../api/routes/research.py#L1-L476) (476L) + `api_jargon_explainer.md` (214L) | [`07_api_backend.md`](./07_api_backend.md) |
| **`web/` (Next.js) & `src-tauri/`** | **Web:** `package.json` (41L), `next.config.mjs` (10L), `tailwind.config.ts` (48L), `tsconfig.json` (26L), `postcss.config.js` (6L), `.eslintrc.json` (3L), `app/layout.tsx` (22L), `app/globals.css` (292L), `app/page.tsx` (653L), 6 `web/lib/*.ts` (801L total), 8 `web/components/workbench/*.tsx` (1,776L total), `components/README.md` (11L), `lib/README.md` (9L), `web_jargon_explainer.md` (170L).<br>**Tauri:** `Cargo.toml` (20L), `build.rs` (3L), `tauri.conf.json` (30L), `tauri.dev.conf.json` (6L), `capabilities/default.json` (11L), `src/main.rs` (5L), `src/lib.rs` (151L) | [`08_web_and_tauri.md`](./08_web_and_tauri.md) |
| **`finetuning/`** | [`__init__.py`](../../finetuning/__init__.py#L1-L27) (27L), [`configs/seed_topics.yaml`](../../finetuning/configs/seed_topics.yaml#L1-L170) (170L), [`configs/qlora_3b_rtx3050.yaml`](../../finetuning/configs/qlora_3b_rtx3050.yaml#L1-L65) (65L), [`generate_synthetic_data.py`](../../finetuning/generate_synthetic_data.py#L1-L1537) (1,537L), [`dataset.py`](../../finetuning/dataset.py#L1-L366) (366L), [`train_qlora.py`](../../finetuning/train_qlora.py#L1-L340) (340L), [`merge_and_export.py`](../../finetuning/merge_and_export.py#L1-L327) (327L) + `README.md` (259L), `finetuning_jargon_explainer.md` (335L) | [`09_finetuning_pipeline.md`](./09_finetuning_pipeline.md) |
| **`eval/`** | [`__init__.py`](../../eval/__init__.py#L1) (1L), datasets (`test_dataset.json` 252L, `test_dataset_tasks.jsonl` 20L, `retrieval_benchmark_dataset.json` 403L), [`model_runner.py`](../../eval/model_runner.py#L1-L285) (285L), [`metrics.py`](../../eval/metrics.py#L1-L346) (346L), [`llm_judge.py`](../../eval/llm_judge.py#L1-L373) (373L), [`retrieval_metrics.py`](../../eval/retrieval_metrics.py#L1-L143) (143L), [`run_retrieval_benchmark.py`](../../eval/run_retrieval_benchmark.py#L1-L331) (331L), [`agent_harness.py`](../../eval/agent_harness.py#L1-L439) (439L), [`ragas_adapters.py`](../../eval/ragas_adapters.py#L1-L212) (212L), [`ragas_evaluator.py`](../../eval/ragas_evaluator.py#L1-L538) (538L), [`run_benchmark.py`](../../eval/run_benchmark.py#L1-L1105) (1,105L), [`chat.py`](../../eval/chat.py#L1-L162) (162L) + `eval_jargon_explainer.md` (208L), `ragas_jargon_explainer.md` (170L) + checked-in [`results/`](../../eval/results/rtx3050_benchmarks/comparison_summary.md#L1-L38) | [`10_evaluation_suite.md`](./10_evaluation_suite.md) |
| **`tests/` & `web/lib/*.test.ts`** | All 25 Python files in `tests/` (`__init__.py`, `conftest.py`, 23 `test_*.py` suites; 5,872L total, 199 tests) + 4 TS suites (`markdown-utils.test.ts`, `remark-citations.test.ts`, `report-sections.test.ts`, `sse-client.test.ts`; 589L total, 12 tests) | [`11_verification_and_tests.md`](./11_verification_and_tests.md) |
| **Lockfiles, Binary Assets & Result Dumps** | [`uv.lock`](../../uv.lock) (7,611L), [`web/package-lock.json`](../../web/package-lock.json) (8,562L), [`src-tauri/Cargo.lock`](../../src-tauri/Cargo.lock) (4,663L), [`src-tauri/icons/icon.png`](../../src-tauri/icons/icon.png) (binary), and checked-in benchmark snapshots in [`eval/results/`](../../eval/results/rtx3050_benchmarks/comparison_summary.md) (`latest*`, `agent_ragas_*`, `benchmark_*`, `retrieval_benchmark_*`, `rtx3050_benchmarks/*`) | Machine-generated dependency locks, app icon, & frozen benchmark snapshots |

For full-stack technology trade-offs and "Why NOT X?" comparisons (Ollama vs. vLLM, Qdrant vs. Chroma/FAISS, LangGraph vs. CrewAI, etc.), read [`12_tech_design_decisions.md`](./12_tech_design_decisions.md). For planned architectural evolution beyond `100%` (per-node `ModelRegistry`, `Send` subgraph fan-out, critic loops), read [`future_works.md`](../../future_works.md#L1-L90).

---

## 5. AI Tutor Kit (Start Your Guided Session)

Paste this prompt into a fresh agent session when you are ready to study any chapter line-by-line:

> "We are working through the DeepSearch-Local study guide starting at [`docs/study_guide/00_INDEX.md`](./00_INDEX.md). Let's open Chapter `XX` and follow its Ordered Reading Checklist file-by-file, block-by-block. For each line range, explain: (1) exact mechanics, (2) why the author chose this design under the 6 GB VRAM / local-first constraints, (3) every decorator (e.g., `@property`, `@classmethod`, `@dataclass`, `@contextmanager`, `@router.*`, `@server.tool`) and every async/generator construct (`async def`, `await`, `async with`, `async for`, `yield`) present in that block—spelling out what wraps what, what each keyword suspends/resumes, and what values flow in and out—and (4) what edge case or failure mode each guard prevents. Quiz me after every file before moving to the next."
