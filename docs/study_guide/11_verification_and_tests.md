# Chapter 11 — Verification, Invariants & Test Suite Map

> **Progress:** `97% → 100%`  
> **Layer Role:** Proves every behavioral invariant across Python backend modules (`tests/`, 23 `test_*.py` files + `conftest.py` + `__init__.py`, 205 tests) and frontend streaming/AST logic (`web/lib/*.test.ts`, 4 files, 12 tests) without requiring live GPU weights, external network calls, or running containers during unit checks.  
> **Prerequisites:** Chapters `01`–`10` (every test file validates invariants of the layer it targets).  
> **Downstream Consumers:** Developer inner loop (`uv run pytest`, `npm test`), refactoring safety net, and regression gate for SLM prompt/compiler changes.

---

## 1. Test Runners & Existing References

| Reference | Role | Location |
| :--- | :--- | :--- |
| Python pytest configuration | Sets `asyncio_mode = "auto"` and `testpaths = ["tests"]` | [`pyproject.toml#L68-L70`](../../pyproject.toml#L68-L70) |
| TypeScript test runner | Runs Node's built-in `node:test` via `tsx --test lib/*.test.ts` | [`web/package.json#L10`](../../web/package.json#L10) |
| Test package marker | Marks `tests/` as an importable package | [`tests/__init__.py#L1`](../../tests/__init__.py#L1) |
| Shared pytest root fixture | Exposes repository root `Path` via `@pytest.fixture def project_root()` | [`tests/conftest.py#L1-L10`](../../tests/conftest.py#L1-L10) |

### Running the Suites Locally

```bash
# Run all 205 Python unit/integration tests
uv run pytest

# Run a single layer's tests (e.g., agent or tools)
uv run pytest tests/test_tools.py tests/test_agent_nodes.py

# Run all 12 TypeScript frontend unit tests (no Next.js build required)
cd web && npm test
```

> [!NOTE]
> Several integration-style tests load local CPU ONNX/FastEmbed/CrossEncoder models (`test_rag_embeddings.py`, `test_rag_retrieval.py`, `test_rag_reranker.py`, `test_rag_e2e.py`, `test_retrieval_eval.py`) and read checked-in datasets (`eval/test_dataset.json`, `eval/test_dataset_tasks.jsonl`, `eval/retrieval_benchmark_dataset.json`, `finetuning/configs/*.yaml`). Most tests replace external HTTP, LLM, Docker, and Phoenix calls with deterministic mocks or `tmp_path` / `:memory:` instances.

---

## 2. Ordered Reading Checklist (Follow With Code Open)

Unlike source chapters (`01`–`10`), study tests **by architectural layer** to reinforce each module right after reading its implementation:

1. **Scaffolding & Package Wiring:** [`tests/conftest.py`](../../tests/conftest.py#L1-L10) → [`tests/test_scaffolding.py`](../../tests/test_scaffolding.py#L1-L64)
2. **Tools, SSRF & MCP Server:** [`tests/test_tools.py`](../../tests/test_tools.py#L1-L528)
3. **CPU RAG Engine (`:memory:` Qdrant):** [`test_rag_chunking.py`](../../tests/test_rag_chunking.py#L1-L106) → [`test_rag_embeddings.py`](../../tests/test_rag_embeddings.py#L1-L65) → [`test_rag_vector_store.py`](../../tests/test_rag_vector_store.py#L1-L108) → [`test_rag_retrieval.py`](../../tests/test_rag_retrieval.py#L1-L124) → [`test_rag_reranker.py`](../../tests/test_rag_reranker.py#L1-L69) → [`test_rag_e2e.py`](../../tests/test_rag_e2e.py#L1-L93)
4. **Telemetry & OpenInference Spans:** [`tests/test_telemetry_phoenix.py`](../../tests/test_telemetry_phoenix.py#L1-L266)
5. **LangGraph Agent State, LLM, Nodes, Compiler & E2E:** [`test_agent_state.py`](../../tests/test_agent_state.py#L1-L61) → [`test_agent_llm.py`](../../tests/test_agent_llm.py#L1-L244) → [`test_agent_nodes.py`](../../tests/test_agent_nodes.py#L1-L770) → [`test_agent_citation_compiler.py`](../../tests/test_agent_citation_compiler.py#L1-L317) → [`test_agent_graph_e2e.py`](../../tests/test_agent_graph_e2e.py#L1-L450)
6. **FastAPI Backend, Services, Sessions & SSE:** [`test_api_llm_client.py`](../../tests/test_api_llm_client.py#L1-L190) → [`test_api_services.py`](../../tests/test_api_services.py#L1-L180) → [`test_api_sessions_and_models.py`](../../tests/test_api_sessions_and_models.py#L1-L216) → [`test_api_routes.py`](../../tests/test_api_routes.py#L1-L727)
7. **TypeScript Frontend Workbench (`node:test`):** [`markdown-utils.test.ts`](../../web/lib/markdown-utils.test.ts#L1-L22) → [`remark-citations.test.ts`](../../web/lib/remark-citations.test.ts#L1-L40) → [`report-sections.test.ts`](../../web/lib/report-sections.test.ts#L1-L169) → [`sse-client.test.ts`](../../web/lib/sse-client.test.ts#L1-L358)
8. **Fine-Tuning & Evaluation Suites:** [`test_finetuning.py`](../../tests/test_finetuning.py#L1-L214) → [`test_synthetic_data_generation.py`](../../tests/test_synthetic_data_generation.py#L1-L399) → [`test_retrieval_eval.py`](../../tests/test_retrieval_eval.py#L1-L99) → [`test_eval_suite.py`](../../tests/test_eval_suite.py#L1-L327) → [`test_ragas_evaluator.py`](../../tests/test_ragas_evaluator.py#L1-L674)

---

## 3. Test Architecture & Mock Boundaries

```mermaid
flowchart LR
    subgraph PyTestSuite["Python Suite (tests/, pytest-asyncio auto)"]
        Scaff["Scaffolding + Tools (28 tests)"]
        RagTests["RAG Engine Suite (22 tests)"]
        AgentTests["Agent Core + E2E (48 tests)"]
        ApiTests["FastAPI + Telemetry (38 tests)"]
        FtEvalTests["Fine-Tuning + Eval + Ragas (62 tests)"]
    end

    subgraph Mocks["Isolation Boundaries"]
        MemQdrant["Qdrant :memory: / FakeStore"]
        MockLLM["MockAgentLLM / StreamingMockAgentLLM / MockRunner"]
        NetMock["Patched httpx / ddgs / socket.getaddrinfo"]
        TmpDisk["tmp_path / tempfile SessionStore & Checkpoints"]
        InMemOTel["InMemorySpanExporter / Mock Phoenix"]
    end

    subgraph TsSuite["TypeScript Suite (web/lib/*.test.ts, node:test)"]
        TsLibs["markdown-utils + remark-citations + report-sections + sse-client (12 tests)"]
        BrowserShim["ReadableStream + Fake window.requestAnimationFrame + fetch"]
    end

    Scaff --> NetMock
    RagTests --> MemQdrant
    AgentTests --> MockLLM & MemQdrant
    ApiTests --> MockLLM & TmpDisk & InMemOTel
    FtEvalTests --> MockLLM & TmpDisk
    TsLibs --> BrowserShim
```

**Design Rationale:** Separating heavy model/network/container dependencies behind thin fakes keeps the 210-test regression loop fast while still testing real serialization, Pydantic validation, Qdrant RRF mechanics, LangGraph reducer semantics, SSE wire framing, and OTel span parent-child nesting.

---

## 4. Scaffolding & Tool Layer (`28` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/conftest.py`](../../tests/conftest.py#L1-L10) | — | `project_root` fixture ([`L9-L10`](../../tests/conftest.py#L9-L10)) | Returns repo root `Path` (`parents[1]`) |
| [`tests/test_scaffolding.py`](../../tests/test_scaffolding.py#L1-L64) | 4 | `project_root` | Verifies core root files ([`L6-L17`](../../tests/test_scaffolding.py#L6-L17)), 13 expected module directories ([`L20-L39`](../../tests/test_scaffolding.py#L20-L39)), package importability ([`L42-L47`](../../tests/test_scaffolding.py#L42-L47)), and `ResearchState` default field values ([`L50-L64`](../../tests/test_scaffolding.py#L50-L64)) |
| [`tests/test_tools.py`](../../tests/test_tools.py#L1-L528) | 24 | Patched `socket.getaddrinfo`, `httpx` responses/redirects, `ddgs`, env vars | **SSRF (8 tests, [`L31-L150`](../../tests/test_tools.py#L31-L150)):** rejects empty/non-HTTP schemes, loopback/`localhost`/`.local`, private IPv4 & `169.254.169.254` metadata, IPv6 `::1`/`fe80::`, DNS rebinding to private IPs, unsafe redirect hops, and `>5` redirects while allowing public IP literals.<br>**Scraper (4 tests, [`L159-L273`](../../tests/test_tools.py#L159-L273)):** Trafilatura primary extraction, BS4 fallback, PDF/binary rejection, and char truncation.<br>**Search (9 tests, [`L282-L481`](../../tests/test_tools.py#L282-L481)):** empty query guard, DDG success & exponential backoff, SearXNG & Tavily fallback, query sanitization, junk URL filtering, off-topic/single-generic-word rejection, and `SearchBackendError` when all fail.<br>**MCP (3 tests, [`L490-L528`](../../tests/test_tools.py#L490-L528)):** `create_mcp_server` tool registration and calls |

> [!TIP]
> Notice `mcp_server/README.md` already matches the **24** tool tests defined in [`tests/test_tools.py`](../../tests/test_tools.py#L1-L528) (SSRF 8 + Scraper 4 + Search 9 + MCP 3).

---

## 5. CPU Hybrid RAG Layer (`22` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/test_rag_chunking.py`](../../tests/test_rag_chunking.py#L1-L106) | 5 | Instantiates `RecursiveMarkdownChunker` | Empty/whitespace input returns `[]` ([`L8-L12`](../../tests/test_rag_chunking.py#L8-L12)); heading stack tracks H1–H3 breadcrumbs ([`L15-L63`](../../tests/test_rag_chunking.py#L15-L63)); token limits trigger recursive splitting ([`L66-L85`](../../tests/test_rag_chunking.py#L66-L85)); `chunk_id` is deterministic per URL+content ([`L88-L100`](../../tests/test_rag_chunking.py#L88-L100)); `overlap >= max_tokens` raises `ValueError` ([`L103-L106`](../../tests/test_rag_chunking.py#L103-L106)) |
| [`tests/test_rag_embeddings.py`](../../tests/test_rag_embeddings.py#L1-L65) | 4 | Module/session fixture `embedding_pipeline` ([`L9-L11`](../../tests/test_rag_embeddings.py#L9-L11)) | `bge-small-en-v1.5` produces 384d normalized vectors ([`L14-L25`](../../tests/test_rag_embeddings.py#L14-L25)); `Qdrant/bm25` produces sparse index/value pairs ([`L28-L41`](../../tests/test_rag_embeddings.py#L28-L41)); query embedding produces matching dense+sparse structures ([`L44-L52`](../../tests/test_rag_embeddings.py#L44-L52)); empty inputs return zero vectors / empty sparse dicts ([`L55-L65`](../../tests/test_rag_embeddings.py#L55-L65)) |
| [`tests/test_rag_vector_store.py`](../../tests/test_rag_vector_store.py#L1-L108) | 6 | Fixture `vector_store` on Qdrant `:memory:` ([`L27-L31`](../../tests/test_rag_vector_store.py#L27-L31)) | `resolve_qdrant_mode` & `EphemeralVectorStore()` default `:memory:` mode ([`L10-L24`](../../tests/test_rag_vector_store.py#L10-L24)); collection create/delete lifecycle ([`L34-L45`](../../tests/test_rag_vector_store.py#L34-L45)); point upsert + count match ([`L48-L71`](../../tests/test_rag_vector_store.py#L48-L71)); `session()` context manager guarantees teardown even on error ([`L74-L83`](../../tests/test_rag_vector_store.py#L74-L83)); `cleanup_stale_collections` removes old `session_*` collections ([`L86-L108`](../../tests/test_rag_vector_store.py#L86-L108)) |
| [`tests/test_rag_retrieval.py`](../../tests/test_rag_retrieval.py#L1-L101) | 6 | Fixture `hybrid_setup` indexing synthetic docs into `:memory:` Qdrant ([`L11-L39`](../../tests/test_rag_retrieval.py#L11-L39)) | Hybrid RRF surfaces relevant chunks ([`L42-L56`](../../tests/test_rag_retrieval.py#L42-L56)); sparse BM25 path rescues exact hardware identifiers like `GA107` ([`L59-L67`](../../tests/test_rag_retrieval.py#L59-L67)); empty queries and missing collections safely return `[]` ([`L70-L81`](../../tests/test_rag_retrieval.py#L70-L81)); `rrf_k < 1` raises `ValueError` and custom `rrf_k=10` dispatches parameterized `RrfQuery` ([`L84-L101`](../../tests/test_rag_retrieval.py#L84-L101)) |
| [`tests/test_rag_reranker.py`](../../tests/test_rag_reranker.py#L1-L69) | 2 | Fixture `reranker` loading `CrossEncoderReranker` ([`L11-L13`](../../tests/test_rag_reranker.py#L11-L13)) | Sigmoid-normalized `reranker_score` in `[0, 1]` re-orders candidates and enforces `top_n` ([`L16-L57`](../../tests/test_rag_reranker.py#L16-L57)); empty candidates or `top_n=0` return `[]` ([`L60-L69`](../../tests/test_rag_reranker.py#L60-L69)) |
| [`tests/test_rag_e2e.py`](../../tests/test_rag_e2e.py#L1-L93) | 1 | Real CPU `RecursiveMarkdownChunker` + `EphemeralVectorStore(':memory:')` + `HybridRetriever` + `CrossEncoderReranker` | End-to-end chunk -> index -> RRF -> rerank -> collection teardown lifecycle ([`L13-L93`](../../tests/test_rag_e2e.py#L13-L93)) |

---

## 6. Observability & Telemetry (`11` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/test_telemetry_phoenix.py`](../../tests/test_telemetry_phoenix.py#L1-L266) | 11 | Resets `TelemetryManager` singleton, patches `phoenix.launch_app`, uses OTel `InMemorySpanExporter` | Singleton identity ([`L27-L33`](../../tests/test_telemetry_phoenix.py#L27-L33)); Relay `project_id` deep-link formatting + fallback URL ([`L36-L57`](../../tests/test_telemetry_phoenix.py#L36-L57)); fail-closed `launch_app() -> None` state ([`L60-L69`](../../tests/test_telemetry_phoenix.py#L60-L69)); attaching to external `:6006` without overwriting `TracerProvider` ([`L72-L90`](../../tests/test_telemetry_phoenix.py#L72-L90)); 32-hex OTel `trace_id` alignment ([`L93-L108`](../../tests/test_telemetry_phoenix.py#L93-L108)); `tool_span` ([`L111-L118`](../../tests/test_telemetry_phoenix.py#L111-L118)); RAG retrieval & rerank spans ([`L121-L127`](../../tests/test_telemetry_phoenix.py#L121-L127)); `embedding_span` + `EphemeralVectorStore.add_documents` OpenInference vector attributes ([`L130-L198`](../../tests/test_telemetry_phoenix.py#L130-L198)); `langgraph_node_context` parent-child nesting ([`L201-L232`](../../tests/test_telemetry_phoenix.py#L201-L232)); `llm_span` token attributes ([`L235-L266`](../../tests/test_telemetry_phoenix.py#L235-L266)) |

---

## 7. LangGraph Agent Core, Nodes & Compiler (`50` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/test_agent_state.py`](../../tests/test_agent_state.py#L1-L61) | 3 | Direct `ResearchState` & reducer unit calls | Schema defaults ([`L8-L24`](../../tests/test_agent_state.py#L8-L24)); `operator.add` list append and `set.union` URL dedup reducers ([`L27-L44`](../../tests/test_agent_state.py#L27-L44)); `merge_section_contexts` immutability, newest-first order, and idempotency ([`L47-L61`](../../tests/test_agent_state.py#L47-L61)) |
| [`tests/test_agent_llm.py`](../../tests/test_agent_llm.py#L1-L329) | 12 | `MockAgentLLM`, mocked `httpx.AsyncClient` for Ollama/OpenAI/Anthropic streams, `InMemorySpanExporter` | `StructuredOutputParser` handles raw JSON, markdown code fences, trailing commas, and rejects garbage ([`L10-L42`](../../tests/test_agent_llm.py#L10-L42)); `MockAgentLLM` deterministic playback ([`L46-L52`](../../tests/test_agent_llm.py#L46-L52)); `AgentLLM.get_context_length` prefers explicit Modelfile `num_ctx`, caches results, falls back to `model_info`, and handles non-Ollama/errors safely ([`L56-L125`](../../tests/test_agent_llm.py#L56-L125)); `llm_span` records token counts across Ollama, OpenAI (`stream_options: include_usage`), and Anthropic SSE ([`L129-L218`](../../tests/test_agent_llm.py#L129-L218)); `gpt-oss` `reasoning_effort` & `max_tokens` bump ([`L222-L244`](../../tests/test_agent_llm.py#L222-L244)); Ollama `/api/show` capability probing generalizes `think` across models and OpenAI `THINKING_LEVEL` + 400 fallback ([`L248-L329`](../../tests/test_agent_llm.py#L248-L329)) |
| [`tests/test_agent_nodes.py`](../../tests/test_agent_nodes.py#L1-L709) | 22 | `MockAgentLLM`, fake retriever/reranker/vector store, patched `web_search` & `fetch_page_markdown` | **Planner ([`L31-L50`](../../tests/test_agent_nodes.py#L31-L50)):** outline+queries parse and error propagation.<br>**Search & Scrape ([`L54-L178`](../../tests/test_agent_nodes.py#L54-L178), [`L656-L684`](../../tests/test_agent_nodes.py#L656-L684)):** executes unexecuted queries, ranks candidates round-robin across queries, filters junk/generic-word pages, deduplicates URLs, and continues past HTTP 403/failed scrapes until target met.<br>**Ingest ([`L181-L202`](../../tests/test_agent_nodes.py#L181-L202)):** indexes chunks & clears `raw_documents`.<br>**Synthesis ([`L206-L242`](../../tests/test_agent_nodes.py#L206-L242), [`L420-L652`](../../tests/test_agent_nodes.py#L420-L652)):** XML delimiters & no `c8a1f29b` example ID in prompt; reranker `<0.15` drop; uncovered-term warning; `sanitize_synthesized_section` leak strip; `section_sync` emission; zero-chunk revision preservation; `merge_section_contexts`.<br>**Reflect ([`L246-L417`](../../tests/test_agent_nodes.py#L246-L417), [`L688-L709`](../../tests/test_agent_nodes.py#L688-L709)):** gap detection, parametrized `max_iterations` guardrail (both `<` run and `>=` skip), no-truncation batching via `compute_reflect_batch_chars`, and off-topic follow-up filtering |
| [`tests/test_agent_citation_compiler.py`](../../tests/test_agent_citation_compiler.py#L1-L317) | 9 | Synthetic `ResearchState` drafts + `evidence_chunks` + fake vector store | Two-pass `[^chunk_id]` → `[1], [2]` resolution + `\n\n` References spacing ([`L9-L58`](../../tests/test_agent_citation_compiler.py#L9-L58)); preserves unmatched `[^tag]` verbatim for eval penalties ([`L61-L85`](../../tests/test_agent_citation_compiler.py#L61-L85)); preserves spacing around mixed matched/unmatched tags ([`L88-L114`](../../tests/test_agent_citation_compiler.py#L88-L114)); deduplicates Bibliography entries by canonical URL (`#fragment` stripped) while keeping empty-URL chunks distinct ([`L117-L176`](../../tests/test_agent_citation_compiler.py#L117-L176), [`L236-L273`](../../tests/test_agent_citation_compiler.py#L236-L273)); H2-only heading guard preserves H3 ([`L179-L197`](../../tests/test_agent_citation_compiler.py#L179-L197)); `normalize_inline_latex_spacing` ([`L200-L220`](../../tests/test_agent_citation_compiler.py#L200-L220)); `retain_collection=True` skips deletion ([`L223-L233`](../../tests/test_agent_citation_compiler.py#L223-L233)); strips leaked prompt blocks before resolution ([`L276-L317`](../../tests/test_agent_citation_compiler.py#L276-L317)) |
| [`tests/test_agent_graph_e2e.py`](../../tests/test_agent_graph_e2e.py#L1-L450) | 5 | `build_research_graph` with scripted `MockAgentLLM` + fake RAG + patched search/scrape | Single-iteration pass ([`L15-L94`](../../tests/test_agent_graph_e2e.py#L15-L94)); multi-loop cyclic self-correction ([`L98-L207`](../../tests/test_agent_graph_e2e.py#L98-L207)); revision preserves earlier `section_contexts` ([`L211-L292`](../../tests/test_agent_graph_e2e.py#L211-L292)); `max_iterations=1` skips wasted final reflection ([`L296-L377`](../../tests/test_agent_graph_e2e.py#L296-L377)); `max_iterations=0` completes 1 pass without invoking reflection LLM ([`L381-L450`](../../tests/test_agent_graph_e2e.py#L381-L450)) |

> [!IMPORTANT]
> Notice a legacy test/harness detail: [`tests/test_agent_nodes.py#L206-L242`](../../tests/test_agent_nodes.py#L206-L242), [`tests/test_agent_graph_e2e.py#L15-L94`](../../tests/test_agent_graph_e2e.py#L15-L94), [`tests/test_api_routes.py#L85-L230`](../../tests/test_api_routes.py#L85-L230), and [`eval/agent_harness.py#L402`](../../eval/agent_harness.py#L402) construct `ScoredChunk` with legacy kwargs (`hybrid_score`, `dense_score`, `sparse_score`), whereas [`rag/models.py#L73-L80`](../../rag/models.py#L73-L80) defines only `chunk`, `rrf_score`, and `reranker_score`. Pydantic v2 silently ignores extra kwargs by default, so these tests pass without error.

---

## 8. FastAPI Backend & Streaming Protocol (`29` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/test_api_llm_client.py`](../../tests/test_api_llm_client.py#L1-L190) | 6 | Mocked `httpx.AsyncClient` & streaming line iterators | `LocalLLMClient` Ollama & OpenAI sync + streaming completions ([`L14-L147`](../../tests/test_api_llm_client.py#L14-L147)); HTTP error bubbling ([`L151-L166`](../../tests/test_api_llm_client.py#L151-L166)); `AgentLLM` on `qwen3.5:4b` disables `think: False` and applies 120.0s timeout ([`L170-L190`](../../tests/test_api_llm_client.py#L170-L190)) |
| [`tests/test_api_services.py`](../../tests/test_api_services.py#L1-L194) | 8 | `ServiceManager` with patched `_probe_http`, subprocess spawners, `TestClient` | `is_local_url` detection ([`L19-L23`](../../tests/test_api_services.py#L19-L23)); already-online external services in server mode are neither owned nor stopped on shutdown ([`L27-L40`](../../tests/test_api_services.py#L27-L40)); default `QDRANT_MODE=memory` skips Docker & marks online ([`L44-L52`](../../tests/test_api_services.py#L44-L52)); remote URLs blocked from local spawn ([`L56-L63`](../../tests/test_api_services.py#L56-L63)); `shutdown()` stops owned Ollama & `docker stop deepsearch-qdrant` ([`L67-L95`](../../tests/test_api_services.py#L67-L95)); `POST /api/services/{service}/start` + `/health` overlay ([`L99-L139`](../../tests/test_api_services.py#L99-L139)); `/health` probes Phoenix HTTP reachability independently of manager state ([`L143-L167`](../../tests/test_api_services.py#L143-L167)); `resolve_cors_origins` & `CORSMiddleware` env override vs default `["*"]` ([`L171-L194`](../../tests/test_api_services.py#L171-L194)) |
| [`tests/test_api_sessions_and_models.py`](../../tests/test_api_sessions_and_models.py#L1-L216) | 5 | `tmp_path` `SessionStore`, mocked Ollama `/api/tags`, `TestClient` | URL path normalization (`_resolve_openai_chat_url`, `_resolve_anthropic_messages_url`, [`L32-L38`](../../tests/test_api_sessions_and_models.py#L32-L38)); `SessionStore` atomic CRUD + `../` path traversal guard ([`L41-L72`](../../tests/test_api_sessions_and_models.py#L41-L72)); `_apply_request_llm_overrides` ([`L75-L88`](../../tests/test_api_sessions_and_models.py#L75-L88)); `/api/models` never exposes API keys ([`L92-L112`](../../tests/test_api_sessions_and_models.py#L92-L112)); session REST routes + node-scoped SSE metadata ([`L116-L216`](../../tests/test_api_sessions_and_models.py#L116-L216)) |
| [`tests/test_api_routes.py`](../../tests/test_api_routes.py#L1-L776) | 12 | FastAPI `TestClient`, `StreamingMockAgentLLM`, fake retriever/reranker, `tmp_path` `SessionStore` | `/health` server-mode online/offline & default `memory` mode ([`L26-L85`](../../tests/test_api_routes.py#L26-L85)); 422 Pydantic validation on invalid payloads ([`L89-L103`](../../tests/test_api_routes.py#L89-L103)); full SSE lifecycle (`agent_status`, `token`, `chunk_preview`, `citation_map`, `done`, [`L107-L252`](../../tests/test_api_routes.py#L107-L252)); graceful `error` event emission ([`L256-L303`](../../tests/test_api_routes.py#L256-L303)); revision `iteration`/`is_revision` token metadata ([`L307-L450`](../../tests/test_api_routes.py#L307-L450)); `section_sync` emits `replace=True` ([`L454-L577`](../../tests/test_api_routes.py#L454-L577)); accumulated `search_queries` & `scraped_urls` preserved across iterations in SSE + `SessionStore` ([`L581-L734`](../../tests/test_api_routes.py#L581-L734)); `_apply_state_update` merges `section_contexts` ([`L737-L749`](../../tests/test_api_routes.py#L737-L749)); `/api/models` thinking capabilities & `ResearchRequest.thinking_level` forwarding ([`L752-L776`](../../tests/test_api_routes.py#L752-L776)) |

---

## 9. Frontend Workbench TypeScript Suite (`12` Tests)

All 4 files live alongside their implementation modules in `web/lib/` and run under Node (`tsx --test`) using `node:test` and `node:assert/strict`:

| File | Tests | Mock / Shim Strategy | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`web/lib/markdown-utils.test.ts`](../../web/lib/markdown-utils.test.ts#L1-L22) | 2 | Pure string inputs | Inserts missing spaces around inline `$...$` adjacent to text/digits ([`L5-L12`](../../web/lib/markdown-utils.test.ts#L5-L12)); leaves spaced math, parenthesized math `($x$)`, `$5-$10` currency, `$$...$$` display math, inline code, and fenced code blocks untouched ([`L14-L22`](../../web/lib/markdown-utils.test.ts#L14-L22)) |
| [`web/lib/remark-citations.test.ts`](../../web/lib/remark-citations.test.ts#L1-L40) | 1 | Synthetic `MdastNode` AST with `paragraph` + `inlineCode` | Rewrites both streaming `[^chunk_id]` (`data-chunk-id`) and compiled `[2]` (`data-citation-id`) into custom `citation` AST nodes while skipping `inlineCode` ([`L5-L40`](../../web/lib/remark-citations.test.ts#L5-L40)) |
| [`web/lib/report-sections.test.ts`](../../web/lib/report-sections.test.ts#L1-L169) | 6 | Pure state reducers | Preserves H2 outline order regardless of arrival order ([`L10-L50`](../../web/lib/report-sections.test.ts#L10-L50)); `replace: true` overwrites a single revised section in-place ([`L52-L77`](../../web/lib/report-sections.test.ts#L52-L77)); avoids double H2 headings while retaining extra sections ([`L79-L99`](../../web/lib/report-sections.test.ts#L79-L99)); prepends `##` above `###` subsections or `#1` hashtags ([`L101-L115`](../../web/lib/report-sections.test.ts#L101-L115), [`L145-L169`](../../web/lib/report-sections.test.ts#L145-L169)); `mergeChunkPreviewMap` deduplicates canonical URLs (`/` stripped) into sequential numbers and indexes both full `chunk_id` and 8-char prefix ([`L117-L143`](../../web/lib/report-sections.test.ts#L117-L143)) |
| [`web/lib/sse-client.test.ts`](../../web/lib/sse-client.test.ts#L1-L358) | 3 | `ReadableStream<Uint8Array>` helper `createSseStream` ([`L10-L21`](../../web/lib/sse-client.test.ts#L10-L21)), monkey-patched `globalThis.fetch` and `window.requestAnimationFrame` | Groups tokens by `section`, sets `replace=true` only on the first flush of a revised iteration ([`L23-L170`](../../web/lib/sse-client.test.ts#L23-L170)), resets `replace` after the first `rAF` flush across multiple async chunks & iterations ([`L172-L269`](../../web/lib/sse-client.test.ts#L172-L269)), and honors explicit backend `replace=true` on mid-pass `section_sync` frames ([`L271-L358`](../../web/lib/sse-client.test.ts#L271-L358)) |

---

## 10. Fine-Tuning, Synthetic Data & Evaluation Suites (`62` Tests)

| File | Tests | Key Fixtures / Mocks | Verified Invariants |
| :--- | :---: | :--- | :--- |
| [`tests/test_finetuning.py`](../../tests/test_finetuning.py#L1-L214) | 6 | Real `qlora_3b_rtx3050.yaml`, `DummyTokenizer` ([`L115-L150`](../../tests/test_finetuning.py#L115-L150)), `tempfile.TemporaryDirectory` | Validates RTX 3050 6 GB QLoRA YAML (NF4, double quant, `r=16`, 7 LoRA modules, batch 1, accum 4, `paged_adamw_8bit`, [`L19-L47`](../../tests/test_finetuning.py#L19-L47)); mock dataset schema validation ([`L50-L67`](../../tests/test_finetuning.py#L50-L67)); rejects missing files, bad JSON, missing `messages`, invalid roles, missing `assistant` ([`L70-L112`](../../tests/test_finetuning.py#L70-L112)); proves `ChatMLCompletionDataCollator` masks prompt + `<|im_start|>assistant\n` + `<pad>` with `-100` ([`L153-L176`](../../tests/test_finetuning.py#L153-L176)); Modelfile generation ([`L179-L202`](../../tests/test_finetuning.py#L179-L202)); `resolve_warmup_kwargs` maps `warmup_ratio` cleanly across Transformers 4.x/5.x ([`L205-L214`](../../tests/test_finetuning.py#L205-L214)) |
| [`tests/test_synthetic_data_generation.py`](../../tests/test_synthetic_data_generation.py#L1-L399) | 12 | Real `seed_topics.yaml`, dry-run generator, `tempfile` checkpoints | `>=20` topic seeds across 5 domains ([`L31-L48`](../../tests/test_synthetic_data_generation.py#L31-L48)); strict quality gates across all 4 tasks including hallucinated `[^chunk_id]` rejection ([`L51-L223`](../../tests/test_synthetic_data_generation.py#L51-L223)); citation & `[Chunk ...]` regexes ([`L226-L241`](../../tests/test_synthetic_data_generation.py#L226-L241)); batch parser & fenced JSON cleaning ([`L244-L250`](../../tests/test_synthetic_data_generation.py#L244-L250), [`L350-L364`](../../tests/test_synthetic_data_generation.py#L350-L364)); checkpoint resume from 10 to 16 ([`L253-L290`](../../tests/test_synthetic_data_generation.py#L253-L290)); `GeminiClient` quota/missing key ([`L293-L303`](../../tests/test_synthetic_data_generation.py#L293-L303)); deduplicating `merge_datasets` ([`L306-L347`](../../tests/test_synthetic_data_generation.py#L306-L347)); `RWTHGPTClient` task routing & quota budgets ([`L367-L399`](../../tests/test_synthetic_data_generation.py#L367-L399)) |
| [`tests/test_retrieval_eval.py`](../../tests/test_retrieval_eval.py#L1-L99) | 7 | `eval/retrieval_benchmark_dataset.json`, `tmp_path` | `TestRetrievalMetrics` (6 unit tests for Hit Rate, Recall@K, Precision@K, MRR, NDCG@K, summary dict, [`L18-L76`](../../tests/test_retrieval_eval.py#L18-L76)) + integration run over 24 queries comparing all 4 retrieval modes ([`L79-L99`](../../tests/test_retrieval_eval.py#L79-L99)) |
| [`tests/test_eval_suite.py`](../../tests/test_eval_suite.py#L1-L301) | 19 | `eval/test_dataset_tasks.jsonl`, `eval/test_dataset.json`, `MockJudge`, `RagasEvaluator(force_mock=True)`, `tmp_path` | `TestMetrics` (11 tests: JSON extraction, tool calling, grounded synthesis & `[1]` fallback, query diversity/decomposition, gap reflection, [`L24-L122`](../../tests/test_eval_suite.py#L24-L122)); `TestLLMJudge` (3 tests, [`L125-L154`](../../tests/test_eval_suite.py#L125-L154)); `TestDatasetAndRagas` (2 tests, [`L157-L179`](../../tests/test_eval_suite.py#L157-L179)); `TestBenchmarkRunner` (3 tests: `--mode tasks`, multi-iteration checkpoints `0,1,3,5` carry-forward semantics, `Δ (0→5)` aggregation, [`L182-L301`](../../tests/test_eval_suite.py#L182-L301)) |
| [`tests/test_ragas_evaluator.py`](../../tests/test_ragas_evaluator.py#L1-L641) | 19 | Patched Ragas `Faithfulness`/`AnswerRelevancy`/`ContextPrecisionWithoutReference`, `AsyncMock`, `monkeypatch` env, `tmp_path` | `parse_target_spec` & `resolve_judge_configs` priority ([`L25-L50`](../../tests/test_ragas_evaluator.py#L25-L50)); `FastEmbedRagasEmbeddings` async delegation ([`L54-L63`](../../tests/test_ragas_evaluator.py#L54-L63)); mock vs section-level Ragas scoring where report-level `faithfulness`/`answer_relevancy` remain `None` ([`L66-L171`](../../tests/test_ragas_evaluator.py#L66-L171)); 25-topic reference-free dataset schema & `--reference-free` guards ([`L174-L278`](../../tests/test_ragas_evaluator.py#L174-L278)); legacy `SessionRecord` backwards compatibility ([`L281-L309`](../../tests/test_ragas_evaluator.py#L281-L309)); `_compute_composite_score` 6-term weight renormalization (`unmatched_citations` penalty) & citation sensitivity ([`L312-L357`](../../tests/test_ragas_evaluator.py#L312-L357)); `_build_section_records` cited-chunk prioritization & `>6` chunk retention ([`L360-L430`](../../tests/test_ragas_evaluator.py#L360-L430)); `apreflight_judge` fail-fast vs rotation ([`L434-L473`](../../tests/test_ragas_evaluator.py#L434-L473)); checkpoint/resume skip ([`L476-L522`](../../tests/test_ragas_evaluator.py#L476-L522)); untouched orphan `[^tag]` citation precision penalty ([`L525-L580`](../../tests/test_ragas_evaluator.py#L525-L580)); column-winner highlighting & tie handling in Markdown/terminal scorecards ([`L583-L641`](../../tests/test_ragas_evaluator.py#L583-L641)) |

---

## 11. AI Tutor Kit (Copy-Paste Study Prompt & Self-Check)

### Copy-Paste AI Tutor Prompt

> "I am studying Chapter 11 ([`11_verification_and_tests.md`](./11_verification_and_tests.md)) of DeepSearch-Local. Pick one behavioral invariant from the test suite (e.g., SSRF redirect checks, `ChatMLCompletionDataCollator` `-100` masking, `section_sync` `replace=true` handling, or untouched orphan `[^tag]` scoring), open both the production source file and the exact test function, and explain how the test proves the production code cannot regress."

### Self-Check Questions

<details>
<summary>1. Why does <code>tests/test_agent_citation_compiler.py</code> assert that unmatched <code>[^hallucinated]</code> tags remain verbatim instead of being stripped?</summary>

Leaving unmatched tags intact (see [`test_compiler_leaves_unmatched_citations_untouched`](../../tests/test_agent_citation_compiler.py#L61-L85) and [`test_compiled_report_with_untouched_orphan_tags_penalizes_citation_precision`](../../tests/test_ragas_evaluator.py#L525-L580)) allows downstream evaluation (`RagasEvaluator`) to detect and penalize `unmatched_citations` rather than silently hiding hallucinated citations.

</details>

<details>
<summary>2. How does <code>web/lib/sse-client.test.ts</code> verify streaming revision behavior without a real browser or FastAPI server?</summary>

It builds an in-memory `ReadableStream<Uint8Array>` (`createSseStream`), temporarily mocks `globalThis.fetch` and `window.requestAnimationFrame`, and manually drives `rAF` ticks between `pass 0`, `pass 1`, and `section_sync` frames to prove `replace=true` fires only on the first flushed batch of a revision or an explicit `section_sync` override ([`L172-L358`](../../web/lib/sse-client.test.ts#L172-L358)).

</details>

<details>
<summary>3. Why do 4 test/eval call sites pass <code>hybrid_score</code> / <code>dense_score</code> to <code>ScoredChunk</code> without failing?</summary>

[`rag/models.py#L73-L80`](../../rag/models.py#L73-L80) defines `ScoredChunk` with `chunk`, `rrf_score`, and `reranker_score`, and Pydantic v2's default `extra="ignore"` silently drops legacy `hybrid_score`, `dense_score`, and `sparse_score` keyword arguments passed by [`tests/test_agent_nodes.py#L206-L242`](../../tests/test_agent_nodes.py#L206-L242) and [`eval/agent_harness.py#L402`](../../eval/agent_harness.py#L402).

</details>

<details>
<summary>4. What guarantees in <code>tests/test_api_services.py</code> prevent DeepSearch from accidentally killing a user's pre-existing Ollama or Qdrant process?</summary>

[`test_already_online_services_are_not_owned_or_stopped`](../../tests/test_api_services.py#L27-L39) verifies that when `_probe_http` shows a dependency is already reachable before `ServiceManager` starts it, ownership flags stay `False` so `shutdown()` leaves external processes untouched.

</details>
