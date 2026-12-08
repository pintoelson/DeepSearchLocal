# Chapter 06 — Embedded Arize Phoenix & OpenInference Observability

> **Progress:** `62% → 68%`  
> **Layer Role:** Provides zero-Docker, SQLite-backed Arize Phoenix trace visualization (`:6006`) and fail-open OpenTelemetry / OpenInference instrumentation across LangGraph nodes, LLM calls, tool calls, RAG retrieval, reranking, and vector embeddings.  
> **Prerequisites:** [01_infra_and_config.md](./01_infra_and_config.md), [03_rag_engine.md](./03_rag_engine.md), [04_agent_core.md](./04_agent_core.md)  
> **Downstream Consumers:** [07_api_backend.md](./07_api_backend.md) (`ServiceManager`, `/health`, `run_agent_pipeline`), [08_web_and_tauri.md](./08_web_and_tauri.md) (`TopBar`, `open_phoenix_window`), and [03_rag_engine.md](./03_rag_engine.md) / [04_agent_core.md](./04_agent_core.md) / [05_agent_nodes.md](./05_agent_nodes.md).

---

## 1. Conceptual References

- **Traces, OpenTelemetry, OpenInference & RAM Budget:** [telemetry/llmops_jargon_explainer.md](../../telemetry/llmops_jargon_explainer.md#L1-L259)

> [!NOTE]
> **Architecture Note — Isolated Tracing vs. Evaluation**
> DeepSearch-Local cleanly separates execution observability (`telemetry/`) from automated RAG/citation grading (`eval/ragas_evaluator.py`). Moreover, `TelemetryManager` intentionally registers an **isolated** `TracerProvider` (`set_global_tracer_provider=False` at [telemetry/manager.py](../../telemetry/manager.py#L255)), preventing FastAPI `/health` polling from flooding Phoenix with noise spans.

---

## 2. Ordered Reading Checklist

1. [telemetry/__init__.py](../../telemetry/__init__.py#L1-L14) — Public exports
2. [telemetry/manager.py](../../telemetry/manager.py#L1-L359) — `TelemetryManager` singleton, fail-closed startup, Relay project ID lookup, `research_trace_span`
3. [telemetry/spans.py](../../telemetry/spans.py#L1-L306) — `langgraph_node_context` bridge & OpenInference span helpers

---

## 3. Span Nesting & Trace Architecture

```mermaid
flowchart TD
    Root["research_trace_span()<br/>(CHAIN span, session.id, input.value)"] --> LG["LangChainInstrumentor<br/>LangGraph Node Spans"]
    LG --> Bridge["langgraph_node_context(config)<br/>attaches active node_span to OTel contextvars"]
    Bridge --> Tool["tool_span()<br/>TOOL (web_search, fetch_page_markdown)"]
    Bridge --> Emb["embedding_span() + record_embedding_batch()<br/>EMBEDDING (bge-small vectors)"]
    Bridge --> Ret["rag_retrieval_span()<br/>RETRIEVER (Qdrant RRF)"]
    Bridge --> RR["rerank_span()<br/>RERANKER (bge-reranker-base)"]
    Bridge --> LLM["llm_span() + record_llm_result()<br/>LLM (messages + token counts)"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [telemetry/manager.py](../../telemetry/manager.py) (359 lines)

Manages the embedded Phoenix server lifecycle, SQLite storage path resolution, and root research trace spans.

- **Optional Dependency Shield & DB Resolution** ([manager.py](../../telemetry/manager.py#L22-L42))
  - Wraps `phoenix`, `openinference.instrumentation.langchain`, and `opentelemetry` imports in `try/except ImportError` setting `HAS_PHOENIX` (`L22-L31`) so environments without Phoenix degrade gracefully to no-ops.
  - `_resolve_database_url(raw_url)` (`L34-L42`): Resolves relative `sqlite:///data/phoenix.db` URIs against `PROJECT_ROOT` (`L20`) into absolute paths (`sqlite:////...`), ensuring Tauri or external scripts always target the same SQLite database regardless of `cwd`.

- **`TelemetryManager` Initialization, Probing & Project ID Resolution** ([manager.py](../../telemetry/manager.py#L55-L178))
  - Singleton via `get_instance()` (`L78-L82`) and `get_telemetry_manager()` (`L357-L359`).
  - `connect_host` (`L85-L89`): Converts wildcard bind hosts (`0.0.0.0`, `::`, `""`) into `127.0.0.1` so clickable trace URLs work in browsers/Tauri WebViews.
  - `_is_phoenix_listening` (`L123-L131`): Probes `GET /v1/projects` and checks `"x-phoenix-server-version"` header or `"data"` response text—avoiding false positives if an unrelated local app occupies port `6006`.
  - `resolve_project_id(create_if_missing=False)` (`L133-L161`): Queries `/v1/projects/{encoded_name}` (or creates via `POST /v1/projects`) to obtain Phoenix's Relay global node ID (e.g., `UHJvamVjdDoy`) and caches it in `_cached_project_id`, because Phoenix UI deep links require Relay IDs rather than raw project names!

- **Startup & Shutdown (`start`, `stop`)** ([manager.py](../../telemetry/manager.py#L179-L293))
  - **Three-Way Startup Resolution (`L205-L247`):**
    1. Reuses an already-active `px.active_session()` in-process (`L205-L209`).
    2. Attaches non-destructively (`_attached_external = True`) if `_is_phoenix_listening()` detects an external Phoenix server (`L210-L213`).
    3. Otherwise launches `px.launch_app(host=self.host, run_in_thread=True, use_temp_dir=False)` (`L222-L226`), **failing closed** (`_is_started = False`, recording `_last_error`) if `launch_app` returns `None`/inactive or fails HTTP readiness polling (`10 * 0.2s` at `L236-L247`).
  - **Isolated OTel Provider (`L250-L262`):** Calls `register_phoenix_tracer(..., set_global_tracer_provider=False)` (`L255`) and instruments `LangChainInstrumentor` exclusively against `self._tracer_provider` (`L262`).
  - `stop()` (`L273-L293`): Calls `force_flush()`, uninstruments `LangChainInstrumentor`, and calls `px.close_app()` **only if `self.is_owned_embedded` is True** (`L283-L284`), leaving external Phoenix servers untouched.

- **Trace URLs & Root Span (`get_trace_url`, `research_trace_span`)** ([manager.py](../../telemetry/manager.py#L295-L355))
  - `get_trace_url` (`L295-L305`): Generates `{base_url}/projects/{project_id}/traces/{trace_id}` when `project_id` is available, falling back to `{base_url}/`.
  - `research_trace_span(session_id, topic)` (`L320-L354`): Opens the root `CHAIN` span (`"research:session"`), extracts the real 32-hex-char OpenTelemetry `trace_id` (`format(span_ctx.trace_id, "032x")` at `L336`), yields a live `TraceSession`, records exceptions on failure, and calls `self.force_flush()` in `finally:` (`L354`).

---

### 4.2 [telemetry/spans.py](../../telemetry/spans.py) (306 lines)

Provides fail-open context managers emitting OpenInference attributes onto the isolated tracer.

- **`_get_tracer(name)`** ([spans.py](../../telemetry/spans.py#L24-L29)): Pulls `get_telemetry_manager().get_tracer(name)` first so spans go to Phoenix's isolated `TracerProvider`, falling back to `opentelemetry.trace.get_tracer(name)`.
- **`langgraph_node_context(config)`** ([spans.py](../../telemetry/spans.py#L211-L241))
  - **Design Rationale ("Why"):** LangChain/LangGraph creates spans inside callback handlers (`parent_run_id`) rather than automatically binding them into Python's active OTel `contextvars` across every async node wrapper. `langgraph_node_context` inspects `config.get("callbacks")`, searches `handlers + inheritable_handlers` for `handler.get_span(parent_run_id)`, and runs `with trace.use_span(node_span, end_on_exit=False):` (`L240`) so child spans (`tool_span`, `rag_retrieval_span`, `llm_span`) nest under their exact LangGraph node!
- **OpenInference Domain Spans:**
  - `tool_span` (`L33-L64`): `openinference.span.kind = "TOOL"`, `tool.name`, `tool.parameters.*`, `tool.execution_duration_sec`.
  - `rag_retrieval_span` (`L68-L105`): `RETRIEVER`, `rag.query`, `rag.top_k`, `rag.retrieval_duration_sec`.
  - `rerank_span` (`L109-L149`): `RERANKER`, `reranker.query`, `reranker.input_candidates`, `reranker.top_k`, `reranker.duration_sec`.
  - `embedding_span` + `record_embedding_batch` (`L153-L208`): `EMBEDDING`, `embedding.model_name`, plus `embedding.embeddings.{idx}.embedding.text` (capped at `1000` chars) and `embedding.vector` floats powering Phoenix's 3D vector projector.
  - `llm_span` + `record_llm_result` (`L245-L306`): `LLM`, `llm.model_name`, `llm.provider`, `llm.invocation_parameters` JSON, `llm.input_messages.*`, `llm.output_messages.0.*`, and `llm.token_count.{prompt,completion,total}` (computing `total` automatically when omitted at `L303-L304`).

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 06 (Telemetry & OpenInference Observability)** in `DeepSearchLocal`. Read `telemetry/manager.py` and `telemetry/spans.py`. Explain: (1) why `TelemetryManager.start()` passes `set_global_tracer_provider=False` and probes `/v1/projects` before attaching, (2) why `resolve_project_id` exists for deep links, and (3) how `langgraph_node_context(config)` bridges LangChain callback handlers with OpenTelemetry `contextvars`. Quiz me with 2 questions afterwards.

### Self-Check Questions

1. **Why does `TelemetryManager.start()` set `set_global_tracer_provider=False` instead of registering Phoenix as the global OpenTelemetry provider?**
   <details>
   <summary>Answer</summary>
   So unrelated background instrumentation (such as frequent FastAPI <code>/health</code> polling or HTTP client calls) does not emit trace spam into Phoenix; only explicitly instrumented LangGraph runs and <code>telemetry/spans.py</code> helpers export to Phoenix's isolated <code>TracerProvider</code>.
   </details>

2. **What breaks in the Phoenix trace tree if `graph.py` calls node functions directly without wrapping them in `langgraph_node_context(config)`?**
   <details>
   <summary>Answer</summary>
   Child spans emitted inside nodes (<code>tool_span</code>, <code>rag_retrieval_span</code>, <code>rerank_span</code>, <code>llm_span</code>) would attach directly under the root <code>research:session</code> span (or become disconnected spans) instead of nesting neatly inside each LangGraph node's span.
   </details>

3. **Why does `TelemetryManager` avoid calling `px.close_app()` on shutdown when `_attached_external` is `True`?**
   <details>
   <summary>Answer</summary>
   Because Phoenix was already running externally before this API process started; only an embedded instance owned by <code>TelemetryManager</code> (<code>is_owned_embedded == True</code>) should be closed when FastAPI shuts down.
   </details>
