# Chapter 07 — FastAPI Orchestrator, Multi-Channel SSE, Service Supervision & Session Store

> **Progress:** `68% → 78%`  
> **Layer Role:** Bridges the Next.js/Tauri UI to the LangGraph state machine via multi-channel Server-Sent Events (`POST /api/research/stream`), supervises local Ollama/Qdrant/Phoenix lifecycles, exposes provider/model discovery, and persists completed research dossiers atomically on disk.  
> **Prerequisites:** [04_agent_core.md](./04_agent_core.md), [05_agent_nodes.md](./05_agent_nodes.md), [06_telemetry.md](./06_telemetry.md)  
> **Downstream Consumers:** [08_web_and_tauri.md](./08_web_and_tauri.md) (`web/lib/api-client.ts`, `web/lib/sse-client.ts`, `src-tauri/src/lib.rs`)

---

## 1. Conceptual References

- **SSE Protocol, Concurrency & Event Envelopes:** [api/api_jargon_explainer.md](../../api/api_jargon_explainer.md#L1-L214)

---

## 2. Ordered Reading Checklist

1. [api/__init__.py](../../api/__init__.py#L1-L1) & [api/routes/__init__.py](../../api/routes/__init__.py#L1-L7) — Package boundaries
2. [api/session_store.py](../../api/session_store.py#L1-L142) — `SessionRecord`, `SessionSummary`, atomic file store
3. [api/service_manager.py](../../api/service_manager.py#L1-L352) — Background Ollama/Qdrant/Phoenix lifecycle & ownership safety
4. [api/llm_client.py](../../api/llm_client.py#L1-L204) — `LocalLLMClient` dual-engine wrapper
5. [api/routes/models.py](../../api/routes/models.py#L1-L103) — `GET /api/models` live Ollama tag polling & provider presets
6. [api/routes/services.py](../../api/routes/services.py#L1-L25) — `POST /api/services/{service}/start`
7. [api/routes/sessions.py](../../api/routes/sessions.py#L1-L51) — `GET`/`DELETE /api/sessions`
8. [api/routes/research.py](../../api/routes/research.py#L1-L476) — `POST /api/research/stream` SSE queue pump & reducer replay
9. [api/main.py](../../api/main.py#L1-L175) — `create_app`, `resolve_cors_origins`, `lifespan`, `/health` dependency overlay & optional static mount

---

## 3. SSE Multiplexing & Background Service Topology

```mermaid
sequenceDiagram
    autonumber
    participant UI as Next.js / Tauri Client
    participant SSE as stream_research() (/api/research/stream)
    participant Q as asyncio.Queue
    participant Task as run_agent_pipeline()
    participant Graph as LangGraph astream(updates)

    UI->>SSE: POST /api/research/stream (ResearchRequest)
    SSE->>Task: asyncio.create_task(...)
    Task->>Q: agent_status {node: "start", trace_url}
    Task->>Graph: progress_callback_context(_on_progress) + token_callback(_on_token)
    par Token & Progress Streaming
        Graph-->>Q: token {token, node, section, iteration, is_revision}
        Graph-->>Q: chunk_preview [{chunk_id, title, url, snippet}]
        Graph-->>Q: token {replace: true, token: clean_draft}
    and Graph Superstep Deltas
        Graph-->>Task: (node_name, node_output)
        Task->>Task: _apply_state_update(last_state_data, node_output)
        Task->>Q: agent_status {phase: "completed", outline, queries, urls}
        opt node_name == "compiler"
            Task->>Q: citation_map {"1": {...}}
        end
    end
    Task->>Task: session_store.save_session(SessionRecord)
    Task->>Q: done {session_id, final_report, ...} then None sentinel
    SSE-->>UI: EventSourceResponse yields events (cancels Task on disconnect)
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [api/main.py](../../api/main.py) (175 lines)

Bootstraps environment variables, lifespan background services, routers, `/health` aggregation, and optional static hosting.

- **Env Order, CORS & Lifespan** ([main.py](../../api/main.py#L17-L88))
  - Calls `load_dotenv()` at `L17` **before** importing routers/managers (`L19-L25`) so module-level `os.getenv(...)` calls see `.env`.
  - `resolve_cors_origins()` (`L56-L60`) parses comma-separated `CORS_ORIGINS` overrides and falls back to `["*"]` when unset.
  - `lifespan` (`L66-L73`): Calls `get_service_manager().start_all_background()` (non-blocking async task spawning) on startup and `await service_manager.shutdown()` on exit.
- **`/health` Dependency Probe Overlay** ([main.py](../../api/main.py#L28-L53), [L96-L160](../../api/main.py#L96-L160))
  - Concurrently probes Ollama (`/`) and Phoenix (`/`) via `_probe_service` (`L28-L38`) inside `asyncio.gather` with 1.5s timeouts (`L104-L120`).
  - Checks `resolve_qdrant_mode()`: in default `"memory"` mode (`L105-L114`), skips probing `:6333` and reports Qdrant as `{"status": "online", "url": "memory://", "mode": "memory"}`. In `"server"` mode (`L115-L123`), probes `/healthz` and attaches `"mode": "server"`.
  - `_merge_service_status` (`L41-L53`): If an HTTP probe reports `"offline"`, checks `ServiceManager.get_state(service_name)` and overlays `"starting"` or `"error"` (with `last_error`) so the UI StatusBar distinguishes "currently booting" from "broken/offline".
  - Only queries `telemetry.get_trace_url()` via `asyncio.to_thread` when Phoenix is `"online"` (`L137-L140`) so offline probes never block on Relay ID resolution.
- **Optional Static Frontend** ([main.py](../../api/main.py#L162-L165)): If `SERVE_STATIC_WEB=true` and `web/out/` exists, mounts the static Next.js build at `/`.

---

### 4.2 [api/service_manager.py](../../api/service_manager.py) (352 lines)

Supervises local Ollama, Qdrant (in-memory by default, or Docker in server mode), and Arize Phoenix safely without clobbering pre-existing daemons.

- **Loopback Guard & Locks** ([service_manager.py](../../api/service_manager.py#L25-L77))
  - `is_local_url` (`L28-L34`): Restricts hostname to `{"localhost", "127.0.0.1", "::1"}` so `ServiceManager` never tries spawning processes for remote cloud URLs.
  - `_probe_http` (`L37-L44`) & `ServiceRuntimeState` (`L48-L52`): Async status prober and mutable per-service state container (`status`, `last_error`).
  - Per-service `asyncio.Lock` (`L65-L69`) prevents concurrent `/api/services/{service}/start` clicks and startup tasks from double-launching processes.
- **Non-Destructive Ownership Model** ([service_manager.py](../../api/service_manager.py#L97-L290))
  - `start_all_background` (`L97-L111`): When `resolve_qdrant_mode() == "memory"`, immediately marks Qdrant `"online"` and only starts `("ollama", "phoenix")`.
  - `ensure_ollama_started` (`L113-L178`): Probes `/` first; if already online, marks `"online"` without setting `_owned_ollama_proc` (`L117-L119`). Otherwise spawns `ollama serve` with `start_new_session=True` (`L138-L144`), polls up to 15s, and handles races where `systemd` starts Ollama right as the spawned process exits (`L160-L164`).
  - `ensure_qdrant_started` (`L180-L256`): Returns `"online"` immediately in `"memory"` mode (`L183-L185`). In `"server"` mode, tries `docker start deepsearch-qdrant` (`L210-L217`), falling back to `docker compose up -d qdrant` (`L226-L236`), polling `/healthz` up to 20s and setting `_owned_qdrant_container = True`.
  - `ensure_phoenix_started(force_enable=False)` (`L258-L286`): Runs `telemetry.start()` via `asyncio.to_thread` and sets `_owned_phoenix = telemetry.is_owned_embedded`. Note `trigger_start("phoenix")` passes `force_enable=True` (`L290-L299`) so a user manually clicking "Start" in the UI overrides `PHOENIX_ENABLED=false`.
- **Clean Shutdown** ([service_manager.py](../../api/service_manager.py#L302-L342)): Cancels active startup tasks, terminates only `_owned_ollama_proc` (SIGTERM -> 3s wait -> SIGKILL), runs `docker stop deepsearch-qdrant` only if `_owned_qdrant_container` is True, and stops/flushes Phoenix appropriately.

---

### 4.3 [api/session_store.py](../../api/session_store.py) (142 lines)

Provides thread-safe, path-traversal-proof JSON persistence under `data/sessions/`.

- **`SessionRecord`, `SessionSummary` & Singleton Getter** ([session_store.py](../../api/session_store.py#L20-L53), [`get_session_store`](../../api/session_store.py#L137-L142)): `SessionRecord` stores full report artifacts (`outline`, `search_queries`, `scraped_urls`, `citation_map`, `evidence_chunks`, `section_contexts`, `final_report`, `trace_id`, `trace_url`) while deliberately **excluding** transient `api_key` values. `get_session_store()` returns the process-wide `SessionStore` instance.
- **Security & Atomicity** ([session_store.py](../../api/session_store.py#L17`, [L64-L131](../../api/session_store.py#L64-L131))
  - `_validate_session_id` (`L64-L67`) enforces `^[a-zA-Z0-9_-]{1,64}$`, blocking path traversal (`../`).
  - `save_session` (`L69-L78`) writes to `{session_id}.json.tmp` and calls `tmp_path.replace(target)` under `self._lock` (`threading.Lock`) so readers never observe truncated JSON.
  - `list_sessions` (`L80-L113`) skips corrupt files cleanly (`L109-L110`) and sorts results newest-first by `created_at` (`L112`).

---

### 4.4 [api/llm_client.py](../../api/llm_client.py) (204 lines)

Standalone dual-engine async client normalizing Ollama `/api/chat` responses into OpenAI format (distinct from `agent.llm.AgentLLM`, which drives live graph execution in `api/routes/research.py`).

- **`LocalLLMClient`** ([llm_client.py](../../api/llm_client.py#L21-L204))
  - `chat_completion` (`L60-L126`): Maps Ollama's `prompt_eval_count` / `eval_count` and `message` object into OpenAI-style `choices[0].message` and `usage` (`L88-L110`).
  - `stream_chat_completion` (`L128-L204`): Async generator yielding raw string tokens from Ollama NDJSON (`L149-L168`) or OpenAI SSE `data: ` lines (`L181-L204`).

---

### 4.5 Supporting Routers: `models.py`, `services.py`, `sessions.py`

- **[api/routes/models.py](../../api/routes/models.py) (154 lines):** `list_models_and_providers` (`L79-L154`, `GET /api/models`) queries local Ollama `/api/tags` (`fetch_ollama_models`, 1.5s timeout at `L22-L37`) and probes `/api/show` concurrently (`fetch_ollama_model_capabilities` at `L40-L76`) to return `default_thinking_level`, `ollama_thinking_support`, and 5 provider presets (`ollama`, `openrouter`, `openai`, `anthropic`, `custom`) with `has_env_key` booleans (scrubbing `"your_..."` placeholders via `_has_env` at `L17-L19` so secrets are never sent to the browser!).
- **[api/routes/services.py](../../api/routes/services.py) (25 lines):** `start_service` (`L15-L25`, `POST /api/services/{service}/start`) delegates to `ServiceManager.trigger_start(service)` and returns `{service, status, detail}`.
- **[api/routes/sessions.py](../../api/routes/sessions.py) (51 lines):** Exposes `list_research_sessions` (`L15-L19`, `GET /api/sessions`), `get_research_session` (`L23-L35`, `GET /api/sessions/{session_id}`), and `delete_research_session` (`L39-L51`, `DELETE /api/sessions/{session_id}`), translating invalid ID `ValueError`s into HTTP `400` and missing records into HTTP `404`.

---

### 4.6 [api/routes/research.py](../../api/routes/research.py) (482 lines)

Core SSE research endpoint orchestrating provider overrides, LangGraph execution, reducer replay, and client-abort cancellation.

- **Request Schema & Dynamic Provider Overrides** ([research.py](../../api/routes/research.py#L46-L146))
  - `ResearchRequest` (`L46-L60`): Validates non-empty `topic`, `0 <= max_iterations <= 5`, `retain_collection`, and transient `provider`/`model`/`base_url`/`api_key`/`thinking_level`.
  - `_apply_request_llm_overrides` (`L78-L109`): Preserves non-`AgentLLM` test mocks untouched (`if not isinstance(llm, AgentLLM): return llm` at `L80-L81`). Otherwise creates a request-scoped `AgentLLM` forwarding `thinking_level`, normalizing `"openrouter"`, `"custom"`, and `"vllm"` to `"openai"` protocol while falling back to `_resolve_env_api_key` (`L63-L75`) if UI omitted a key.
  - Dependency hooks (`get_llm`, `get_vector_store`, `get_retriever`, `get_reranker`, `get_chunker` at `L112-L145`) allow tests to inject in-memory Qdrant and mock LLMs via `app.dependency_overrides`.

- **Reducer Parity (`_apply_state_update` & `_dedupe_preserve_order`)** ([research.py](../../api/routes/research.py#L148-L180))
  - **Design Rationale ("Why"):** `graph.astream(..., stream_mode="updates")` emits only **deltas** returned by each node rather than the full accumulated `ResearchState`. `_apply_state_update` (`L163-L180`) and `_dedupe_preserve_order` (`L152-L160`) replay exact `ResearchState` reducers (`operator.add` on `_LIST_ADD_STATE_FIELDS`, `merge_url_sets` on `scraped_urls`, `merge_section_contexts` on `section_contexts`) onto `last_state_data` so intermediate `agent_status` snapshots and the final `SessionRecord` never lose prior iterations' queries, URLs, or chunks!

- **Multi-Channel SSE Pump (`run_agent_pipeline` & `stream_research`)** ([research.py](../../api/routes/research.py#L183-L482))
  - **Six SSE Event Types Pushed into `queue`:**
    1. `agent_status` (`L256`, `L304`, `L340`): Initial `"start"`, live per-node/per-section `"started"`, and `"completed"` updates carrying `trace_id`, `trace_url`, `outline`, `search_queries`, `scraped_urls`, and `sections_completed`.
    2. `token` (streamed, `L218-L227`): Tagged via `get_stream_context()` (`node`, `section`, `iteration`, `is_revision`).
    3. `chunk_preview` (`L278-L281`): Top-4 reranked chunks emitted immediately when `synthesis_loop` starts drafting a section (`phase == "evidence"`).
    4. `token` with `"replace": True` (`L287-L297`): Triggered on `phase == "section_sync"` when `synthesis_loop` sanitizes prompt leaks or emits a deterministic insufficient-evidence notice so the UI replaces streamed tokens atomically.
    5. `citation_map` (`L359-L365`): Emitted as soon as `"compiler"` outputs its normalized citation dictionary.
    6. `done` / `error` (`L399-L425`): Saved to `SessionStore` before emitting `done` (avoiding race conditions if the UI refreshes session history on `done`), followed by `await queue.put(None)` sentinel in `finally:` (`L427`).
  - **Disconnect Cancellation Loop (`L457-L481`):** `event_generator()` polls `queue.get()` with a 1.0-second timeout (`L465`), checking `await raw_request.is_disconnected()` (`L460`) each cycle. On client abort or stream close, `finally:` cancels `pipeline_task` cleanly (`L473-L480`), stopping further LLM/scraping spend immediately.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 07 (FastAPI Backend, SSE Multiplexing, ServiceManager & SessionStore)** in `DeepSearchLocal`. Read `api/main.py`, `api/service_manager.py`, `api/session_store.py`, and `api/routes/research.py`. Walk me through: (1) why `api/routes/research.py` uses `_apply_state_update` alongside `graph.astream(..., stream_mode="updates")`, (2) how `_on_token`, `_on_progress`, and `event_generator()` coordinate via `asyncio.Queue` and cancel cleanly on disconnect, and (3) how `ServiceManager` avoids killing pre-existing Ollama/Qdrant instances. Quiz me on 3 edge cases afterwards.

### Self-Check Questions

1. **Why must `api/routes/research.py` maintain `last_state_data` using `_apply_state_update` instead of just writing `last_state_data.update(node_output)`?**
   <details>
   <summary>Answer</summary>
   <code>graph.astream(..., stream_mode="updates")</code> yields only each node's return dictionary. A plain <code>dict.update()</code> would overwrite cumulative fields like <code>search_queries</code>, <code>executed_queries</code>, <code>evidence_chunks</code>, <code>scraped_urls</code>, and <code>section_contexts</code> instead of applying <code>operator.add</code>, <code>merge_url_sets</code>, and <code>merge_section_contexts</code>.
   </details>

2. **Why does `_apply_request_llm_overrides` return immediately `if not isinstance(llm, AgentLLM)`?**
   <details>
   <summary>Answer</summary>
   So automated tests that override <code>get_llm</code> with <code>MockAgentLLM</code> or <code>StreamingMockAgentLLM</code> do not get replaced by a real HTTP <code>AgentLLM</code> instance when a request specifies <code>provider</code> or <code>model</code>.
   </details>

3. **How does `ServiceManager` prevent stopping an Ollama server or Qdrant container you already started manually outside the app?**
   <details>
   <summary>Answer</summary>
   In <code>ensure_ollama_started</code> and <code>ensure_qdrant_started</code>, if the initial HTTP probe succeeds, the service is marked <code>"online"</code> and returns immediately without setting <code>_owned_ollama_proc</code> or <code>_owned_qdrant_container</code>; <code>shutdown()</code> only terminates resources flagged as session-owned.
   </details>

4. **Why does `api/routes/models.py` return `has_env_key: bool` instead of the actual API key string from `.env`?**
   <details>
   <summary>Answer</summary>
   Returning only a boolean flag prevents exposing backend secrets (<code>OPENROUTER_API_KEY</code>, <code>OPENAI_API_KEY</code>, <code>ANTHROPIC_API_KEY</code>, <code>RWTH_GPT_API_KEY</code>) to the browser UI while still indicating which cloud providers are ready to use without re-entering a key.
   </details>
