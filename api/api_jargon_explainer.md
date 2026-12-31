# Technical Explainer: FastAPI Server, Multi-Channel SSE Streaming & Dual-Engine LLM Client

This document breaks down the fundamental concepts, network streaming protocols, asynchronous concurrency models, and design rationale behind **Section 3.5 & Section 2 (FastAPI Server, Local Serving & SSE Streaming)** of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Fully Implemented — Phase 5 (PRD Section 3.5)**  
> The FastAPI application (`api/main.py`), multi-channel SSE research endpoint (`api/routes/research.py`), provider/session/service routers (`api/routes/models.py`, `sessions.py`, `services.py`), background `ServiceManager` (`api/service_manager.py`), atomic `SessionStore` (`api/session_store.py`), and `LocalLLMClient` (`api/llm_client.py`) are implemented and verified by automated tests (`tests/test_api_*.py`).

---

## 1. The Core Architectural Challenge

An autonomous deep research agent does not behave like a standard chat assistant. While a chat completion finishes in 1–3 seconds, a multi-step research run requires **60 to 180+ seconds**, executing multiple sequential steps:
- Decomposing topics into outlines and orthogonal queries (`planner`)
- Executing searches across DuckDuckGo / SearXNG / Tavily and scraping pages (`search_scrape`)
- Offloading text to CPU embeddings in Qdrant (`ingestion`)
- Synthesizing sections iteratively with Top-4 cross-encoder reranking (`synthesis`)
- Auditing drafts for gaps (`reflection`) and compiling citations (`compiler`)

If the backend relied on synchronous HTTP request-response (`POST /api/research` $\to$ wait 120s $\to$ return JSON), the user would face a frozen screen, HTTP timeouts would drop the session, and there would be zero visibility into agent progress.

The **API Layer** acts as the asynchronous bridge between the Next.js / Tauri workbench and the background LangGraph state machine, providing:
1. **Real-time visibility** into node transitions, queries, URLs, and Arize Phoenix trace links.
2. **Typewriter-style token streaming** tagged by graph node, section title, and revision pass.
3. **Live evidence previews & structured citation metadata** for interactive UI popovers.

---

## 2. Multi-Channel Server-Sent Events (SSE) Architecture

### Why Server-Sent Events (SSE) Over WebSockets?
| Criterion | Server-Sent Events (SSE) | WebSockets (`ws://`) |
| :--- | :--- | :--- |
| **Directionality** | **Unidirectional (Server $\to$ Client)** | Bidirectional (Full Duplex) |
| **Transport** | **Standard HTTP/1.1 or HTTP/2** | Custom TCP upgrade handshake |
| **Cancellation** | **Standard HTTP `AbortController` disconnect** | Requires custom control frames |
| **Firewall / Proxy** | **Passes through standard reverse proxies** | Frequently blocked by corporate firewalls |
| **Agent Suitability**| **Optimal:** Client submits one `ResearchRequest`; server streams typed events back. | Overkill: Client does not send mid-flight frames. |

### Multi-Channel Event Multiplexing (`POST /api/research/stream`)
Using `sse_starlette.sse.EventSourceResponse`, `api/routes/research.py` multiplexes **6 typed SSE channels** over a single HTTP stream:

```mermaid
sequenceDiagram
    autonumber
    actor User as Next.js / Tauri Workbench
    participant API as FastAPI Orchestrator (/api/research/stream)
    participant Graph as LangGraph Agent Machine
    
    User->>API: POST /api/research/stream {"topic": "...", "max_iterations": 2}
    Note over API: Opens SSE stream (text/event-stream) + Phoenix root trace span
    
    API-->>User: event: agent_status\ndata: {"node": "start", "phase": "started", "trace_url": "..."}\n\n
    API-->>User: event: agent_status\ndata: {"node": "planner", "phase": "completed", "outline": [...]}\n\n
    API-->>User: event: chunk_preview\ndata: [{"chunk_id": "c8a1f29b4e10", "title": "...", "url": "...", "snippet": "..."}]\n\n
    
    loop Section Synthesis (Node-Tagged Tokens)
        API-->>User: event: token\ndata: {"token": "Under full load...", "node": "synthesis", "section": "...", "iteration": 0, "is_revision": false}\n\n
    end
    
    API-->>User: event: citation_map\ndata: {"1": {"number": "1", "title": "...", "url": "...", "chunk_id": "c8a1f29b4e10", "snippet": "..."}}\n\n
    API-->>User: event: done\ndata: {"session_id": "8f2a1b3c", "wall_clock_seconds": 78.4, "iterations": 1, ...}\n\n
```

### Implemented SSE Event Envelopes (`api/routes/research.py`)

#### 1. `event: agent_status`
Reports graph progression (`phase: "started"` or `"completed"`) for the Live Agent Inspector without altering report text:
```json
{
  "node": "planner",
  "phase": "completed",
  "status": "Node 'planner' completed execution",
  "section": null,
  "section_index": null,
  "total_sections": null,
  "is_revision": null,
  "iteration": 0,
  "max_iterations": 2,
  "search_queries": ["AMD Ryzen 7950X AVX-512 power draw"],
  "scraped_urls": [],
  "outline": ["1. Architecture & TDP Limits", "2. AVX-512 Power Benchmarks"],
  "sections_completed": 0,
  "trace_id": "019a...",
  "trace_url": "http://127.0.0.1:6006/projects/.../traces/019a..."
}
```

#### 2. `event: token`
Carries node-scoped tokens from `AgentLLM.token_callback` (`StreamContext`), or full sanitized section replacements (`phase == "section_sync"` with `"replace": true`):
```json
{
  "token": "Under AVX-512 stress tests, package power peaks at 230W.",
  "node": "synthesis",
  "section": "2. AVX-512 Power Benchmarks",
  "iteration": 0,
  "is_revision": false
}
```

#### 3. `event: chunk_preview`
Emitted as soon as `synthesis_loop` selects the Top-4 reranked chunks for a section, enabling the UI to resolve `[^chunk_id]` badges live before `compiler` finishes:
```json
[
  {
    "chunk_id": "c8a1f29b4e10",
    "title": "Zen 4 Architecture Deep Dive",
    "url": "https://example.com/review",
    "snippet": "Peak package power measured at socket was 230W under Prime95."
  }
]
```

#### 4. `event: citation_map`
Emitted when the `"compiler"` node completes Two-Pass Citation Normalization, mapping string citation numbers (`"1"`, `"2"`, without brackets) to verified source metadata:
```json
{
  "1": {
    "number": "1",
    "title": "Zen 4 Architecture Deep Dive",
    "url": "https://example.com/review",
    "chunk_id": "c8a1f29b4e10",
    "snippet": "Peak package power measured at socket was 230W under Prime95."
  }
}
```

#### 5. `event: done` & `event: error`
- **`done`:** Emitted after `SessionStore.save_session()` persists the dossier, carrying `session_id`, `topic`, `final_report`, `iterations`, `wall_clock_seconds`, `provider`, `model`, `trace_id`, and `trace_url`.
- **`error`:** Emitted if an unhandled exception occurs mid-run, carrying `{"error": "...", "node": current_node}`.

---

## 3. Dual-Engine Local LLM Clients (`api/llm_client.py` & `agent/llm.py`)

DeepSearch-Local provides two clean async LLM abstractions:
1. **`LocalLLMClient` (`api/llm_client.py`):** Standalone reusable async helper for locally hosted **Ollama** (`/api/chat`) and **vLLM / OpenAI-compatible** (`/v1/chat/completions`) endpoints, exposing both `chat_completion()` (normalizing Ollama usage stats to OpenAI schema) and `stream_chat_completion() -> AsyncIterator[str]` (verified in `tests/test_api_llm_client.py`). Defaults to `provider="ollama"`, `model="deepsearch-3b:latest"`, `temperature=0.2`, `stop=["<|im_end|>", "<|endoftext|>"]`.
2. **`AgentLLM` (`agent/llm.py`):** Powers live LangGraph execution (`get_llm()` in `api/routes/research.py`), supporting `"ollama"` (with `/api/show` capability probing and unified `THINKING_LEVEL` control), OpenAI-compatible endpoints (`openrouter`, `openai`, `vllm`, `custom`), and `"anthropic"` (`/v1/messages`), with `StreamContext` (`contextvars`) tagging every streamed token by node and section.

```mermaid
flowchart TD
    Request[ResearchRequest Overrides / .env] --> AgentClient[agent.llm.AgentLLM]
    AgentClient -->|provider='ollama'| OllamaEndpoint["Ollama REST API (http://localhost:11434/api/chat)\nDefault: deepsearch-3b:latest (RTX 3050 6GB)"]
    AgentClient -->|provider='openai' / openrouter / vllm / custom| OpenAIEndpoint["OpenAI-Compatible /v1/chat/completions"]
    AgentClient -->|provider='anthropic'| AnthropicEndpoint["Anthropic Messages API (/v1/messages)"]
```

---

## 4. Asynchronous Concurrency, Disconnect Handling & Service Lifecycle

### Decoupled Producer-Consumer Queue (`api/routes/research.py`)
`stream_research()` decouples LangGraph execution from HTTP socket delivery using an `asyncio.Queue[ServerSentEvent | None]()` paired with a background `asyncio.Task` (`run_agent_pipeline`):

```mermaid
flowchart LR
    LangGraph[LangGraph astream + callbacks] -->|await queue.put| AsyncQueue["asyncio.Queue()"]
    AsyncQueue -->|wait_for timeout=1.0s| SSETransmitter[EventSourceResponse Generator]
    SSETransmitter -->|text/event-stream| Client[Next.js / Tauri Client]
```

- **Disconnect Cancellation:** On every 1-second poll (`asyncio.wait_for(queue.get(), timeout=1.0)`), `event_generator()` checks `await raw_request.is_disconnected()`. If the client aborts or closes the tab, the `finally` block cancels `pipeline_task`, propagating `asyncio.CancelledError` cleanly.
- **Non-Blocking Infrastructure Startup (`api/service_manager.py`):** On FastAPI startup (`lifespan`), `ServiceManager.start_all_background()` asynchronously probes and starts local **Ollama** (`ollama serve`), **Qdrant** (immediately `"online"` in default `QDRANT_MODE=memory`, or via `docker start deepsearch-qdrant` / `docker compose up -d qdrant` when `QDRANT_MODE=server`), and embedded **Arize Phoenix** without blocking `/health` or UI boot, and gracefully terminates session-owned processes on shutdown.
- **Atomic Session Persistence (`api/session_store.py`):** Completed dossiers (excluding transient API keys) are written atomically via `.json.tmp` replacement into `data/sessions/{session_id}.json`.

---

## 5. CORS & Optional Static Web Hosting (`api/main.py`)

Because the Next.js dev server runs on `:3000` (and Tauri serves from custom origins) while FastAPI listens on `:8000`, `create_app()` in `api/main.py` configures CORS from the `CORS_ORIGINS` environment variable (via `resolve_cors_origins()`, defaulting to `["*"]` when unset):

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=resolve_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

When `SERVE_STATIC_WEB=true` and `web/out` exists, `api/main.py` also mounts the compiled static frontend directly at `/` via `StaticFiles(directory=str(static_dir), html=True)`.

---

## 6. Implemented API Module Reference

| Module Path | Status | Responsibility |
| :--- | :--- | :--- |
| `api/main.py` | **Implemented** | FastAPI factory (`create_app`), `lifespan` hook, `CORSMiddleware`, `GET /health` dependency probe, optional `web/out` static mount. |
| `api/routes/research.py` | **Implemented** | `POST /api/research/stream` SSE multiplexer (`agent_status`, `token`, `chunk_preview`, `citation_map`, `done`, `error`) + per-request provider overrides. |
| `api/routes/models.py` | **Implemented** | `GET /api/models` returning default provider/model/thinking level, live local Ollama `/api/tags` + `/api/show` capability discovery, and OpenRouter/OpenAI/Anthropic/Custom presets. |
| `api/routes/sessions.py` | **Implemented** | `GET /api/sessions`, `GET /api/sessions/{session_id}`, and `DELETE /api/sessions/{session_id}` backed by `SessionStore`. |
| `api/routes/services.py` | **Implemented** | `POST /api/services/{service}/start` to manually trigger/retry Ollama, Qdrant, or Phoenix startup. |
| `api/service_manager.py` | **Implemented** | `ServiceManager` managing non-blocking background startup and shutdown of Ollama, Qdrant (`memory` default or `server` Docker), and Phoenix. |
| `api/session_store.py` | **Implemented** | `SessionStore` providing thread-safe atomic JSON persistence under `data/sessions/`. |
| `api/llm_client.py` | **Implemented** | Standalone `LocalLLMClient` async completion & streaming helper for Ollama `/api/chat` and vLLM/OpenAI `/v1/chat/completions`. |

---

## 7. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **Server-Sent Events (SSE)** | Unidirectional HTTP streaming protocol pushing typed events from server to client. | Primary transport (`EventSourceResponse`) streaming tokens, previews, and citations. |
| **Multi-Channel Streaming** | Multiplexing distinct event types (`agent_status`, `token`, `chunk_preview`, `citation_map`, `done`, `error`) over one stream. | Keeps report prose, live pipeline status, and citation metadata cleanly separated. |
| **`StreamContext` (`contextvars`)** | Async-task-scoped metadata binding tokens to their originating node and section. | Tags every token with `node`, `section`, `iteration`, and `is_revision`. |
| **`ServiceManager`** | Non-blocking lifecycle coordinator for local infrastructure dependencies. | Auto-starts Ollama, Qdrant, and Arize Phoenix in the background during FastAPI lifespan. |
| **Atomic File Write** | Writing to a `.tmp` file and calling `replace()` so reads never see partial JSON. | Used by `SessionStore` when saving completed dossiers to `data/sessions/`. |
| **AsyncIterator** | Python protocol allowing `async for` iteration over an asynchronous data stream. | Interface used by `LocalLLMClient.stream_chat_completion()` and SSE generators. |
| **Dual-Engine Client** | Unified API abstraction targeting local Ollama or OpenAI-compatible/vLLM servers. | Implemented in `LocalLLMClient` (`api/llm_client.py`) and `AgentLLM` (`agent/llm.py`). |
| **CORS Preflight** | Preliminary `OPTIONS` HTTP request verifying cross-origin communication permissions. | Configured in `api/main.py` so Next.js (`:3000`) and Tauri WebViews can call `:8000`. |
