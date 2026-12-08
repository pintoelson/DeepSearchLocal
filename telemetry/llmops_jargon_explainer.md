# Technical Explainer: LLM Observability & Distributed Tracing (LLMOps)

This document breaks down the fundamental concepts, telemetry architectures, OpenTelemetry standards, and design rationale behind **Section 3.6 (LLM Observability & Tracing)** of DeepSearch-Local.

---

> [!NOTE]
> **Why this document exists:**  
> In traditional software engineering, you rely on plain text logs (`logger.info("Starting task")`), metrics (CPU/RAM graphs), or error stack traces (Sentry).  
> In multi-step autonomous LLM agents, **traditional logging completely breaks down**. When an agent runs for 60–180 seconds, makes 15+ LLM calls across 6 graph nodes, searches the web, chunks text, reranks passages, and self-corrects after finding factual gaps, a flat text log file is nearly impossible to debug.  
> This explainer demystifies **LLM Observability and Distributed Tracing** using our chosen lightweight local engine: **Arize Phoenix**. (For automated RAG & synthesis evaluation using Ragas, see [ragas_jargon_explainer.md](file:///home/elson/Files/DeepSearchLocal/eval/ragas_jargon_explainer.md).)

---

## 1. The Core Problem: Why Traditional Logging Fails for Agents

In a standard web app (e.g., an e-commerce checkout), execution is mostly deterministic:
`Request -> Validate -> Database Query -> Response`. If something fails, an exception is thrown with a clean stack trace pointing to a file and line number.

In an autonomous multi-step agent like **DeepSearch-Local**, execution is **probabilistic, stateful, and non-linear**:

```
User Query: "Evaluate AMD Ryzen 7000 vs Intel 13th Gen power efficiency"
   │
   ├─► Planner Node (SLM generates 5 outline sections + 4 search queries)
   │     └─► [Did the SLM output valid JSON? Which prompt variation was used?]
   │
   ├─► Search & Scrape Node (Runs DuckDuckGo + Trafilatura)
   │     └─► [Which URLs succeeded? Which were blocked? How long did scraping take?]
   │
   ├─► Ingestion Node (Recursive chunking + CPU embeddings)
   │     └─► [How many chunks were created? What was embedding latency?]
   │
   ├─► Synthesis Loop (Iterates over 5 sections)
   │     ├─► Section 1: Qdrant Hybrid Search -> Cross-Encoder Rerank -> SLM Draft
   │     ├─► Section 2: Qdrant Hybrid Search -> Cross-Encoder Rerank -> SLM Draft
   │     └─► ...
   │
   ├─► Reflection Node (Audits drafts against outline)
   │     └─► [Did the SLM detect missing data? Did it trigger a loop?]
   │
   └─► Self-Correction Cycle (Routes back to Search & Synthesis)
```

### The Three Silent Failure Modes of Agents
Without dedicated observability, you encounter:
1. **The "Garbage In, Garbage Out" Needle in a Haystack:** The final compiled report contains hallucinated battery life numbers. Which of the 15 LLM calls introduced the error? Did the search tool return an outdated article? Did the reranker drop the correct chunk? Did the synthesis prompt hallucinate?
2. **Hidden Latency Bottlenecks:** A research run took 75 seconds. Where was that time spent? Was Ollama generating slowly (e.g. 10 tokens/sec due to VRAM pressure)? Was DuckDuckGo rate-limiting and backing off? Was the CPU cross-encoder overloaded?
3. **Evaluation Blindness:** How do you reliably grade whether the final 2,000-word report is grounded in factual evidence without manually reading every single source article yourself?

---

## 2. The Core Mental Model: Traces, Spans, and the Trace DAG

Distributed tracing was invented by Google (the *Dapper* paper) to track microservices. LLMOps adopts these exact concepts to track LLM agent execution.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ TRACE: Entire Research Session (session_id = "a8f3b9c1", Total: 62.4s)      │
│                                                                             │
│  ├─► SPAN 1: planner_node (2.8s)                                            │
│  │    └─► SPAN 1.1: llm.agenerate (model="deepsearch-3b:latest", 2.7s)      │
│  │          [Input: prompt, Output: JSON outline, Tokens: 420 prompt / 310 out]
│  │                                                                          │
│  ├─► SPAN 2: search_scrape_node (8.5s)                                      │
│  │    ├─► SPAN 2.1: web_search (tool="ddg", queries=3, 2.1s)                │
│  │    └─► SPAN 2.2: scrape_pages (urls=4, 6.4s)                            │
│  │                                                                          │
│  ├─► SPAN 3: ingestion_node (3.2s)                                          │
│  │    ├─► SPAN 3.1: chunking (chunks=48, 0.1s)                              │
│  │    └─► SPAN 3.2: cpu_embeddings_and_upsert (model="bge-small", 3.1s)    │
│  │                                                                          │
│  ├─► SPAN 4: synthesis_loop (38.1s)                                         │
│  │    ├─► SPAN 4.1: section_synthesis (section="Architecture", 7.2s)        │
│  │    │     ├─► SPAN 4.1.1: hybrid_retrieval (qdrant_rrf, 0.08s)            │
│  │    │     ├─► SPAN 4.1.2: reranker (bge-reranker-base, top_4, 0.12s)      │
│  │    │     └─► SPAN 4.1.3: llm.agenerate (draft_section, 6.9s)             │
│  │    └─► ... (Sections 2 through 5)                                        │
│  │                                                                          │
│  ├─► SPAN 5: reflection_node (3.4s)                                         │
│  │    └─► SPAN 5.1: llm.agenerate (audit_drafts, 3.3s)                      │
│  │                                                                          │
│  └─► SPAN 6: compiler_node (0.4s)                                           │
│       ├─► SPAN 6.1: citation_normalization (pass_2_regex, 0.05s)            │
│       └─► SPAN 6.2: drop_ephemeral_collection (qdrant_cleanup, 0.35s)       │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Definitions:
* **Trace:** The complete story of a single end-to-end user operation. In DeepSearch-Local, one user prompt initiating research creates exactly **one Trace** with a unique `trace_id`.
* **Span:** A single timed block of work inside a trace. Every span has:
  * A **Name** (e.g., `planner_node`, `hybrid_search`, `llm_generate`).
  * A **Start Time** and **End Time** (from which exact latency is derived).
  * A **Parent Span ID**: Spans nest inside parent spans, forming a tree / Directed Acyclic Graph (DAG).
  * **Attributes (Metadata / Tags):** Key-value data attached to the span (e.g., `model="deepsearch-3b:latest"`, `tokens.prompt=412`).
  * **Status:** `OK` or `ERROR` (with error messages if a step crashed).

---

## 3. What is OpenTelemetry (OTel) and OpenInference?

### OpenTelemetry (OTel)
**OpenTelemetry** is the vendor-neutral, open-source CNCF standard for traces, metrics, and logs. It prevents vendor lock-in by standardizing how tracing data is formatted and transmitted.

### OpenInference (The AI Extension to OTel)
Standard OTel was built for microservices and database queries (`http.status_code`, `db.statement`). It has no concept of prompts, tokens, or temperatures.  
**OpenInference** (created by the Arize team) is a set of open semantic conventions extending OTel for AI and LLMs:
- `llm.input_messages`: Standard JSON format for chat history.
- `llm.output_messages`: Standard JSON format for assistant completions.
- `llm.model_name`: e.g., `deepsearch-3b:latest` or `qwen3.5:4b`.
- `llm.token_count.prompt`: Input token count.
- `llm.token_count.completion`: Output token count.
- `tool.name` and `tool.parameters`: Structured tool call execution data.

---

## 4. Why Arize Phoenix is the Ideal Engine for DeepSearch-Local

DeepSearch-Local operates under a strict consumer hardware budget: an **NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB VRAM** and 16 GB host RAM.

```
+-------------------------------------------------------------------+
| Total Host System RAM: 16 GB                                      |
+-------------------------------------------------------------------+
| [OS & Background System Services]                    ~ 4.0 GB     |
| [IDE / Code Editor & Web Browser]                    ~ 3.0 GB     |
| [Ollama Inference CPU Overhead]                      ~ 2.0 GB     |
| [FastAPI Backend & Next.js Frontend]                 ~ 0.5 GB     |
| [Qdrant Vector Database Container]                   ~ 0.2 GB     |
+-------------------------------------------------------------------+
| RAM USED BY SYSTEM & DEEPSEARCH-LOCAL:               ~ 9.7 GB     |
| REMAINING FREE RAM BUDGET:                           ~ 6.3 GB     |
+-------------------------------------------------------------------+
```

### The Architectural Advantage of Phoenix
* **Zero Additional Docker Containers:** Unlike enterprise systems like Langfuse (which require a PostgreSQL container + a Node.js web server container consuming ~1.5 GB of RAM), **Arize Phoenix runs as a lightweight, embedded Python process** (`pip install arize-phoenix`).
* **Ultra-Low Memory Footprint:** Phoenix uses only **~100–150 MB of RAM**, storing traces in a local SQLite file (`./data/phoenix.db`).
* **Zero Account / Zero Key Setup:** When FastAPI boots (`ServiceManager.start_all_background()` -> `TelemetryManager.start()`), Phoenix launches in-thread on `http://127.0.0.1:6006` (or attaches to an already-running local Phoenix server). There are no logins, organization passwords, or API keys to configure.
* **Vector Space 3D Visualizer:** Phoenix features a built-in 3D UMAP / t-SNE projector powered by `embedding_span` + `record_embedding_batch` in `rag/vector_store.py`, letting you inspect indexed Qdrant chunk embeddings visually in the browser.

---

## 5. Token Accounting, Latency Metrics & Operational Cost

### 1. Token Counting & Speed
- **Prompt (Input) Tokens:** The system prompt + outline + retrieved RAG chunks sent into the model.
- **Completion (Output) Tokens:** The tokens generated by the model in response.
- **Generation Speed ($\text{tokens/sec}$):**
  $$\text{Speed} = \frac{\text{Completion Tokens}}{T_{\text{generation}} - \text{TTFT}}$$
  On our local RTX 3050 with 4-bit `deepsearch-3b:latest` (`qwen2.5:3b` base; `qwen3.5:4b` is also supported with `think: false`), this averages **32–38 tokens/second**. If VRAM is exhausted and Ollama spills KV-cache to system RAM, speed collapses to **2–4 tokens/second**. Phoenix immediately flags this drop.

### 2. Operational Cost
- **Local Model Cost:** Running `deepsearch-3b:latest` on local hardware costs **\$0.00** in API fees. Phoenix records actual cost as \$0.00 while tracking exact prompt and completion token counts.

---

## 6. How Instrumentation Works (`telemetry/manager.py` & `telemetry/spans.py`)

`TelemetryManager` (`telemetry/manager.py`) manages the embedded Phoenix server and configures an **isolated** OpenTelemetry `TracerProvider` (`set_global_tracer_provider=False` so FastAPI `/health` polling never spams Phoenix traces):

```python
import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register as register_phoenix_tracer

# 1. Launch Phoenix in a background thread (unless an external Phoenix server is already listening)
session = px.launch_app(host="127.0.0.1", run_in_thread=True, use_temp_dir=False)

# 2. Register isolated TracerProvider exporting batches to http://127.0.0.1:6006/v1/traces
tracer_provider = register_phoenix_tracer(
    project_name="deepsearch-local",
    endpoint="http://127.0.0.1:6006/v1/traces",
    batch=True,
    set_global_tracer_provider=False,
)

# 3. Instrument LangGraph nodes against the isolated TracerProvider
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
```

In `api/routes/research.py`, each run opens a root `CHAIN` span via `with telemetry.research_trace_span(session_id=..., topic=...):`, which binds the real OpenTelemetry `trace_id` to the session's Phoenix deep-link URL and calls `force_flush()` on exit.

### Custom Spans for Tools, RAG & Embeddings (`telemetry/spans.py`)
For non-LangChain operations (tool dispatch, Qdrant hybrid RRF, cross-encoder reranking, and FastEmbed vectors), `telemetry/spans.py` provides fail-open context managers:
```python
from telemetry.spans import embedding_span, rag_retrieval_span, record_embedding_batch, rerank_span, tool_span

with tool_span("web_search", {"query": query, "max_results": 4}):
    results = await web_search(query=query, max_results=4)

with embedding_span(model_name="BAAI/bge-small-en-v1.5", attributes={"session_id": session_id}) as span:
    vectors = pipeline.embed_chunks_dense(texts)
    record_embedding_batch(span, texts, vectors)

with rag_retrieval_span(query=query, top_k=15, attributes={"session_id": session_id}):
    candidates = retriever.retrieve(session_id=session_id, query=query, top_k=15)

with rerank_span(query=query, candidate_count=len(candidates), top_k=4):
    top_chunks = reranker.rerank(query=query, candidates=candidates, top_n=4)
```

---

## 7. Tracing vs. Automated Evaluation (Phoenix + Ragas Separation)

Early architecture drafts considered `phoenix.evals` for LLM-as-a-Judge scoring, but DeepSearch-Local cleanly separates **observability** from **evaluation**:
- **Arize Phoenix (`telemetry/`):** Dedicated strictly to OpenTelemetry/OpenInference execution tracing, span latency profiling, 3D embedding visualization, and fail-open local debugging on port `6006`.
- **Ragas (`eval/ragas_evaluator.py`):** Standardized evaluation engine (in `[dependency-groups] eval` in `pyproject.toml`) computing section-level and report-level Faithfulness, Answer Relevancy, Context Precision, Context Recall, Context Entity Recall, Factual Correctness, and Domain-Specific Rubrics.

```mermaid
flowchart TD
    Agent[LangGraph Research Run] -.->|OpenInference Spans| Phoenix["Arize Phoenix (:6006)\nTracing, Latency, Embeddings"]
    Agent -->|Captured Reports & Section Contexts| Ragas["Ragas Suite (eval/ragas_evaluator.py)\nFaithfulness, Relevancy, Context Precision"]
```

Why keep our local 3B model out of the Judge role?
* **Self-Preference Bias:** Small models systematically rate their own outputs as high quality, even when factual errors exist.
* **Reasoning Ceiling:** Fact-checking a multi-section draft against retrieved chunks requires cross-document reasoning handled by cloud Judge LLMs (`RWTH-GPT` $\to$ `Gemini` $\to$ `OpenRouter` in `eval/ragas_adapters.py`). See [ragas_jargon_explainer.md](file:///home/elson/Files/DeepSearchLocal/eval/ragas_jargon_explainer.md) for full details.

---

## 8. Direct Trace Deep-Linking (UI Integration)

A core requirement of PRD Section 3.7 is that the user in the Next.js / Tauri workbench can click **"View Execution Trace"** to inspect the live trace graph. `TelemetryManager.get_trace_url()` resolves the Relay global `project_id` so the URL lands directly on the trace inside the `deepsearch-local` project:

```mermaid
sequenceDiagram
    autonumber
    participant UI as Next.js / Tauri Workbench
    participant API as FastAPI Orchestrator
    participant Agent as LangGraph Cyclic Machine
    participant Phoenix as Arize Phoenix (Port 6006)

    UI->>API: POST /api/research/stream { topic: "Quantum Computing" }
    API->>Phoenix: research_trace_span(session_id="a8f3b9c1", topic=...)
    Phoenix-->>API: trace_id = "019a...", trace_url = "http://127.0.0.1:6006/projects/{project_id}/traces/019a..."
    
    API-->>UI: SSE Event: agent_status { trace_id: "019a...", trace_url: "...", node: "start" }
    Note over UI: TopBar enables clickable Phoenix Trace link (or Tauri open_phoenix_window)

    API->>Agent: graph.astream(initial_state)
    Agent->>Phoenix: Emits LangChain + custom tool/RAG/embedding spans
    API-->>UI: SSE Events: token, chunk_preview, citation_map, done
```

---

## 9. Quick Jargon Reference

| Term | Plain English Meaning | Location in DeepSearch-Local |
| :--- | :--- | :--- |
| **Trace** | The complete recorded journey of one research session from user prompt to final report. | Created via `research_trace_span()` in `api/routes/research.py`. |
| **Span** | A single timed block within a trace (tool call, embedding, hybrid search, rerank, or LLM call). | Handled by `openinference` and `telemetry/spans.py`. |
| **Arize Phoenix** | Lightweight AI observability engine running in Python on port 6006 with local SQLite storage. | Managed by `TelemetryManager` (`telemetry/manager.py`). |
| **Isolated `TracerProvider`** | Dedicated OTel provider (`set_global_tracer_provider=False`) scoping tracing away from `/health` polls. | Configured via `register_phoenix_tracer` in `telemetry/manager.py`. |
| **Ragas** | Standardized RAG & synthesis evaluation framework (replacing `phoenix.evals`). | Located in `eval/ragas_evaluator.py`. |
| **OpenInference** | Open industry standard for naming AI/LLM span attributes (`CHAIN`, `TOOL`, `RETRIEVER`, `RERANKER`, `EMBEDDING`). | Implemented via `openinference-instrumentation-langchain` and `telemetry/spans.py`. |
| **Fail-Open** | Designing telemetry so that if Phoenix is disabled or stopped, agent research continues unaffected. | Implemented in `TelemetryManager` and `telemetry/spans.py`. |
