# Technical Explainer: LLM Observability, Distributed Tracing & Automated Evaluation (LLMOps)

This document breaks down the fundamental concepts, telemetry architectures, OpenTelemetry standards, and design rationale behind **Section 3.6 (LLM Observability & Tracing)** and **Section 4 (LLM-as-a-Judge via `phoenix.evals`)** of DeepSearch-Local.

---

> [!NOTE]
> **Why this document exists:**  
> In traditional software engineering, you rely on plain text logs (`logger.info("Starting task")`), metrics (CPU/RAM graphs), or error stack traces (Sentry).  
> In multi-step autonomous LLM agents, **traditional logging completely breaks down**. When an agent runs for 60–90 seconds, makes 15 LLM calls across 6 graph nodes, searches the web, chunks text, reranks passages, and self-corrects after finding factual gaps, a flat text log file is nearly impossible to debug.  
> This explainer demystifies **LLM Observability, Distributed Tracing, and LLM-as-a-Judge Automated Evaluation** using our chosen lightweight local engine: **Arize Phoenix**.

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
│  │    └─► SPAN 1.1: llm.agenerate (model="qwen2.5-3b-instruct", 2.7s)      │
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
  * **Attributes (Metadata / Tags):** Key-value data attached to the span (e.g., `model="qwen2.5-3b-instruct"`, `tokens.prompt=412`).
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
- `llm.model_name`: e.g., `qwen2.5-3b-instruct`.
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
* **Zero Account / Zero Key Setup:** Anyone who clones the repo runs `python -m api.main`, and Phoenix immediately boots up on `http://localhost:6006`. There are no logins, no organization passwords, and no API keys to configure.
* **Vector Space 3D Visualizer:** Phoenix features a built-in 3D UMAP / t-SNE projector that lets you inspect your Qdrant embeddings visually in the browser.

---

## 5. Token Accounting, Latency Metrics & Operational Cost

### 1. Token Counting & Speed
- **Prompt (Input) Tokens:** The system prompt + outline + retrieved RAG chunks sent into the model.
- **Completion (Output) Tokens:** The tokens generated by the model in response.
- **Generation Speed ($\text{tokens/sec}$):**
  $$\text{Speed} = \frac{\text{Completion Tokens}}{T_{\text{generation}} - \text{TTFT}}$$
  On our local RTX 3050 with 4-bit Qwen2.5-3B, this averages **32–38 tokens/second**. If VRAM is exhausted and Ollama spills KV-cache to system RAM, speed collapses to **2–4 tokens/second**. Phoenix immediately flags this drop.

### 2. Operational Cost
- **Local Model Cost:** Running `qwen2.5-3b-instruct` on local hardware costs **\$0.00** in API fees. Phoenix records actual cost as \$0.00 while tracking exact prompt and completion token counts.

---

## 6. How Instrumentation Works: `openinference-instrumentation-langchain`

Arize Phoenix automatically instruments LangGraph and LangChain pipelines via OpenInference:

```python
import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor

# 1. Launch Phoenix in the background (served at http://localhost:6006)
px.launch_app(port=6006)

# 2. Automatically wrap LangGraph, nodes, and tool calls with OpenTelemetry spans
LangChainInstrumentor().instrument()
```

When `graph.ainvoke()` executes, OpenInference intercepts LangGraph's internal events and streams spans directly into Phoenix's local collector.

### Custom Spans for RAG & In-Process Tools
For non-LangChain operations (like Qdrant server-side RRF prefetch and cross-encoder reranking), we wrap them in custom spans:
```python
from telemetry.spans import rag_retrieval_span, rerank_span

with rag_retrieval_span(query="AMD power consumption", top_k=15):
    candidates = await retriever.retrieve(query, top_k=15)

with rerank_span(query="AMD power consumption", candidate_count=len(candidates)):
    top_chunks = reranker.rerank(query, candidates, top_k=4)
```

---

## 7. LLM-as-a-Judge with `phoenix.evals` (PRD Section 4)

### What is LLM-as-a-Judge?
In software engineering, deterministic functions are tested with `assert output == expected`.  
In deep research, a report is an unstructured 2,000-word text document. You cannot use string equality.  
**LLM-as-a-Judge** uses a capable frontier model (e.g., `gpt-4o-mini` or `claude-3-5-sonnet` via OpenRouter) to evaluate generated reports against strict rubrics.

```mermaid
flowchart TD
    Report["Generated Report (from 3B SLM)"] --> Judge["Judge Model (GPT-4o / Claude 3.5 Sonnet)"]
    Sources["Retrieved Chunks from Qdrant"] --> Judge
    Rubric["Grading Rubric:\n1. Faithfulness / Hallucination\n2. Citation Precision\n3. Outline Coverage"] --> Judge
    
    Judge --> Score["Structured Score: 0.0 to 1.0 + Detailed Explanation"]
    Score --> PhoenixUI["Logged directly to Phoenix Trace UI (port 6006)"]
```

### Why we do NOT need Ragas
Historically, developers used Ragas to compute RAG metrics. However, **`phoenix.evals` provides the exact same evaluators natively**, with significant benefits:
1. **Unified Dashboard:** Scores and explanations attach directly to the execution trace inside Phoenix.
2. **Built-in Reasoning:** The judge explains *why* a passage passed or failed.
3. **No Redundant Dependencies:** Completely eliminates `ragas` and `datasets` from `pyproject.toml`.

### The Core Evaluators in `phoenix.evals`

```python
from phoenix.evals import (
    HALLUCINATION_PROMPT_TEMPLATE,
    QA_PROMPT_TEMPLATE,
    OpenAIModel,
    run_evals,
)

# 1. Connect to trace dataset collected in Phoenix
traces_df = px.Client().get_spans_dataframe()

# 2. Configure judge model via OpenRouter / OpenAI
judge_model = OpenAIModel(
    model="gpt-4o-mini",
    api_key="...",
    base_url="https://openrouter.ai/api/v1",
)

# 3. Execute automated hallucination evaluation
eval_results = run_evals(
    dataframe=traces_df,
    evaluators=[HALLUCINATION_PROMPT_TEMPLATE, QA_PROMPT_TEMPLATE],
    provide_explanation=True,
    model=judge_model,
)

# 4. Attach scores directly back into the Phoenix dashboard
px.Client().log_evaluations(eval_results)
```

### Why our Local 3B Model Cannot Be Its Own Judge
* **Self-Preference Bias:** Small models systematically rate their own outputs as high quality, even when factual errors exist.
* **Reasoning Ceiling:** Fact-checking a 2,000-word draft against 15 disparate technical chunks requires cross-document reasoning that 3B parameter models cannot perform reliably.
* **Golden Rule of Evaluation:** The judge must always be significantly smarter and larger than the model being evaluated.

---

## 8. Direct Trace Deep-Linking (UI Integration)

A core requirement of PRD Section 3.7 is that the user in the Next.js web dashboard can click a button: **"View Trace"** to inspect the live execution graph:

```mermaid
sequenceDiagram
    autonumber
    participant UI as Next.js Dashboard
    participant API as FastAPI Orchestrator
    participant Agent as LangGraph Cyclic Machine
    participant Phoenix as Arize Phoenix (Port 6006)

    UI->>API: POST /api/research { topic: "Quantum Computing" }
    API->>Phoenix: Start Trace Session(session_id="a8f3b9c1")
    Phoenix-->>API: trace_id = "tr_01J9...", trace_url = "http://localhost:6006/traces/tr_01J9..."
    
    API-->>UI: SSE Event: agent_status { trace_url: "http://localhost:6006/traces/tr_01J9...", node: "planner" }
    Note over UI: Dashboard displays clickable "View Execution Trace ↗" badge

    API->>Agent: ainvoke(state)
    Agent->>Phoenix: Emits spans, tokens, tool inputs, latency in background
    API-->>UI: SSE Events: tokens, citations, completion
```

---

## 9. Quick Jargon Reference

| Term | Plain English Meaning | Location in DeepSearch-Local |
| :--- | :--- | :--- |
| **Trace** | The complete recorded journey of one research session from user prompt to final report. | Generated in `api/routes/research.py`. |
| **Span** | A single timed chapter within a trace (e.g. planner node, vector search, or LLM call). | Handled by `openinference` and `telemetry/spans.py`. |
| **Arize Phoenix** | Lightweight AI observability engine running in Python on port 6006 with local SQLite storage. | Managed by `telemetry/manager.py`. |
| **`phoenix.evals`** | Built-in evaluation framework using an LLM judge to grade hallucination and relevance. | Located in `eval/phoenix_evaluator.py`. |
| **OpenInference** | The open industry standard for naming LLM attributes (prompts, completions, tokens) in OTel. | Implemented via `openinference-instrumentation-langchain`. |
| **LLM-as-a-Judge** | Using a frontier model (e.g. GPT-4o-mini) to automatically grade report quality against sources. | Executed during Phase 6 benchmarking. |
| **Fail-Open** | Designing telemetry so that if Phoenix is stopped, agent research continues at 100% speed. | Implemented in `TelemetryManager` exception handlers. |
