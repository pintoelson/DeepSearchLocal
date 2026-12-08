# Product Requirements Document (PRD)

## DeepSearch-Local: Autonomous Deep Research Agent Platform

---

### 1. Executive Summary

**DeepSearch-Local** is an open-source, local-first autonomous deep research platform designed to rival commercial systems such as *Perplexity Pro Search* and *OpenAI Deep Research*.

The platform operates efficiently on consumer-grade hardware (specifically optimized for an **NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM** and 16 GB host RAM). It pairs a parameter-efficient fine-tuned (PEFT / QLoRA) **Small Language Model (SLM, 1.5B–3B parameters)** with a cyclic multi-step **LangGraph** agent, native in-process tool execution with optional Anthropic **Model Context Protocol (MCP)** interoperability, a dynamic **Qdrant Native Hybrid RAG** engine, and a **Next.js** interactive web dashboard.

The engineering core demonstrates a vital industry capability: **A domain-specialized 3B SLM, running with zero recurring cloud inference costs on consumer hardware, can match cloud models on structured JSON tool calling, outline generation, source grounding, and inline citation adherence within a bounded research domain.** Auxiliary embedding and reranking tasks are pinned to the CPU to guarantee that 100% of the GPU's 6 GB VRAM is reserved for the SLM.

---

### 2. Core Technical Architecture

```mermaid
flowchart TD
    User([User Prompt]) --> WebUI[Next.js Web Dashboard]
    WebUI -->|Streaming SSE Events / REST| API[FastAPI Orchestrator]
    
    subgraph Agentic_Control_Plane [LangGraph Cyclic State Machine]
        PlannerNode[1. Planner Node] --> SearchNode[2. Search & Scrape Node]
        SearchNode --> IngestNode[3. Dynamic Ingestion Node]
        IngestNode --> SynthLoop[4. Section-by-Section Synthesis Loop]
        SynthLoop --> GapNode{5. Gap & Reflection Node}
        GapNode -- "Gaps Found (Targeted Sections)" --> SearchNode
        GapNode -- "Complete / Max Loops" --> CompilerNode[6. Report Compiler Node]
    end

    API --> Agentic_Control_Plane
    
    subgraph Tool_Plane ["Tool Layer - Native & MCP Compatible"]
        DDGTool["DuckDuckGo Search + SearXNG Fallback"]
        ScrapeTool["SSRF-Guarded Trafilatura Scraper"]
    end
    SearchNode <-->|In-Process Execution or MCP JSON-RPC| Tool_Plane
    
    subgraph RAG_Plane ["Dynamic Hybrid RAG Engine - CPU Offloaded"]
        QdrantStore[("Qdrant Vector DB: Ephemeral Dense + Sparse")]
        Reranker["Cross-Encoder Reranker: bge-reranker-base on CPU"]
    end
    IngestNode -->|Embed via CPU bge-small & Index| QdrantStore
    SynthLoop <-->|Hybrid Query & Server Fusion| QdrantStore
    QdrantStore <-->|Top-15 to Top-4| Reranker

    subgraph Model_Execution_Plane ["Local Inference - 6GB VRAM Budget"]
        OllamaEngine["Ollama Runtime / llama.cpp - Q4_K_M GGUF"]
        MergedModel["Merged QLoRA 3B SLM - 4096 Context"]
    end
    PlannerNode & SynthLoop & GapNode & CompilerNode <--> OllamaEngine
    MergedModel --> OllamaEngine

    subgraph Observability_Plane ["LLMOps & Tracing"]
        Tracer[("Arize Phoenix Local SQLite Engine")]
    end
    Agentic_Control_Plane -.->|OpenTelemetry / OpenInference| Tracer

    subgraph Evaluation_Plane [Standardized Agent Benchmark Suite]
        AgentHarness[Identical DeepSearch Agent Harness]
        RagasEval[Ragas Evaluation Engine - Cloud LLM Judge + CPU Embeddings]
        DetEval[Deterministic Agent Metrics - Citations, Diversity & Tool Syntax]
    end
    AgentHarness --> RagasEval
    AgentHarness --> DetEval
```

---

### 3. Detailed Component Specifications

#### 3.1. Model Engineering & QLoRA Fine-Tuning Pipeline

* **Base Architecture:** Small Language Model (SLM, 1.5B–3B parameter range, such as `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`).
* **Compute Constraints:** NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MiB VRAM), CUDA 12.x/13.x.
* **Quantization Scheme:** 4-bit NormalFloat (NF4) via `bitsandbytes`, double quantization enabled, compute dtype `torch.bfloat16`.
* **LoRA Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
* **Hyperparameters:**
  * Rank ($r$): 16
  * Alpha ($\alpha$): 32
  * Dropout: 0.05
  * Micro-batch size: 1
  * Gradient accumulation steps: 4
  * Effective batch size: 4
  * Max sequence length: **4,096 tokens** (aligned with inference context length)
  * Optimizer: `paged_adamw_8bit` (CPU/GPU paging to avoid VRAM spikes)
  * Gradient checkpointing: Enabled
  * Target VRAM consumption during training: **4.8 GB to 5.4 GB** (leaving safety margin for system display buffers).
* **Synthetic Data Generation Strategy:**
  * Uses an automated Python generator script via OpenRouter (leveraging frontier models) to synthesize **3,000–5,000 instruction-tuning trajectories** (with 1,000 as a minimal quick-start baseline; estimated one-time generation cost ~\$5 to \$15) across 4 specific tasks:
    1. *Query Decomposition (25%):* Multi-query generation from ambiguous research prompts.
    2. *Tool Calling & Argument Parsing (25%):* Valid JSON schema adherence and error-recovery trajectories.
    3. *Grounded Synthesis (35%):* Fact extraction and inline citation formatting (`[^chunk_id]`).
    4. *Gap Detection & Reflection (15%):* Identifying missing data, formulating targeted follow-up queries, and specifying sections requiring revision.

#### 3.2. Tool Layer: Native Execution & Model Context Protocol (MCP)

* **Execution Model:** Internal LangGraph nodes execute tools **natively in-process** using Python functions for zero-overhead, deterministic execution. A standalone Anthropic MCP JSON-RPC server is also provided to expose the same tools to external clients (e.g., Claude Desktop, Cursor).
* **Search Backend:**
  * Primary: DuckDuckGo search library (`ddgs`) with retry logic, exponential backoff, query sanitization, and junk/relevance filtering.
  * Fallback: Self-hosted SearXNG instance or Tavily API fallback to prevent complete research pipeline stalls upon DDG IP rate limiting.
* **Scraper Engine:**
  * Async HTTP client (`httpx` + `trafilatura` / `BeautifulSoup4`) extracting clean markdown, removing HTML scripts, styles, headers, and navigation menus.
  * **SSRF Protection:** Strict IP validation rejecting private/internal networks (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, and `localhost`) to protect local containers (Qdrant, Ollama, host OS) from malicious redirects.
* **Exposed Tools:**
  * `web_search(query: str, max_results: int = 5) -> List[SearchResult]`
  * `fetch_page_markdown(url: str) -> str`
  *(Note: Draft state management is handled natively within LangGraph state transitions, not via an external tool).*

#### 3.3. Dynamic Hybrid RAG Engine (CPU-Offloaded)

* **Hardware Pinning:** Embedding and Re-Ranking models are strictly pinned to **CPU / ONNX Runtime**, preserving 100% of GPU VRAM for the 3B SLM.
* **Vector Store:** Qdrant (deployed as an isolated Docker container with local volume persistence).
* **Collection Strategy:** Ephemeral per-session collections generated via UUID, indexed on the fly as web pages are scraped, and pruned upon session completion.
* **Dense Embedding Model:** `BAAI/bge-small-en-v1.5` (dense embeddings, 384 dimensions, executed on CPU via `fastembed` or ONNX).
* **Sparse Lexical Search:** Qdrant native sparse vectors with built-in BM25 tokenization.
* **Hybrid Fusion:** Qdrant server-side Prefetch and Reciprocal Rank Fusion (RRF, $k=60$) or Distribution-Based Score Fusion directly within the database engine, eliminating custom in-memory BM25 indexing in Python.
* **Text Chunking:** Deterministic recursive character chunking (512 tokens with 64-token overlap, counting via lazy CPU `AutoTokenizer` with `len // 4` fallback) with heading metadata tagging (avoiding the quadratic sentence-embedding latency of local semantic chunking).
* **Re-Ranking:** Lightweight cross-encoder (`BAAI/bge-reranker-base`) executed on CPU, evaluating the top-15 fused chunks down to the top-4 most semantically and lexically relevant passages.

#### 3.4. Agent Orchestration: LangGraph Cyclic State Machine

* **Framework:** `langgraph` (v0.2+) with `pydantic` v2 state validation and channel reducers.
* **State Schema:**

  ```python
  import operator
  import uuid
  from typing import Annotated, Any
  from pydantic import BaseModel, Field

  class ResearchState(BaseModel):
      session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
      research_topic: str
      outline: list[str] = Field(default_factory=list)
      search_queries: Annotated[list[str], operator.add] = Field(default_factory=list)
      executed_queries: Annotated[list[str], operator.add] = Field(default_factory=list)
      scraped_urls: Annotated[set[str], merge_url_sets] = Field(default_factory=set)
      evidence_chunks: Annotated[list[dict[str, Any]], operator.add] = Field(default_factory=list)
      section_contexts: Annotated[dict[str, list[dict[str, Any]]], merge_section_contexts] = Field(
          default_factory=dict
      )
      raw_documents: list[dict[str, Any]] = Field(default_factory=list)
      sections: dict[str, str] = Field(default_factory=dict)
      sections_to_revise: list[str] = Field(default_factory=list)
      unresolved_gaps: list[str] = Field(default_factory=list)
      iteration_count: int = 0
      max_iterations: int = 2
      final_report: str | None = None
      citation_map: dict[str, dict[str, str]] = Field(default_factory=dict)
      retain_collection: bool = False
  ```

* **Graph Topology:**
  1. `planner_node`: Generates structured multi-section outline and initial search queries.
  2. `search_scrape_node`: Executes unexecuted search queries and scraping tools, deduplicating against `scraped_urls`.
  3. `ingestion_node`: Splits text via recursive Markdown chunking, generates embeddings on CPU, and indexes chunks into the ephemeral Qdrant collection (`session_{timestamp}_{session_id}`).
  4. `synthesis_loop`: Iteratively drafts sections against the outline. For each section, retrieves top-4 reranked hybrid chunks, prompting the SLM to write cited section text using temporary chunk IDs (`[^chunk_id]`).
  5. `reflection_node`: Audits drafts against the outline. If `current_iter < max_iterations` and gaps exist:
     * Identifies missing facts.
     * Sets `sections_to_revise` with specific section names.
     * Increments `iteration_count` (`next_iter`) and appends `follow_up_queries`.
     * Conditional edge `should_continue_research` routes back to `"search_scrape"` if `sections_to_revise` is non-empty and `iteration_count <= max_iterations`.

     Otherwise, routes to `compiler_node`.
  6. `compiler_node`: Consolidates all sections, normalizes temporary citation hashes into sequential numerical markers (`[1]`, `[2]`), generates the unified bibliography with source URLs and titles, populates `final_report` and `citation_map`, and drops the ephemeral collection unless `retain_collection=True`.

#### 3.5. Local Serving & Inference Engine

* **Primary Engine: Ollama / `llama.cpp`:**
  * Merged model weights + LoRA adapter exported to 4-bit (`Q4_K_M`) GGUF via `llama.cpp` / Ollama.
  * Served locally via Ollama with `PARAMETER num_ctx 4096`, `PARAMETER stop "<|im_end|>"`, and `PARAMETER stop "<|endoftext|>"`.
  * Total runtime VRAM consumption: **~2.8 GB to 3.2 GB** (including 4,096-token KV cache), operating well within the 6 GB hardware limit.
* **Secondary / Server Engine (Optional):** vLLM is supported as an optional deployment path strictly for high-VRAM headless environments ($\ge 16$ GB VRAM).
* **API Client:** Runtime LangGraph execution uses [`agent/llm.py`](agent/llm.py) (`AgentLLM`) supporting Ollama, OpenAI-compatible (`/v1/chat/completions`), and Anthropic (`/v1/messages`); [`api/llm_client.py`](api/llm_client.py) (`LocalLLMClient`) provides a standalone OpenAI-normalizing Ollama/vLLM async utility.
* **Streaming Protocol:** Multi-channel Server-Sent Events (SSE) streaming to the Next.js / Tauri workbench (`api/routes/research.py`):
  * `event: token`: Node-tagged generation tokens (`token`, `node`, `section`, `iteration`, `is_revision`, optional `replace`).
  * `event: agent_status`: JSON payloads reporting current node, phase, search queries, URLs scraped, outline, iteration progress, and Phoenix trace deep-link.
  * `event: chunk_preview`: Top-4 reranked chunks per section for live `[^chunk_id]` popover previews before compilation.
  * `event: citation_map`: Structured JSON mapping compiled numerical citations (`"1"`, `"2"`) to source metadata (number, title, URL, `chunk_id`, quoted snippet).
  * `event: done` & `event: error`: Final session summary/persisted dossier metadata or error diagnostics.

#### 3.6. LLM Observability & Tracing (LLMOps)

* **Platform: Arize Phoenix (Embedded Local / Low-RAM Engine):**
  * Embedded local tracing via **Arize Phoenix** (SQLite-backed persistence, minimal ~150 MB memory footprint, served locally on port 6006, zero Docker containers).
  * 100% offline, zero-account local observability designed specifically for consumer laptops (RTX 3050, 16 GB host RAM).
* **Instrumentation:** Automatic LangGraph and tool tracing via OpenTelemetry and OpenInference (`openinference-instrumentation-langchain`).
* **Monitored Telemetry:**
  * Full multi-step DAG trace graphs.
  * Node-level latency breakdown (Planner vs. Search vs. Ingest vs. Synthesis vs. Reflection vs. Compiler).
  * Prompt and completion token counts and generation throughput (tokens/second).
  * Operational cost monitoring ($0.00 for local SLM).
  * 3D UMAP / t-SNE Vector Space projection of indexed RAG chunks.

#### 3.7. Next.js Web Dashboard

* **Framework:** Next.js 14+ (App Router), TypeScript, Tailwind CSS, shadcn/ui.
* **Key Views:**
  * **Research Input View:** Topic input with depth/breadth configuration.
  * **Agent Activity Drawer:** Live visualization of LangGraph state (current node, queries executed, URLs being processed, reflection loop counter).
  * **Document Viewer:** Real-time markdown rendering with KaTeX math and tables.
  * **Interactive Citations:** Numbered citation pills (`[1]`) that trigger interactive popovers displaying source URL, title, and exact quoted snippet (populated dynamically from the SSE `citation_map` stream).
  * **Export Suite:** One-click "Export to Markdown" and "Print/Export to PDF".
  * **Trace Link:** Direct hyperlink to the specific Phoenix execution trace (`http://127.0.0.1:6006/projects/{project_id}/traces/{trace_id}`).

---

### 4. Evaluation & Benchmarking Framework

To validate the research hypothesis without confounding variables, the automated evaluation harness runs all candidate models through the **identical DeepSearch Agent harness** across 25 diverse research topics (`eval/test_dataset.json`):

| Evaluation Target | Model Configuration | Inference Location | Agent Harness |
| :--- | :--- | :--- | :--- |
| **Baseline 1** | Base SLM (Zero-Shot / Instruct) | Local (RTX 3050 - Ollama) | DeepSearch LangGraph Agent |
| **Baseline 2** | Llama 3.3 70B / Frontier Cloud | Cloud (via OpenRouter / RWTH-GPT API) | DeepSearch LangGraph Agent |
| **Our System** | **Fine-Tuned 3B SLM (QLoRA)** | **Local (RTX 3050 - Ollama)** | **DeepSearch LangGraph Agent** |

*(Note: Arize Phoenix in Section 3.6 remains dedicated solely to OpenTelemetry/OpenInference execution tracing and observability; all semantic RAG and report evaluation is standardized on **Ragas** combined with deterministic agent trajectory checks).*

#### 4.1. Ragas-First Evaluation Strategy & Judge Configuration

An external frontier judge model evaluates agent outputs using the **Ragas (Retrieval Augmented Generation Assessment)** framework paired with lightweight deterministic Python checks:
* **Ragas Judge LLM:** Reuses the configured multi-tier cloud judge stack (`RWTH-GPT` OpenAI-compatible primary → `Gemini` fallback → `OpenRouter` fallback) via a custom Ragas LLM adapter.
* **Ragas Embeddings:** Wraps the local CPU-offloaded `BAAI/bge-small-en-v1.5` (`FastEmbed` / ONNX Runtime) pipeline (`CPUEmbeddingPipeline`), requiring zero extra RAM and zero GPU VRAM.
* **Section-Level Ragas Assessment:** Evaluates each drafted section against its accumulated Qdrant chunks in `state.section_contexts` (up to 12 chunks/section, cited chunks prioritized), avoiding cross-section noise and whole-report 6-chunk truncation distortion in `Faithfulness`, `AnswerRelevancy`, and `ContextPrecisionWithoutReference`.
* **Reference-Free Default & Offline Proxies:** `eval/test_dataset.json` contains 25 reference-free topics with `expected_key_aspects`. In live `--ragas` mode, whole-report `faithfulness`, `context_recall`, `context_entity_recall`, `factual_correctness`, and `aspect_critique_score` fields stay `None`; under `--no-ragas` / mock mode, deterministic citation precision and chunk-coverage proxies fill baseline fields.

#### 4.2. Evaluated Metrics Specification

##### A. Section-Level Ragas Metrics (Semantic RAG & Synthesis Quality)
1. **Section Faithfulness ($F \in [0, 1]$):** Decomposes each generated section draft into atomic factual claims and verifies each claim against that section's `section_contexts` passages (detecting hallucinations).
2. **Section Answer Relevancy ($R \in [0, 1]$):** Measures how directly each section draft addresses `{topic}: {section_title}` via reverse-question cosine similarity using CPU `bge-small-en-v1.5` embeddings, penalizing off-topic or evasive output.
3. **Section Context Precision ($CP \in [0, 1]$):** Measures whether truly relevant chunks retrieved from Qdrant and `bge-reranker-base` are ranked at the top of each section's evidence window rather than buried beneath noise.

##### B. Deterministic Agent Trajectory & Systems Metrics
1. **Citation Precision, Unique Citations, Diversity & Chunk Coverage:** Deterministic verification that inline `[^chunk_id]` tags and compiled `[X]` references resolve cleanly to retrieved evidence chunks—penalizing leftover unmatched `[^tag]` orphans—paired with `unique_citations` and `citation_diversity` (`min(unique / 5.0, 1.0)`).
2. **Tool Execution Success Rate & Query Diversity (`--mode tasks`):** Percentage of generated tool calls (`web_search`, `fetch_page_markdown`) conforming 100% to valid JSON schema on the first pass, plus pairwise Jaccard query diversity.
3. **Inference Latency & Total Compute Cost:** End-to-end wall-clock runtime, token throughput ($\text{tok/s}$), and total API compute cost per research report (\$0.00 for local SLM).

---

### 5. Repository File Structure

```text
deepsearch-local/
├── docker-compose.yml              # Orchestrates Qdrant vector database
├── pyproject.toml                  # Python dependencies & uv dependency groups
├── Modelfile                       # Ollama Modelfile for merged deepsearch-3b SLM
├── README.md                       # Architecture diagram, benchmark results, setup guide
├── future_works.md                 # Roadmap for multi-agent evolution
├── .env.example                    # Environment variables (endpoints, fallbacks)
│
├── agent/                          # LangGraph State Machine
│   ├── __init__.py
│   ├── graph.py                    # Cyclic state graph topology & conditional routing
│   ├── state.py                    # Pydantic state definition with Annotated reducers
│   ├── llm.py                      # Unified Ollama / OpenAI-compatible / Anthropic client
│   ├── nodes/                      # Planner, Search, Ingest, Synth (loop), Reflection, Compiler
│   ├── prompts/                    # System prompts & structured tool templates
│   └── agent_jargon_explainer.md   # Deep-dive guide for LangGraph, state & Two-Pass Citations
│
├── telemetry/                      # Arize Phoenix Telemetry & Observability
│   ├── __init__.py
│   ├── manager.py                  # Phoenix app lifecycle & OpenInference instrumentor
│   ├── spans.py                    # Context managers for tool, RAG, rerank & embedding spans
│   └── llmops_jargon_explainer.md  # Deep-dive guide for OpenTelemetry, OpenInference & Phoenix
│
├── mcp_server/                     # Standalone Model Context Protocol Server (External Interop)
│   ├── __init__.py
│   ├── server.py                   # JSON-RPC MCP server
│   ├── tools/                      # DuckDuckGo/SearXNG/Tavily search & SSRF-guarded scraper
│   └── mcp_server_jargon_explainer.md # Deep-dive guide for MCP, SSRF & search resilience
│
├── rag/                            # Dynamic Hybrid RAG Pipeline (CPU Offloaded)
│   ├── __init__.py
│   ├── chunking.py                 # Recursive Markdown chunker with heading breadcrumbs
│   ├── embeddings.py               # CPU FastEmbed dense + sparse BM25 pipeline
│   ├── models.py                   # DocumentChunk & ScoredChunk Pydantic models
│   ├── vector_store.py             # Qdrant client & ephemeral collection manager
│   ├── hybrid_retriever.py         # Native Qdrant dense + sparse search with server-side RRF
│   ├── reranker.py                 # CPU-optimized cross-encoder reranking wrapper
│   └── rag_jargon_explainer.md     # Deep-dive guide for Hybrid RAG, BM25, RRF & FastEmbed
│
├── finetuning/                     # Local QLoRA Pipeline (RTX 3050 6GB)
│   ├── dataset.py                  # ChatML validation & completion-only loss collator
│   ├── generate_synthetic_data.py  # OpenRouter / Gemini / RWTH-GPT trajectory generator
│   ├── train_qlora.py              # 4-bit PEFT / TRL training script (paged AdamW)
│   ├── merge_and_export.py         # Adapter merge, GGUF conversion & Modelfile generator
│   ├── configs/                    # Training arguments & seed topic taxonomy
│   └── finetuning_jargon_explainer.md # Deep-dive guide for LoRA, NF4, QLoRA & GGUF export
│
├── api/                            # FastAPI Server
│   ├── __init__.py
│   ├── main.py                     # Entrypoint, lifespan, /health probe & CORS configuration
│   ├── service_manager.py          # Non-blocking Ollama / Qdrant / Phoenix lifecycle manager
│   ├── session_store.py            # Atomic JSON research session persistence
│   ├── routes/                     # Research SSE stream, models, sessions & services routes
│   ├── llm_client.py               # Dual-engine Ollama / vLLM async client
│   └── api_jargon_explainer.md     # Deep-dive guide for FastAPI, SSE & async concurrency
│
├── eval/                           # Benchmark & Validation Suite
│   ├── run_benchmark.py            # Automated runner across --mode tasks & --mode agent
│   ├── agent_harness.py            # End-to-end LangGraph agent runner capturing section/report contexts
│   ├── test_dataset.json           # 25 cross-domain research benchmark prompts
│   ├── test_dataset_tasks.jsonl    # 20 single-turn capability evaluation items
│   ├── run_retrieval_benchmark.py  # Dense vs Sparse vs Hybrid RRF vs Reranker ablation runner
│   ├── ragas_adapters.py           # Ragas LLM judge & CPU FastEmbed adapters
│   ├── ragas_evaluator.py          # Native Ragas evaluator (section-level & report-level)
│   ├── eval_jargon_explainer.md    # Deep-dive guide for agent benchmarking & LLM-as-a-Judge
│   └── ragas_jargon_explainer.md   # Deep-dive technical & jargon guide for Ragas evaluation
│
├── web/                            # Next.js Frontend Workbench
│   ├── package.json
│   ├── app/                        # Next.js App Router (layout, page)
│   ├── components/workbench/       # TopBar, LeftSidebar, ReportCanvas, CitationPopover, AgentInspector, etc.
│   ├── lib/                        # SSE stream consumer, API client, Remark citation plugin, types
│   └── web_jargon_explainer.md     # Deep-dive guide for Next.js, rAF streaming & AST citations
│
├── src-tauri/                      # Tauri v2 Desktop Application Shell
│   ├── Cargo.toml                  # Rust crate & Tauri v2 plugins (dialog, fs)
│   ├── tauri.conf.json             # Static web/out config & window geometry
│   ├── capabilities/default.json   # Window ACL permissions
│   ├── src/                        # FastAPI sidecar lifecycle & Phoenix trace window IPC
│   └── tauri_jargon_explainer.md   # Deep-dive guide for Tauri v2, sidecars & native IPC
│
└── tests/                          # Pytest unit & integration test suite
```

---

### 6. Implementation Milestones

* **Phase 1: Environment Setup & Tool Plane**
  * Configure Docker Compose for Qdrant vector database.
  * Implement in-process search and scraping tools with SSRF guardrails and DDG backoff.
  * Expose tools through standalone MCP JSON-RPC server for external client compatibility.
* **Phase 2: CPU-Offloaded Dynamic Hybrid RAG**
  * Implement Qdrant ephemeral collection manager with native dense and sparse indexing.
  * Implement CPU-based embedding (`bge-small-en-v1.5`) and cross-encoder re-ranking (`bge-reranker-base`).
* **Phase 3: Synthetic Dataset & QLoRA Fine-Tuning**
  * Generate 3,000–5,000 synthetic trajectories via OpenRouter across query decomposition, tool syntax, synthesis, and reflection.
  * Train 3B SLM with 4-bit QLoRA at 4,096 context length on RTX 3050 using `paged_adamw_8bit`.
  * Merge adapter and export to `Q4_K_M` GGUF; verify inference and KV-cache stability in Ollama.
* **Phase 4: LangGraph Agent Orchestration & Self-Correction**
  * Construct cyclic state graph with section-by-section synthesis loop and targeted reflection.
  * Implement sequential citation normalization and bibliography compilation in `compiler_node`.
  * Wire OpenTelemetry & OpenInference via Arize Phoenix for end-to-end tracing.
* **Phase 5: FastAPI Streaming Backend & Next.js UI**
  * Implement multi-channel SSE streaming (`token`, `agent_status`, `citation_map`) in FastAPI.
  * Build Next.js interface with real-time markdown, live graph drawer, and popover citations.
* **Phase 6: Standardized Benchmarking & Validation**
  * Execute the Ragas-based agent benchmark suite (`eval/run_benchmark.py --mode agent`) comparing Base SLM vs. Cloud 70B vs. Fine-Tuned 3B SLM inside the identical LangGraph agent harness across 25 topics.
  * Evaluate section-level Ragas metrics (faithfulness, response relevancy, reference-free context precision) alongside deterministic citation precision, unique citations, citation diversity, tool syntax validity, latency, and cost.
  * Document findings, generate comparative radar charts/metrics tables, and publish benchmark report in README.
