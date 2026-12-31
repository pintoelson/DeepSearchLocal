# Technical Explainer: LangGraph Cyclic State Machine, Self-Correction & Two-Pass Citations

This document breaks down the fundamental concepts, graph execution algorithms, state management patterns, and design rationale behind **Section 3.4 (Agent Orchestration: LangGraph Cyclic State Machine)** of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Fully Implemented - Phase 4 (PRD Section 3.4)**  
> The LangGraph cyclic state machine control plane, Pydantic state schema with channel reducers, 6 discrete graph nodes, prompt templates, unified LLM client interface, and Two-Pass Citation Resolution are implemented and verified via automated test suites.

---

## 1. The Core Architectural Challenge: Cyclic Self-Correction on Bounded Contexts

Linear Retrieval-Augmented Generation (RAG) pipelines follow a simple Directed Acyclic Graph (DAG):
`Prompt -> Query -> Search -> Retrieve -> Generate Answer`.

In open-ended deep research, linear pipelines suffer from two catastrophic failure modes:
1. **Premature Convergence & Evidence Blind Spots:** A user prompt like *"Compare AMD Ryzen 7000 and Intel 13th Gen power consumption under AVX-512"* requires multi-perspective investigation (architectural differences, idle draw, peak AVX-512 load, socket limits). A single search query will only surface superficial marketing overviews, missing technical data sheets.
2. **Context Window Blowout on 3B SLMs:** Large commercial agents (e.g. OpenAI Deep Research) dump dozens of scraped web pages directly into massive 128k–1M context windows. DeepSearch-Local operates a **3B SLM bounded to a 4,096-token context window**. Dumping raw scraped articles into the prompt causes instant attention degradation ("lost in the middle") and context truncation.

To solve this, DeepSearch-Local utilizes a **cyclic state graph** that decomposes the topic, synthesizes section-by-section using localized top-4 hybrid chunks, audits drafts for factual gaps, and re-triggers targeted search loops before final report compilation.

---

## 2. LangGraph Architecture & The Pregel Execution Model

DeepSearch-Local builds its control plane on **LangGraph (v0.2+)**, a library for building stateful, multi-actor applications with LLMs.

### The Pregel Algorithm
LangGraph executes agent state graphs using the **Pregel Bulk Synchronous Parallel (BSP)** computational model:
- Computation proceeds in discrete **supersteps**.
- In each superstep, active nodes execute concurrently or sequentially according to graph topology.
- Nodes take the current immutable **State snapshot** as input and return **State updates**.
- State channels update atomically between supersteps using designated **channel reducers**.
- Graph routing is controlled via deterministic or **conditional edges** evaluating state conditions.

```mermaid
flowchart TD
    subgraph Superstep_1 [Superstep 1: Planning]
        S0[(State t=0)] --> NodePlanner["planner_node\n(Outline & Queries)"]
        NodePlanner --> U1["State Update: {outline, search_queries}"]
    end
    
    subgraph Superstep_2 [Superstep 2: Discovery & Ingest]
        U1 --> S1[(State t=1)]
        S1 --> NodeSearch["search_scrape_node\n(In-Process Tools)"]
        NodeSearch --> NodeIngest["ingestion_node\n(Qdrant Indexing)"]
        NodeIngest --> U2["State Update: {scraped_urls, evidence_chunks}"]
    end
    
    subgraph Superstep_3 [Superstep 3: Synthesis & Audit]
        U2 --> S2[(State t=2)]
        S2 --> NodeSynth["synthesis_loop\n(Section Drafting)"]
        NodeSynth --> NodeGap{"reflection_node\n(Gap Audit)"}
        NodeGap -- "has_revisions & iter <= max" --> NodeSearch
        NodeGap -- "Clean or iter >= max" --> NodeComp["compiler_node\n(Two-Pass Citations)"]
    end
```

---

## 3. Pydantic State Schema & Channel Reducers

In LangGraph, state is defined as a strongly-typed Pydantic model (`ResearchState` in `agent/state.py`) where fields specify how updates from different nodes are merged.

### The `ResearchState` Schema (`agent/state.py`)
```python
import operator
import uuid
from typing import Annotated, Any
from pydantic import BaseModel, Field

def merge_url_sets(existing: set[str], update: set[str]) -> set[str]:
    """Channel reducer for merging scraped URL sets without inspect.signature issues."""
    return existing.union(update)

def merge_section_contexts(
    existing: dict[str, list[dict[str, Any]]],
    update: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Channel reducer merging per-section retrieved chunks across revision iterations."""
    ...

class ResearchState(BaseModel):
    """Pydantic state machine schema for multi-step cyclic deep research."""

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

### What is a Channel Reducer?
By default, if a node returns `{"search_queries": ["query3"]}`, LangGraph would overwrite the entire list, erasing previous queries.
- `Annotated[list[str], operator.add]`: Defines an append reducer. Used on `search_queries`, `executed_queries` (tracking which queries already ran so planner/follow-up queries are neither dropped nor repeated), and `evidence_chunks` (accumulating the permanent citational registry).
- `Annotated[set[str], merge_url_sets]`: Merges newly visited URLs into the existing set, guaranteeing $O(1)$ duplicate lookup and avoiding redundant network downloads.
- `Annotated[dict[str, list[dict[str, Any]]], merge_section_contexts]`: Merges per-section Top-4 chunks across revision iterations (newest chunks first, deduplicated by `chunk_id` or content prefix) so post-hoc Ragas evaluation sees the exact evidence each section relied on.

---

## 4. Six-Node Graph Topology & Control Flow

The agentic state machine (`build_research_graph()` in `agent/graph.py`) registers 6 discrete graph nodes (`"planner"`, `"search_scrape"`, `"ingestion"`, `"synthesis"`, `"reflection"`, `"compiler"`) interconnected by conditional routing edges:

```mermaid
flowchart TD
    UserBrief([User Research Prompt]) --> PlannerNode["1. planner (planner_node)\nOutline & Queries"]
    
    PlannerNode --> SearchNode["2. search_scrape (search_scrape_node)\nIn-Process Execution"]
    SearchNode --> IngestNode["3. ingestion (ingestion_node)\nChunk & Ephemeral Index"]
    IngestNode --> SynthLoop["4. synthesis (synthesis_loop)\nSection RAG + Top-4 Rerank"]
    
    SynthLoop --> GapNode{"5. reflection (reflection_node)\nGap & Audit"}
    
    GapNode -- "sections_to_revise & iter <= max" --> SearchNode
    GapNode -- "No Revisions OR iter >= max" --> CompilerNode["6. compiler (compiler_node)\nTwo-Pass Citation & Cleanup"]
    
    CompilerNode --> FinalReport([Final Verified Report])
```

### Detailed Node Specifications

#### 1. `planner_node` — graph node `"planner"` (`agent/nodes/planner.py`)
- **Responsibility:** Decomposes the initial user topic into a structured outline (4–6 numbered sections) and generates an initial pool of 3–5 orthogonal search queries.
- **Model Role:** Uses `BaseAgentLLM` (`AgentLLM` with `PLANNER_SYSTEM_PROMPT`) parsed via `StructuredOutputParser.extract_json()`.
- **Output:** Returns updates for `outline` and `search_queries`. Raises `ValueError` if parsed JSON lacks a non-empty `outline` or `search_queries` list.

#### 2. `search_scrape_node` — graph node `"search_scrape"` (`agent/nodes/search.py`)
- **Responsibility:** Selects unexecuted queries in FIFO order (tracking `executed_queries`), executes in-process `web_search()`, filters junk domains and deduplicates against `state.scraped_urls`, balances candidates round-robin, and fetches novel pages via `fetch_page_markdown()` with strict SSRF protection and post-scrape relevance validation (`_is_scraped_content_relevant`).
- **Execution:** Pure Python in-process tool dispatch ($0\text{ ms}$ IPC), instrumented via `tool_span`.
- **Output:** Returns newly `scraped_urls`, `raw_documents`, and `executed_queries`.

#### 3. `ingestion_node` — graph node `"ingestion"` (`agent/nodes/ingest.py`)
- **Responsibility:** Ingests cleaned Markdown text, splits text into 512-token chunks with 64-token overlap using `RecursiveMarkdownChunker`, generates dense embeddings (`bge-small-en-v1.5`) and sparse BM25 indices on CPU, and indexes chunks into the ephemeral Qdrant collection (`session_{timestamp}_{session_id}`).
- **Hardware Isolation:** Pinned strictly to CPU threads; zero CUDA VRAM touched.
- **Output:** Populates Qdrant, returns serialized `evidence_chunks`, and resets `raw_documents: []`.

#### 4. `synthesis_loop` — graph node `"synthesis"` (`agent/nodes/synth.py`)
- **Responsibility:** Iterates section-by-section through `outline`. For each section:
  1. Queries Qdrant for top-15 candidates using server-side Prefetch + RRF.
  2. Reranks candidates down to top-4 using `bge-reranker-base` on CPU and drops low-relevance chunks below `min_rerank_score` (`0.15`).
  3. Checks `_find_uncovered_section_terms()` and injects `<evidence_coverage_warning>` if key section terms are missing from retrieved chunks (or emits a deterministic insufficient-evidence notice if zero chunks pass the relevance gate).
  4. Prompts the SLM with **only the section outline and the filtered top-4 chunks**, keeping prompts comfortably inside the 4,096 context window, and streams `evidence` / `section_sync` progress events.
  5. Drafts with temporary citation tags `[^chunk_id]`, strips any leaked prompt scaffolding via `sanitize_synthesized_section()`, and in revision loops (`iteration_count > 0`) selectively revises only `sections_to_revise` using `SYNTH_REVISION_SYSTEM_PROMPT`.
- **Output:** Updates `sections`, merges `section_contexts`, clears `sections_to_revise`, and emits deduplicated `evidence_chunks`.

#### 5. `reflection_node` — graph node `"reflection"` (`agent/nodes/reflect.py`)
- **Responsibility:** Audits drafted sections against the original research outline (batched via `partition_sections_for_reflection`, dynamically sizing budgets between `8,000` and `40,000` chars via `compute_reflect_batch_chars` for Ollama `num_ctx`, or `40,000` chars for cloud providers).
  - If `current_iter >= max_iterations`: skips the LLM audit and clears `sections_to_revise: []`.
  - Otherwise: checks whether required sub-questions lack factual support or contain conflicting figures, populates `sections_to_revise`, `unresolved_gaps`, and `search_queries` (follow-ups), and increments `iteration_count` to `next_iter`.
- **Conditional Routing (`should_continue_research` in `agent/graph.py`):**
  - If `len(state.sections_to_revise) > 0` and `state.iteration_count <= state.max_iterations`: routes back to `"search_scrape"`.
  - Otherwise: routes to `"compiler"`.

#### 6. `compiler_node` — graph node `"compiler"` (`agent/nodes/compile.py`)
- **Responsibility:** Consolidates all drafted sections into a single publication-ready Markdown report.
  - Runs `sanitize_synthesized_section()`, **Two-Pass Citation Normalization** (see Section 5), `ADJACENT_DUP_CITATION_PATTERN` collapse (`[1][1]` $\to$ `[1]`), and `normalize_inline_latex_spacing()`.
  - Logs warnings and preserves unverified/hallucinated orphan `[^tag]` markers verbatim so downstream evaluation (`RagasEvaluator`) surfaces `unmatched_citations`.
  - Generates the unified sequential Bibliography (`## References`).
  - Populates `final_report` and `citation_map` (keyed by `"1"`, `"2"`, ...).
  - Drops the ephemeral Qdrant collection unless `retain_collection` is set.
- **Output:** Returns `final_report` and `citation_map`.

---

## 5. The Two-Pass Citation Resolution Architecture

A critical vulnerability in small language models is **citation hallucination**. When asked to output sequential numbers (`[1]`, `[2]`, `[3]`) while drafting text across multiple sections, SLMs frequently lose count, duplicate numbers, or cite non-existent sources.

DeepSearch-Local introduces a **Two-Pass Citation Resolution Architecture**:

```
Pass 1: Probabilistic Section Drafting (SLM)
Passage: "AMD Ryzen 7950X consumes 230W under full AVX-512 workload [^c8a1f29b4e10]."
         (Uses deterministic 12-character SHA-256 chunk_id directly from prompt context;
          compiler.py also indexes the 8-character prefix in case the model truncates)

Pass 2: Deterministic Citation Normalization (Python Compiler Node)
Text:    "AMD Ryzen 7950X consumes 230W under full AVX-512 workload [1]."
Sources: [1] **AMD Ryzen 7000 Power & Efficiency Review** - [https://...](https://...)
```

```mermaid
sequenceDiagram
    autonumber
    participant Chunker as RAG Ingestion
    participant SLM as 3B SLM (Synthesis Loop)
    participant Compiler as compiler_node (Python)
    
    Chunker->>Chunker: Assign 12-char SHA-256 chunk_id = "c8a1f29b4e10"
    Note over Chunker: Ingested into Qdrant Payload
    Chunker->>SLM: Prompt Context: [Chunk c8a1f29b4e10] "Ryzen 7950X consumes 230W..."
    SLM->>SLM: Drafts: "Ryzen consumes 230W [^c8a1f29b4e10] under load."
    Note over SLM: Model only needs to copy verbatim tag [^c8a1f29b4e10]
    SLM->>Compiler: Delivers uncompiled drafts
    Compiler->>Compiler: 1. Regex scan all [^xxxx] tags in appearance order
    Compiler->>Compiler: 2. Deduplicate by normalized source_url -> Marker [1]
    Compiler->>Compiler: 3. Log orphan [^tag] verbatim & collapse [1][1] -> [1]
    Compiler->>Compiler: 4. Build Markdown References footer & citation_map
    Compiler->>Compiler: 5. Purge ephemeral session vector store
```

### Why Two-Pass Resolution Eliminates Hallucination:
- **Zero Arithmetic Required from SLM:** The 3B model is never asked to maintain a global citation counter across independent section generation calls.
- **Verifiable Grounding:** If the model outputs a tag `[^d4e2]` that does not exist in `evidence_chunks`, the compiler detects the mismatch, logs a warning, and intentionally leaves `[^d4e2]` verbatim so evaluation scripts (`RagasEvaluator`) expose and penalize `unmatched_citations` instead of hiding hallucinations.
- **URL-Based Deduplication:** If Section 1 cites `chunk_a` and Section 4 cites `chunk_b` from the same normalized `source_url`, the compiler maps both to the exact same sequential reference number `[1]`.

---

## 6. Context Window Budgeting: How 3B Fits into 4,096 Tokens

A 3B model's KV-cache scales linearly with context length:
- At 4,096 tokens with FP16 KV-cache: $\approx 1,000\text{ MiB}$ VRAM.
- Attempting 16k or 32k tokens on an RTX 3050 would exhaust all 6 GB VRAM and crash Ollama.

DeepSearch-Local solves this by enforcing **strict context partitioning**:

```
+-----------------------------------------------------------------------+
| TOTAL 3B SLM CONTEXT BUDGET: 4,096 TOKENS                             |
+-----------------------------------------------------------------------+
| [System Prompt & Instructions]                           ~ 350 tokens |
| [Section Title & Parent Outline Breadcrumbs]             ~ 150 tokens |
| [Top-4 Hybrid Evidence Chunks (4 x 350 tokens)]        ~ 1,400 tokens |
| [Section Generation Budget (Completion Buffer)]        ~ 1,500 tokens |
| [Safety Margin / Special Delimiters]                     ~ 696 tokens |
+-----------------------------------------------------------------------+
```

By constraining the prompt in `synthesis_loop` to only the relevant section outline and the Top-4 cross-encoder reranked chunks, each generation pass executes in $< 12$ seconds on local GPU with zero context overflow.

---

## 7. Implementation & Verification Status

| Module Path | Implementation Status | Test Coverage |
| :--- | :--- | :--- |
| `agent/state.py` | **Implemented** | Channel reducers (`operator.add`, `merge_url_sets`, `merge_section_contexts`), `executed_queries`, validation (`tests/test_agent_state.py`). |
| `agent/llm.py` | **Implemented** | `AgentLLM` (unified `THINKING_LEVEL`, Ollama `/api/show` capability probing + `think`, OpenAI-compatible `reasoning_effort` + 400 fallback, Anthropic), `MockAgentLLM`, `StreamingMockAgentLLM`, `StreamContext`, `emit_progress`, `StructuredOutputParser` (`tests/test_agent_llm.py`). |
| `agent/graph.py` | **Implemented** | `build_research_graph()` using `langgraph.graph.StateGraph` with conditional cyclic edge (`should_continue_research`). |
| `agent/nodes/planner.py` | **Implemented** | Outline generator, initial query planning, and strict schema validation (`tests/test_agent_nodes.py`). |
| `agent/nodes/search.py` | **Implemented** | In-process DuckDuckGo search, URL deduplication, SSRF-guarded scraping (`tests/test_agent_nodes.py`). |
| `agent/nodes/ingest.py` | **Implemented** | Ephemeral Qdrant collection creation and chunk indexing (`tests/test_agent_nodes.py`). |
| `agent/nodes/synth.py` | **Implemented** | Sequential section hybrid RAG, CPU reranking, and targeted revision (`tests/test_agent_nodes.py`). |
| `agent/nodes/reflect.py`| **Implemented** | Gap detection, reflection audit, and loop guardrails (`tests/test_agent_nodes.py`). |
| `agent/nodes/compile.py`| **Implemented** | Two-pass citation normalizer, verbatim orphan tag logging, bibliography compilation (`tests/test_agent_citation_compiler.py`). |
| `agent/prompts/` | **Implemented** | Grounded system and user prompts for planner, synthesizer, revision, and reflection. |

---

## 8. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **LangGraph** | Framework for building stateful, multi-actor cyclic agent applications with LLMs. | Orchestration plane managing DeepSearch research loops. |
| **Cyclic State Machine** | Graph topology permitting cycles (loops) back to previous nodes for iterative refinement. | Allows agent to reflect on gaps and trigger follow-up web searches. |
| **Pregel Algorithm** | Graph compute architecture executing in synchronized supersteps with immutable state snapshots. | Execution model behind LangGraph node transitions. |
| **Channel Reducer** | Rule defining how updates from a node are merged into an existing state field. | Appends queries (`operator.add`) and deduplicates URLs (`merge_url_sets`). |
| **Conditional Edge** | Routing branch evaluated dynamically at runtime based on current state values. | Directs flow to `search_scrape_node` if gaps remain, or `compiler_node` if done. |
| **Two-Pass Citation** | Architecture splitting citation into hash tagging (pass 1) and numeric compile (pass 2). | Eliminates citation hallucination and number miscounting in 3B SLMs. |
| **Chunk Hash (`[^xxxx]`)** | Verbatim identifier assigned to an evidence passage from its payload hash. | Used by model during drafting to cite facts without counting numbers. |
| **Context Partitioning** | Restricting prompt contents to only immediate section outline and top-4 chunks. | Keeps prompt under 2,500 tokens, fitting comfortably in 4,096 SLM context. |
| **Superstep** | Single discrete iteration of node execution and state synchronization in Pregel. | One execution step in the LangGraph agent state machine. |
| **Lost in the Middle** | Phenomenon where LLMs ignore facts situated in the middle of long prompts. | Prevented by filtering corpus down to Top-4 reranked passages before generation. |
