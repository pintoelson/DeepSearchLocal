# Future Works: Evolving DeepSearch-Local into a Multi-Agent System

## 1. Current Baseline (Single Cyclic Agent)

Today, `DeepSearch-Local` operates as a **single cyclic agentic workflow** orchestrated by `build_research_graph()` in [agent/graph.py](file:///home/elson/Files/DeepSearchLocal/agent/graph.py):

- A single [`ResearchState`](file:///home/elson/Files/DeepSearchLocal/agent/state.py) is passed sequentially through `planner` → `search_scrape` → `ingestion` → `synthesis` → `reflection` → `compiler`.
- A single injected `BaseAgentLLM` instance ([agent/llm.py](file:///home/elson/Files/DeepSearchLocal/agent/llm.py)) handles planning, section synthesis, and reflection auditing using role-specific prompts.
- While effective on a 6 GB VRAM budget, sharing one model and one global state creates natural bottlenecks as report complexity grows:
  - Small local models (1.5B–3B, 4,096-token context) excel at bounded extraction and grounded citation synthesis, but struggle more with high-level strategic decomposition and cross-section gap auditing.
  - Sequential section synthesis underutilizes concurrent retrieval/generation when using cloud or multi-worker backends.
  - Reflection shares the same model family and state history as synthesis, increasing confirmation bias.

---

## 2. Multi-Agent Architecture Ideas for DeepSearch-Local

### Idea A: Hybrid Tiered Routing — Frontier Planner + Local SLM RAG Synthesizers
**Core concept:** Decouple *global reasoning* from *local grounded synthesis* by assigning each role its own specialized agent and model tier (leveraging the multi-provider support already built into `AgentLLM` and `AgentTargetConfig`).

- **Architect / Planner Agent (Frontier Cloud Model, e.g., Gemini / Claude / GPT / OpenRouter):**
  - Runs once (or on major re-plans) to decompose ambiguous user prompts into a rigorous, non-overlapping section outline, explicit research questions per section, and high-recall search queries.
  - Minimal token cost because it only sees the topic and high-level outline—never raw scraped HTML or full RAG chunks.
- **Section Synthesizer Agents (Local 3B QLoRA SLM via Ollama):**
  - One worker per outline section (or queued sequentially on a single 6 GB GPU to avoid VRAM contention, or parallelized if routed to separate workers).
  - Each worker receives *only* its assigned section prompt + top-reranked Qdrant RAG chunks (`[^chunk_id]`), staying well inside the 4,096-token context window.
  - Performs strictly grounded fact extraction and inline citation formatting with zero cloud inference cost for bulk token generation.
- **Benefits:** Frontier-grade research structure and query diversity paired with private, zero-marginal-cost local synthesis over retrieved RAG evidence.

---

### Idea B: Orchestrator–Worker Fan-Out with Isolated Section Sub-Researchers
**Core concept:** Replace the monolithic `search_scrape` → `ingestion` → `synthesis` loop with LangGraph `Send`-based map-reduce subgraphs where each sub-topic is owned by an autonomous **Sub-Researcher Agent**.

- **Lead Orchestrator Agent:** Produces the research plan and spawns $N$ `SubResearcher` agents (one per major section/question).
- **Sub-Researcher Agents (Isolated Context):**
  - Each agent runs its own private mini-loop: `query_formulation` → `search_scrape` → `local_rag_retrieve` → `draft_section` → `self_check`.
  - Raw search results and discarded snippets stay inside the worker's local state (`SubResearchState`) and never bloat the orchestrator's context.
  - Returns only a compact, typed handoff artifact: `{section_title, drafted_markdown, cited_chunks, confidence_score, open_questions}`.
- **Editorial Compiler Agent:** Merges section artifacts, resolves cross-section contradictions/redundancies, and normalizes global citation numbering.

---

### Idea C: Independent Adversarial Critic / Fact-Verification Agent
**Core concept:** Separate drafting from auditing using a **Generator–Critic (Maker–Checker)** topology so verification is not biased by the writer's generation context.

- **Skeptic / Fact-Checker Agent:**
  - Receives *only* the drafted section and the raw retrieved source chunks from Qdrant—never the planner's reasoning or synthesis scratchpad.
  - Verifies claim-by-claim entailment: flags unsupported assertions, hallucinated metrics, mismatched `[^chunk_id]` attributions, or temporal staleness.
  - Outputs structured revision tickets (`{section, claim, issue_type, suggested_query}`) back to the orchestrator.
- **Hybrid option:** Run drafting on the local 3B SLM, and run the Skeptic Agent either on a specialized NLI/judge model or a frontier model for high-stakes reports.

---

### Idea D: Tool-Domain Specialist Agents (MCP-Backed)
**Core concept:** Expand `mcp_server/` beyond web search/scraping into specialized domain agents that expose clean **MCP** or **A2A (Agent-to-Agent)** interfaces.

- **Web & News Scout Agent:** Live web search (DuckDuckGo / SearXNG) + Trafilatura scraping + freshness filtering.
- **Academic / Technical Paper Agent:** Queries arXiv / Semantic Scholar / PDF parsers and extracts structured methodology, benchmarks, and limitations.
- **Local Knowledge / Codebase Agent:** Queries persistent Qdrant collections of local PDFs, notes, or repository codebases.
- **Quantitative / Data Verification Agent:** Executes sandboxed Python (e.g., building on the existing `data/wasm/` Python Wasm runtime) to verify calculations, parse CSV/tables, or generate summary charts from scraped numbers.

---

### Idea E: Adaptive Model Router / Budget-Aware Supervisor
**Core concept:** Add a lightweight **Routing & Budget Policy** node that dynamically selects model tiers and agent depth based on query difficulty and latency/cost budgets.

- **Simple factual queries:** Single local SLM pass (`max_iterations=1`).
- **Complex comparative/multi-hop queries:** Frontier Planner + parallel Sub-Researchers + Critic loop.
- **Fallback escalation:** If the local SLM fails JSON schema validation or triggers repeated low-confidence reflection loops, automatically escalate *only that failing step* to a frontier cloud model.

---

## 3. Concrete Implementation Roadmap in This Repository

1. **Per-Node / Per-Agent LLM Injection (`agent/graph.py` & `agent/llm.py`):**
   - Today `build_research_graph()` accepts a single `llm: BaseAgentLLM | None`.
   - Extend it to accept a `ModelRegistry` or role-keyed mapping (e.g., `planner_llm`, `synth_llm`, `reflect_llm`, `critic_llm`) so hybrid setups (e.g., Frontier Planner + Ollama 3B Synthesizer) work cleanly out of the box and can be configured from the UI/API (`api/routes/research.py`).
2. **Typed Inter-Agent Handoff Contracts (`agent/state.py`):**
   - Introduce separate Pydantic schemas for `OrchestratorState` vs. `SubResearchState` and `SectionArtifact` / `RevisionTicket` instead of storing everything in one flat `ResearchState`.
3. **LangGraph Subgraphs & `Send` Fan-Out (`agent/nodes/`):**
   - Encapsulate `search -> ingest -> synth` for a single section as a compiled LangGraph subgraph, dispatched via `langgraph.types.Send` (with a concurrency semaphore when targeting a single local Ollama GPU).
4. **Parent–Child Distributed Tracing (`telemetry/`):**
   - Tag OpenTelemetry / Arize Phoenix spans with `agent.role`, `agent.id`, `model.tier` (`frontier` vs. `local_slm`), and parent-child span links so multi-agent latency and token attribution stay observable.
5. **A/B Benchmarking via `eval/agent_harness.py`:**
   - Extend [eval/agent_harness.py](file:///home/elson/Files/DeepSearchLocal/eval/agent_harness.py) to compare topologies head-to-head on the same synthetic/evaluation datasets:
     - *Baseline:* Single 3B SLM cyclic graph
     - *Hybrid:* Frontier Planner + Local 3B SLM Synthesizer
     - *Multi-Agent:* Frontier Planner + Parallel Sub-Researchers + Independent Critic
   - Measure **Ragas faithfulness, context precision/recall, citation validity, wall-clock latency, and cloud token cost per report**.
