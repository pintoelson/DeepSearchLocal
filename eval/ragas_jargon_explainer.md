# Technical Explainer: Ragas Evaluation Framework, RAG Triad Metrics & Dual-Granularity Benchmarking

This document breaks down the fundamental concepts, evaluation metrics, Judge LLM / Embedding adapters, and design rationale behind **Section 4 (Evaluation & Benchmarking Framework)** of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Implemented — Section 4.x (Ragas-Only Evaluation Suite)**  
> Phoenix Evals has been removed in favor of **Ragas (`ragas.metrics.collections`)** paired with deterministic agent trajectory checks. Arize Phoenix remains dedicated strictly to OpenTelemetry/OpenInference execution tracing (PRD Section 3.6).

---

## 1. The Core Evaluation Challenge: Why Word-Overlap Metrics Fail on Deep Research

Classical NLP metrics like **BLEU** and **ROUGE** score generated text by counting exact word or n-gram overlap against a single static reference summary. On an autonomous web research agent, this breaks immediately:
1. **Valid Paraphrase Penalty:** If a gold reference says *"QLoRA compresses weights using 4-bit NormalFloat"* and DeepSearch-Local writes *"base parameters are stored in NF4 precision"*, ROUGE penalizes the correct answer for choosing different words.
2. **Fresh-Evidence Penalty:** If the agent searches the live web and finds a newly published benchmark table not written in the static reference, n-gram overlap treats accurate new facts as noise.
3. **Silent Hallucination Blindness:** A fluent 3B SLM can score high readability while quietly inventing numbers (`480 Tensor Cores`, `1.28 TOPs`) that never appeared in any retrieved source chunk.

**Ragas (Retrieval Augmented Generation Assessment)** solves this by grading the **relationship** between three (or four) artifacts using an **LLM Judge** and **Vector Embeddings** rather than string matching.

---

## 2. Ragas Architecture in DeepSearch-Local

DeepSearch-Local evaluates candidate models (**Base 3B SLM**, **Cloud Frontier 70B**, and **Fine-Tuned 3B SLM**) inside the identical LangGraph state machine (`eval/agent_harness.py`) and passes captured artifacts into `RagasEvaluator` (`eval/ragas_evaluator.py`):

```mermaid
flowchart TD
    Dataset["eval/test_dataset.json<br/>(25 Topics + Expected Aspects)"] --> Harness["DeepSearchAgentHarness<br/>(Identical LangGraph Pipeline)"]
    Harness --> Capture["Captured Artifacts:<br/>1. final_report<br/>2. section drafts + per-section Top-4 chunks<br/>3. deduplicated retrieved corpus<br/>4. citation_map + wall-clock timing"]

    Capture --> SectionEval["Section-Level Ragas<br/>(Each Section Draft vs Its Top-12 Chunks)"]
    Capture --> ProxyEval["Report Fields (Live=None | Mock=--no-ragas)<br/>(Report Metrics + Citation Proxies)"]
    Capture --> DetEval["Deterministic Agent Checks<br/>(Citation Precision, Unique Citations, Tool JSON)"]

    subgraph Adapters ["eval/ragas_adapters.py"]
        Judge["Ragas Judge LLM (Cloud API)<br/>RWTH-GPT -> Gemini -> OpenRouter"]
        Embed["Ragas Embeddings (Local CPU)<br/>FastEmbed BAAI/bge-small-en-v1.5"]
    end

    Judge & Embed --> SectionEval
    SectionEval & ProxyEval & DetEval --> Report["Scorecard & JSON/Markdown Report<br/>(eval/run_benchmark.py --mode agent)"]
```

---

## 3. Anatomy of a Ragas Evaluation Sample

Every Ragas evaluation call operates on up to **4 standardized fields**:

| Ragas Field | Plain-English Meaning | Where It Comes From in DeepSearch-Local |
| :--- | :--- | :--- |
| **`user_input`** | The question or research prompt given to the system. | `topic` from `eval/test_dataset.json` (or `f"{topic}: {section_title}"` in section-level mode). |
| **`retrieved_contexts`** | The list of evidence text strings retrieved by RAG before generation. | Section-level: accumulated chunks in `state.section_contexts[section]` (cited chunks prioritized, truncated to `max_chunks=12`). Offline proxy path: deduplicated `state.evidence_chunks` (`max_chunks=6`, `max_chars=1800`). |
| **`response`** | The text actually written by the model being evaluated. | Section draft from `synthesis_loop` (scored live) or compiled `state.final_report` (deterministic citation checks). |
| **`reference`** *(optional)* | A gold-standard ideal answer used to evaluate offline proxy coverage. | Optional curated `reference` string in a custom dataset (omitted in `eval/test_dataset.json` and ignored when `--reference-free` is set). |

### Reference-Free Live Scoring vs. Offline Deterministic Proxies
- **Active Live Ragas Metrics (Section-Level):** `Faithfulness`, `AnswerRelevancy`, and `ContextPrecisionWithoutReference` run per drafted section against `state.section_contexts[section]` using `user_input`, `retrieved_contexts`, and `response`. No gold `reference` is required.
- **Whole-Report Fields & Offline Proxies (`--no-ragas` / `force_mock`):** Whole-report Ragas fields (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, `context_entity_recall`, `factual_correctness`, `aspect_critique_score`) intentionally remain `None` during live `--ragas` runs so multi-section reports are never penalized by 6-chunk whole-report truncation. Under `--no-ragas` / `force_mock`, deterministic offline citation/chunk-coverage proxies fill `faithfulness` / `context_precision` (and `context_recall` / `context_entity_recall` when a dataset supplies `reference`).

---

## 4. The Ragas Metrics Explained (With Worked Examples)

### 1. Faithfulness ($F \in [0, 1]$) — *Hallucination Detector*
Measures whether every factual claim in `response` is strictly supported by `retrieved_contexts`.

- **How Ragas Computes It (2 Steps):**
  1. **Claim Decomposition:** The Judge LLM breaks `response` into standalone atomic statements.
  2. **NLI-Style Verification:** For each statement, the Judge LLM checks whether it can be logically inferred from `retrieved_contexts` alone (`1`) or is unsupported/invented (`0`).
- **Formula:**
  $$\text{Faithfulness} = \frac{|\text{Statements Supported by Retrieved Contexts}|}{|\text{Total Atomic Statements in Response}|}$$
- **Concrete DeepSearch Example:**
  - *Retrieved Chunk:* `"RTX 3050 Laptop 6GB has a 96-bit GDDR6 bus and 168 GB/s bandwidth."`
  - *SLM Output:* `"The RTX 3050 6GB uses a 96-bit bus [1] and features 480 Tensor Cores [1]."`
  - *Ragas Verdict:* Statement 1 (`96-bit bus`) = **Supported**. Statement 2 (`480 Tensor Cores`) = **Unsupported**. $\text{Faithfulness} = 1 / 2 = 0.50$.

---

### 2. Answer Relevancy / Response Relevancy ($R \in [0, 1]$) — *Prompt Alignment*
Measures how directly `response` addresses `user_input`, penalizing off-topic tangents, filler, or incomplete dodging.

- **How Ragas Computes It:**
  1. The Judge LLM reads `response` and reverse-engineers $N$ candidate questions ($q_1, q_2, \dots, q_N$) that the response appears to answer.
  2. Our CPU embedding model (`BAAI/bge-small-en-v1.5`) embeds both the original `user_input` ($\mathbf{e}_u$) and each generated question ($\mathbf{e}_{q_i}$).
  3. Ragas computes average cosine similarity:
     $$\text{Answer Relevancy} = \frac{1}{N} \sum_{i=1}^{N} \frac{\mathbf{e}_u \cdot \mathbf{e}_{q_i}}{\|\mathbf{e}_u\| \, \|\mathbf{e}_{q_i}\|}$$
- **Why It Matters:** If the SLM copies boilerplate from a scraped navigation menu or answers a tangential subtopic instead of the research prompt, the reverse-engineered questions drift away from `user_input`, lowering the score.

---

### 3. Context Precision ($CP \in [0, 1]$) — *Reranker Ranking Quality*
Measures whether useful, relevant chunks in `retrieved_contexts` appear **near the top** (rank 1, 2) rather than buried beneath irrelevant noise (rank 3, 4).

- **How Ragas Computes It:**
  For each chunk $k \in \{1, \dots, K\}$ in `retrieved_contexts`, the Judge LLM labels it relevant ($v_k = 1$) or irrelevant ($v_k = 0$) to `user_input` and `response`, then computes rank-weighted **Average Precision**:
  $$\text{Context Precision@K} = \frac{\sum_{k=1}^{K} \left( \text{Precision@}k \times v_k \right)}{\sum_{k=1}^{K} v_k}, \quad \text{where } \text{Precision@}k = \frac{\sum_{j=1}^{k} v_j}{k}$$
- **Concrete Intuition:**
  - Chunks ranked `[Relevant, Irrelevant]` $\rightarrow$ $\text{Precision@1} = 1.0 \Rightarrow CP = 1.0$.
  - Chunks ranked `[Irrelevant, Relevant]` $\rightarrow$ $\text{Precision@2} = 0.5 \Rightarrow CP = 0.5$.
- **Role in DeepSearch-Local:** Directly audits whether Qdrant Hybrid RRF ($k=60$) + `BAAI/bge-reranker-base` are surfacing the best passages at the top of the 4-chunk context budget.

---

### 4. Whole-Report Coverage & Citation Checks (Replacing Live Report-Level Recall)
Passing an entire 2,000-word multi-section report alongside only 6 truncated whole-report chunks (`_truncate_contexts(..., max_chunks=6)`) would falsely flag later sections as unfaithful hallucinations. To avoid that confounding distortion:
- Live `--ragas` evaluation scores every section individually via `aevaluate_section_samples` and combines `section_faithfulness`, `section_answer_relevancy`, and `section_context_precision` with deterministic whole-report citation auditing (`citation_precision`, `unique_citations`, `citation_diversity`, `unmatched_citations`, `chunk_coverage`), weighted into `composite_score` (`0.30` faithfulness + `0.25` relevancy + `0.15` context precision + `0.10` citation precision + `0.10` citation diversity + `0.10` `1 / (1 + unmatched_citations)`).
- The schema retains optional `context_recall` and `context_entity_recall` keys (set to `None` in live `--ragas` mode; populated deterministically only in `--no-ragas` mock mode when a `reference` string is supplied).

---

## 5. Section-Level Granularity Rationale

```
+-----------------------------------------------------------------------------+
| WHY SECTION-LEVEL RAGAS MATTERS IN DEEPSEARCH-LOCAL                         |
+-----------------------------------------------------------------------------+
| synthesis_loop retrieves Top-4 chunks SEPARATELY for each outline section   |
| (retaining up to 12 unique chunks/section across reflection iterations).    |
|                                                                             |
|  1. Section-Level Ragas (state.section_contexts[title] vs section_draft)    |
|     - Tests each section against ONLY the chunks it actually saw.           |
|     - Prevents Section 1 chunks from looking like "noise" during Section 4  |
|       Context Precision scoring and avoids 6-chunk report truncation.       |
|                                                                             |
|  2. Deterministic Report Audit (final_report + citation_map + chunks)       |
|     - Verifies compiled [1], [2] markers and flags leftover [^tag] orphans. |
|     - Measures citation_precision, unique_citations, citation_diversity.   |
+-----------------------------------------------------------------------------+
```

---

## 6. Hardware & Resource Isolation (Protecting the 6 GB RTX 3050)

Running an LLM Judge locally on the RTX 3050 alongside the 3B SLM would overflow 6 GB VRAM and bias the benchmark (a 3B model grading itself). DeepSearch-Local enforces strict separation in `eval/ragas_adapters.py`:
- **Ragas Judge LLM → Cloud API (`AsyncOpenAI` via `ragas.llms.llm_factory`):** Uses your configured `.env` provider cascade (`RWTH-GPT` $\to$ `Gemini` $\to$ `OpenRouter`, with optional `ollama` override via `--judge-provider ollama`) with zero local GPU/RAM footprint.
- **Ragas Embeddings → Local CPU ONNX (`FastEmbedRagasEmbeddings`):** Wraps `rag.embeddings.CPUEmbeddingPipeline` (`BAAI/bge-small-en-v1.5`, 384 dims) directly inside `BaseRagasEmbedding`, reusing the exact CPU FastEmbed model already loaded by the RAG engine—**0 MB GPU VRAM** and **0 duplicate RAM**.

---

## 7. Implementation & Verification Status

| Module Path | Implementation Status | Responsibility |
| :--- | :--- | :--- |
| `eval/ragas_adapters.py` | **Implemented** | Multi-tier Judge LLM factory (`RWTH-GPT` / `Gemini` / `OpenRouter`) + CPU `FastEmbedRagasEmbeddings`. |
| `eval/ragas_evaluator.py` | **Implemented** | Section-level `ragas.metrics.collections` engine (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithoutReference`) + deterministic citation precision/diversity checks + `--no-ragas` offline proxy mode. |
| `eval/agent_harness.py` | **Implemented** | Executes identical `build_research_graph()` across model targets (`ollama`, `openrouter`, `rwth-gpt`, `gemini`, `mock`) and captures `section_contexts` + `final_report`. |
| `eval/test_dataset.json` | **Implemented** | 25 cross-domain reference-free research benchmark topics with `expected_key_aspects`. |
| `eval/run_benchmark.py` | **Implemented** | CLI supporting `--mode tasks` (single-turn) and `--mode agent` (Section 4.x Ragas suite, including `--reference-free`). |
| `agent/state.py` & `api/session_store.py` | **Implemented** | Captures `section_contexts` and `evidence_chunks` for offline/post-hoc Ragas evaluation. |

---

## 8. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **Ragas** | Open-source evaluation framework for RAG pipelines using LLM judges and embeddings. | Standardized evaluation engine replacing Phoenix Evals in PRD Section 4.x. |
| **RAG Triad** | The three core checks: Context Relevance/Precision, Groundedness/Faithfulness, Answer Relevance. | Core framework verifying both Qdrant retrieval and 3B SLM synthesis. |
| **Faithfulness** | Fraction of claims in the generated output directly supported by retrieved chunks. | Primary hallucination detector across sections and final reports. |
| **Answer Relevancy** | Cosine similarity between original query and questions reverse-engineered from the answer. | Catches off-topic drift, fluff, or missed prompt intent. |
| **Context Precision** | Rank-weighted fraction of retrieved chunks that are genuinely useful. | Validates Qdrant Hybrid RRF + CPU `bge-reranker-base` ranking quality. |
| **Context Recall (Mock Proxy)** | Offline proxy (`chunk_coverage`) when `reference` is passed under `--no-ragas`. | Schema compatibility field (`None` in live `--ragas` mode). |
| **Unique Citations & Diversity** | Count of unique verified cited sources and `min(unique / 5.0, 1.0)` score. | Deterministic indicator replacing brittle outline coverage checks. |
| **Section-Level Ragas** | Scoring individual section drafts against their `section_contexts` chunks (up to 12). | Aligns evaluation accurately with `synthesis_loop` and avoids 6-chunk truncation. |
| **Reference-Free Metric** | Metric requiring no pre-written gold answer (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`). | Allows Ragas scoring on any live, ad-hoc user research prompt. |
| **BaseRagasEmbedding** | Ragas v0.4 embedding interface wrapped around `CPUEmbeddingPipeline`. | Runs `bge-small-en-v1.5` on CPU ONNX Runtime with zero GPU VRAM cost. |
