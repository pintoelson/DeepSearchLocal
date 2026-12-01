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

    Capture --> SectionEval["Section-Level Ragas<br/>(Each Section Draft vs Its Own Top-4 Chunks)"]
    Capture --> ReportEval["Report-Level Ragas<br/>(Compiled Report vs Retrieved Corpus [+ Optional Reference])"]
    Capture --> DetEval["Deterministic Agent Checks<br/>(Citation Precision, Outline Coverage, Tool JSON)"]

    subgraph Adapters ["eval/ragas_adapters.py"]
        Judge["Ragas Judge LLM (Cloud API)<br/>RWTH-GPT -> Gemini -> OpenRouter"]
        Embed["Ragas Embeddings (Local CPU)<br/>FastEmbed BAAI/bge-small-en-v1.5"]
    end

    Judge & Embed --> SectionEval & ReportEval
    SectionEval & ReportEval & DetEval --> Report["Scorecard & JSON/Markdown Report<br/>(eval/run_benchmark.py --mode agent)"]
```

---

## 3. Anatomy of a Ragas Evaluation Sample

Every Ragas evaluation call operates on up to **4 standardized fields**:

| Ragas Field | Plain-English Meaning | Where It Comes From in DeepSearch-Local |
| :--- | :--- | :--- |
| **`user_input`** | The question or research prompt given to the system. | `topic` from `eval/test_dataset.json` (or `f"{topic}: {section_title}"` in section-level mode). |
| **`retrieved_contexts`** | The list of evidence text strings retrieved by RAG before generation. | Top-4 `bge-reranker-base` chunks in `state.section_contexts[section]` (or deduplicated `state.evidence_chunks`). |
| **`response`** | The text actually written by the model being evaluated. | Section draft from `synthesis_loop` or compiled `state.final_report`. |
| **`reference`** *(optional)* | A gold-standard ideal answer used to measure completeness/recall. | Optional curated `reference` string in a custom dataset (omitted in `eval/test_dataset.json` and ignored when `--reference-free` is set). |

### Reference-Free vs. Reference-Based Evaluation
- **Reference-Free Metrics** (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithoutReference`, `DomainSpecificRubrics`) only need `user_input`, `retrieved_contexts`, and `response`. They are the default mode for `eval/test_dataset.json` and can be forced on any dataset with `--reference-free`.
- **Reference-Based Metrics** (`ContextRecall`, `ContextEntityRecall`, `FactualCorrectness`) additionally require `reference`. They run automatically only when dataset items provide a verified `reference` and `--reference-free` is not passed.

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

### 4. Context Recall ($CR \in [0, 1]$) — *Search & Ingestion Completeness*
Measures how much of the ideal `reference` answer could actually be written using only `retrieved_contexts`. *(Requires `reference`)*.

- **How Ragas Computes It:**
  The Judge LLM decomposes `reference` into atomic sentences/claims and checks whether each claim is attributable to `retrieved_contexts`:
  $$\text{Context Recall} = \frac{|\text{Reference Claims Attributable to Retrieved Contexts}|}{|\text{Total Claims in Gold Reference}|}$$
- **Role in DeepSearch-Local:** Isolates retrieval failures from generation failures. If `Faithfulness` is `0.95` but `Context Recall` is `0.40`, the 3B SLM did not hallucinate—rather, `planner_node`, `search_scrape_node`, or `reflection_node` failed to fetch the missing web pages.

---

### 5. Context Entity Recall ($CER \in [0, 1]$) & Domain-Specific Rubrics
- **Context Entity Recall:** Extracts key named entities (technical specs, standards like `FIPS 203`, model names, percentages, years) from `reference` ($E_R$) and `retrieved_contexts` ($E_C$):
  $$\text{Context Entity Recall} = \frac{|E_R \cap E_C|}{|E_R|}$$
  Catches when recursive chunking or aggressive top-4 pruning drops critical numbers or entity names.
- **Domain-Specific Rubrics (`DomainSpecificRubrics`):** Grades overall research rigor on a 1–5 rubric (normalized to $[0, 1]$ as `aspect_critique_score`) with written feedback explaining strengths and omissions.

---

## 5. Dual-Granularity Evaluation: Section-Level vs. Report-Level

```
+-----------------------------------------------------------------------------+
| WHY DUAL GRANULARITY MATTERS IN DEEPSEARCH-LOCAL                            |
+-----------------------------------------------------------------------------+
| synthesis_loop retrieves Top-4 chunks SEPARATELY for each outline section.  |
|                                                                             |
|  1. Section-Level Ragas (state.section_contexts[title] vs section_draft)    |
|     - Tests each section against ONLY the 4 chunks it actually saw.         |
|     - Prevents Section 1 chunks from looking like "noise" during Section 4  |
|       Context Precision scoring.                                            |
|                                                                             |
|  2. Report-Level Ragas (final_report vs retrieved_corpus + gold reference)  |
|     - Tests the compiled dossier end-to-end after Two-Pass Citations.       |
|     - Scores global Faithfulness, Answer Relevancy, Context Recall, and     |
|       Context Entity Recall.                                                |
+-----------------------------------------------------------------------------+
```

---

## 6. Hardware & Resource Isolation (Protecting the 6 GB RTX 3050)

Running an LLM Judge locally on the RTX 3050 alongside the 3B SLM would overflow 6 GB VRAM and bias the benchmark (a 3B model grading itself). DeepSearch-Local enforces strict separation in `eval/ragas_adapters.py`:
- **Ragas Judge LLM → Cloud API (`AsyncOpenAI` via `ragas.llms.llm_factory`):** Uses your configured `.env` provider cascade (`RWTH-GPT` → `Gemini` → `OpenRouter`) with zero local GPU/RAM footprint.
- **Ragas Embeddings → Local CPU ONNX (`FastEmbedRagasEmbeddings`):** Wraps `rag.embeddings.CPUEmbeddingPipeline` (`BAAI/bge-small-en-v1.5`, 384 dims) directly inside `BaseRagasEmbedding`, reusing the exact CPU FastEmbed model already loaded by the RAG engine—**0 MB GPU VRAM** and **0 duplicate RAM**.

---

## 7. Implementation & Verification Status

| Module Path | Implementation Status | Responsibility |
| :--- | :--- | :--- |
| `eval/ragas_adapters.py` | **Implemented** | Multi-tier Judge LLM factory (`RWTH-GPT` / `Gemini` / `OpenRouter`) + CPU `FastEmbedRagasEmbeddings`. |
| `eval/ragas_evaluator.py` | **Implemented** | Native `ragas.metrics.collections` engine (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithoutReference`, `ContextRecall`, `ContextEntityRecall`, `FactualCorrectness`, `DomainSpecificRubrics`) + deterministic citation/outline checks + offline mock mode. |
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
| **Context Recall** | Fraction of gold reference claims present in the retrieved chunks. | Measures whether web search + reflection found all needed facts. |
| **Context Entity Recall** | Overlap of named entities (specs, numbers, standards) between gold reference and chunks. | Ensures chunking/reranking preserves exact technical identifiers. |
| **Dual-Granularity Eval** | Scoring both individual section drafts (Top-4 chunks) and the compiled final report. | Aligns evaluation accurately with DeepSearch-Local's per-section `synthesis_loop`. |
| **Reference-Free Metric** | Metric requiring no pre-written gold answer (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`). | Allows Ragas scoring on any live, ad-hoc user research prompt. |
| **BaseRagasEmbedding** | Ragas v0.4 embedding interface wrapped around `CPUEmbeddingPipeline`. | Runs `bge-small-en-v1.5` on CPU ONNX Runtime with zero GPU VRAM cost. |
