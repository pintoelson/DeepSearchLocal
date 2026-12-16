# Technical Explainer: Agent Evaluation, LLM-as-a-Judge, Ragas & Benchmark Suite

This document breaks down the fundamental concepts, evaluation metrics, judge scoring rubrics, and benchmarking methodology behind **Section 4 & Section 6 Phase 6 (Evaluation & Benchmarking Framework)** of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Implemented — Tasks Mode (`--mode tasks`) & Full Agent Ragas Mode (`--mode agent`)**  
> Both the single-turn task evaluation suite (`eval/run_benchmark.py --mode tasks`) and the **full Section 4.x end-to-end LangGraph agent harness** (`eval/run_benchmark.py --mode agent`, powered by `eval/agent_harness.py` and native Ragas in `eval/ragas_evaluator.py`) are implemented. For a dedicated deep dive into Ragas metrics and adapters, see [ragas_jargon_explainer.md](file:///home/elson/Files/DeepSearchLocal/eval/ragas_jargon_explainer.md).

---

## 1. The Core Evaluation Challenge: Why Traditional NLP Metrics Fail

Evaluating an autonomous deep research agent requires fundamentally different methodologies than standard machine translation or conversational chatbots:

### Why BLEU and ROUGE Fail
- **N-gram Overlap Fallacy:** Traditional metrics like **BLEU** or **ROUGE** measure word n-gram overlap between generated text and a reference summary.
- If an agent conducts deep research on an emerging topic (e.g. new battery chemistries) and discovers a novel factual paper not present in the reference text, BLEU severely penalizes the model for discovering new, true facts simply because the words do not match the static reference.

### Why Perplexity Fails
- **Perplexity ($\mathcal{P} = \exp(-\mathcal{L})$)** measures the probability distribution of tokens. A model can generate syntactically flawless text with low perplexity while hallucinating citations, outputting invalid JSON schemas, or omitting entire sections of the requested outline.

To evaluate an autonomous research agent rigorously, DeepSearch-Local implements a **two-tier evaluation framework**:
1. **Tier 1 (Deterministic Syntactic & Citational Verification):** Strict regex, JSON AST parsers, and citation bracket extractors.
2. **Tier 2 (Semantic LLM-as-a-Judge & Ragas):** Frontier cloud models evaluating multi-turn factual grounding, response relevancy, context precision, and hallucination penalties.

---

## 2. The Four-Dimensional Agent Capability Matrix

DeepSearch-Local benchmarks models across the 4 foundational tasks required by the LangGraph control plane:

```mermaid
flowchart TD
    subgraph Capability_Matrix [4-Dimensional Capability Matrix]
        T1["1. Structured Tool Calling (JSON Schema Adherence)"]
        T2["2. Grounded Synthesis & Citations (Inline [^chunk_id] Precision)"]
        T3["3. Query Decomposition (Orthogonal Perspective Breadth)"]
        T4["4. Gap Detection & Reflection (Targeted Follow-up Formulation)"]
    end
```

| Dimension | Primary Failure Mode in Base SLMs | Success Criteria in Fine-Tuned SLM | Verification Mechanism |
| :--- | :--- | :--- | :--- |
| **1. Tool Calling** | Emits markdown conversational preamble (`"Here is the tool you asked for:"`), escapes quotes incorrectly, or produces invalid JSON. | Emits **raw, valid JSON** conforming 100% to schema with valid argument typing. | Deterministic `json.loads` + AST extraction (`eval/metrics.py`) |
| **2. Grounded Synthesis** | Hallucinates plausible-sounding facts, cites non-existent sources, or invents citation formats. | Extracts facts **strictly from provided chunks** and cites with verbatim tags (`[^chunk_id]`). | Citation regex extractor + Hallucination verification |
| **3. Query Decomposition** | Generates overlapping/duplicate queries (e.g., "Ryzen power", "Ryzen wattage", "Ryzen electricity"). | Decomposes topic into **3–5 orthogonal search angles** (architecture, idle, peak load, benchmarks). | Orthogonal semantic distance & LLM Judge rubric |
| **4. Gap Reflection** | Claims research is complete when major outline sections lack evidence; asks generic follow-ups. | Identifies **specific missing facts**, names target sections, and formulates targeted queries. | Gap extraction + expected-aspect keyword overlap |

---

## 3. Tier 1: Deterministic Syntactic & Citation Verification Metrics

Implemented in `eval/metrics.py`, Tier 1 executes with zero cloud cost and sub-millisecond latency.

### 1. Robust JSON Extraction Pipeline
Models often wrap tool calls in markdown fences or append conversational pleasantries. `extract_json_payload` applies a 3-stage fallback:
1. Direct `json.loads(text)`
2. Markdown fenced codeblock extraction (`re.search(r"```(?:json)?\s*([\s\S]*?)\s*```")`)
3. Outermost brace scanning (`text[first_brace : last_brace + 1]`)

### 2. Syntactic Tool Evaluation (`evaluate_tool_calling`)
Evaluates:
- `is_valid_json`: True if successfully parsed.
- `has_valid_schema`: True if top-level dictionary contains `"name"` (or `"tool"`) and `"arguments"`.
- `is_allowed_tool`: True if tool name belongs to `{"web_search", "fetch_page_markdown"}`.

### 3. Citation Verification Metrics (`evaluate_grounded_synthesis`)
Extracts all inline citation tags matching `r"\[\^([a-zA-Z0-9_-]+)\]"`:
- **Citation Count:** Total number of citation tags emitted.
- **Valid Citation Ratio:** Percentage of emitted tags that map to actual chunks provided in the input context.
- **Unsupported Claims:** Flagged sentences followed by citations to non-existent chunk hashes.

$$\text{Citation Precision} = \frac{\sum \text{Valid Context Citations}}{\sum \text{Total Citations Emitted}}$$

---

## 4. Tier 2: LLM-as-a-Judge Architecture

While syntactic checks confirm JSON syntax and citation tags, verifying semantic depth, query orthogonality, and synthesis faithfulness requires reasoning. DeepSearch-Local employs an **automated LLM-as-a-Judge pipeline** (`eval/llm_judge.py`).

### Multi-Tier Fallback Judge (`FallbackJudge`)
To ensure benchmark runs never fail due to API rate limits or network outages, the judge implements automatic cascading fallbacks:

```mermaid
flowchart TD
    JudgeCall[Judge Evaluation Request] --> Primary["Primary Judge: RWTH-GPT (gpt-6-luna)\nRate-Limit Fallback: mistralai-mistral-small-4-119b"]
    Primary -->|HTTP 200| Success[Return 1-5 Score & Reasoning]
    Primary -->|Rate Limit 429 / Auth Error| Secondary["Secondary Judge: Google Gemini (gemini-2.5-flash)"]
    Secondary -->|HTTP 200| Success
    Secondary -->|API Error| Tertiary["Tertiary Judge: OpenRouter (meta-llama/llama-3.3-70b-instruct)"]
    Tertiary -->|HTTP 200| Success
    Tertiary -->|Network Offline| Mock["Offline Heuristic Judge (MockJudge)"]
    Mock --> Success
```

### Pairwise Comparison Rubric
The judge evaluates baseline responses (`response_base`) against fine-tuned responses (`response_ft`) across identical prompts:
- Assigns a discrete score from **1.0 (Fail)** to **5.0 (Exemplary)**.
- Selects a categorical winner: `"finetuned"`, `"base"`, or `"tie"`.
- Emits detailed natural language reasoning justifying the decision.

---

## 5. Model Runner Architecture: Local GGUF vs. Local PyTorch vs. Cloud

The evaluation harness abstracts model inference through `eval/model_runner.py`:

```mermaid
classDiagram
    class BaseModelRunner {
        <<abstract>>
        +generate(system_prompt, user_prompt, max_tokens, temperature) GenerationResult
    }
    class OllamaRunner {
        +model_name: str
        +base_url: str
        +generate() GenerationResult
    }
    class HuggingFaceRunner {
        +model_path_or_name: str
        +adapter_path: str
        +generate() GenerationResult
    }
    class MockRunner {
        +generate() GenerationResult
    }
    BaseModelRunner <|-- OllamaRunner
    BaseModelRunner <|-- HuggingFaceRunner
    BaseModelRunner <|-- MockRunner
```

### 1. `OllamaRunner` (Primary Production Benchmark)
- Queries local Ollama daemon via `/api/chat` or `/v1/chat/completions`.
- Runs the exported `Q4_K_M` GGUF model on the **RTX 3050 Laptop GPU**.
- Benchmarks real-world latency, measuring wall-clock generation time and tokens per second ($tok/s$).

### 2. `HuggingFaceRunner` (Direct PyTorch/PEFT Verification)
- Loads unmerged base model in 4-bit NormalFloat (NF4) and attaches LoRA adapters via `PeftModel`.
- Directly measures raw model behavior without GGUF quantization drift.

### 3. `MockRunner` (CI/CD Testing)
- Generates deterministic simulated responses without GPU or network access.
- Used in automated GitHub Actions and unit tests (`tests/test_eval_suite.py`).

---

## 6. Phase 6 Full Agent Benchmark Suite

In the Phase 6 milestone, the evaluation harness moves beyond isolated prompts to benchmark the **entire cyclic LangGraph agent harness** (`eval/agent_harness.py`) across 25 diverse research topics (`eval/test_dataset.json`):

```mermaid
flowchart TD
    subgraph Benchmark_Targets [Comparative Agent Harness Evaluation]
        B1["Baseline 1: Base SLM (Zero-Shot Qwen 3B)\nRunning inside DeepSearch Agent Harness"]
        B2["Baseline 2: Cloud 70B / Frontier API\nRunning inside DeepSearch Agent Harness"]
        B3["Our System: Fine-Tuned 3B SLM (QLoRA)\nRunning inside DeepSearch Agent Harness"]
    end
    
    B1 & B2 & B3 --> AgentHarness["Identical Cyclic LangGraph Agent Harness\n(Planner -> Search -> Ingest -> Synth -> Reflect -> Compile)"]
    AgentHarness --> RagasSuite["Ragas Evaluation Engine + Deterministic Agent Metrics"]
```

### Evaluated Agentic Metrics:
1. **Section-Level Ragas (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithoutReference`):**
   $$\text{Faithfulness} = \frac{|\text{Verifiable Claims in Section Draft}|}{|\text{Total Claims in Section Draft}|}$$
   Evaluated at **section granularity** (against each section's retrieved chunks in `section_contexts`, avoiding unfair whole-report 6-chunk truncation); under offline `--no-ragas` / mock runs, deterministic citation/chunk-coverage proxies fill fallback fields (`citation_precision`, `chunk_coverage`).
2. **Citation Precision, Unique Citations & Diversity:**
   Measures the percentage of sequential citation pills (`[1]`, `[2]`) and `[^chunk_id]` tags that map cleanly to retrieved source chunks—penalizing leftover unmatched `[^tag]` orphans while ignoring code spans, Markdown links, and non-citation prose brackets like `[2035]`—alongside `unique_citations` and `citation_diversity` (`min(unique / 5.0, 1.0)`). Reports with zero valid citations (`citation_precision == 0.0` and `citation_diversity == 0.0`) are capped at `<= 0.35` composite score, and `--checkpoint-iters` always captures Pass-1 (`iteration_count=0`) so early-converging runs carry forward into later checkpoint tables.
3. **Tool Execution Success Rate & Query Diversity (`--mode tasks`):**
   Percentage of agent tool calls executed with 100% valid JSON syntax on the first pass (`evaluate_tool_calling`) plus word-Jaccard orthogonality across generated queries (`calculate_query_diversity`).
4. **Inference Latency & Total Compute Cost:**
   Total wall-clock runtime and operational cost per report ($0.00 for local SLM vs. cloud equivalents).

---

## 7. Phase 6 Module Reference

| Module Path | Current Status | Responsibility |
| :--- | :--- | :--- |
| `eval/metrics.py` | Implemented | Tier 1 deterministic tool-calling, citation, query diversity, and gap reflection checks. |
| `eval/llm_judge.py` | Implemented | Multi-tier pairwise judge (`RWTH-GPT` $\to$ `Gemini 2.5 Flash` $\to$ `OpenRouter` $\to$ `MockJudge`) for `--mode tasks`. |
| `eval/model_runner.py` | Implemented | Ollama, HuggingFace/PEFT, and Mock runners for `--mode tasks`. |
| `eval/ragas_adapters.py` | Implemented | Ragas Judge LLM factory + CPU `FastEmbedRagasEmbeddings` (`BAAI/bge-small-en-v1.5`). |
| `eval/ragas_evaluator.py` | Implemented | Native section-level Ragas evaluator (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithoutReference`) + deterministic citation precision/diversity checks. |
| `eval/agent_harness.py` | Implemented | End-to-end LangGraph runner capturing `section_contexts` and `final_report` for `--mode agent`. |
| `eval/run_benchmark.py` | Implemented | Unified CLI runner supporting `--mode tasks` and `--mode agent`. |
| `eval/test_dataset.json` | Implemented | 25 diverse reference-free research topics with `expected_key_aspects`. |
| `eval/test_dataset_tasks.jsonl` | Implemented | 20 single-turn benchmark items across the 4 capability dimensions (`--mode tasks`). |
| `eval/run_retrieval_benchmark.py` | Implemented | Standalone retrieval ablation runner comparing `dense_only`, `sparse_only`, `hybrid_rrf`, and `hybrid_rrf_reranked` using `eval/retrieval_metrics.py` and `eval/retrieval_benchmark_dataset.json`. |

---

## 8. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **LLM-as-a-Judge** | Using a larger cloud model (RWTH-GPT, Gemini 2.5 Flash, Llama 3.3 70B) to evaluate outputs. | Provides automated, scalable semantic evaluation of synthesis quality. |
| **Faithfulness Score** | Ratio of statements in an answer that can be inferred directly from the context. | Core metric in Phase 6 ensuring reports do not contain hallucinated facts. |
| **Citation Precision** | Percentage of citation markers that accurately support the immediate preceding claim. | Ensures `[1]` and `[^chunk_id]` tags point to true source evidence. |
| **Unique Citations & Diversity** | Count and normalized spread (`min(unique / 5.0, 1.0)`) of verified cited sources. | Verifies multi-source synthesis breadth across the compiled report. |
| **Ragas** | Open-source evaluation framework for RAG triad, context precision/recall, and faithfulness. | Standardized report & section evaluation framework in `eval/ragas_evaluator.py`. |
| **Multi-Tier Fallback** | Cascading architecture trying primary API, then secondary, then mock heuristics. | Guarantees evaluation benchmarks never crash due to API rate limits. |
| **Gold Standard Dataset** | Hand-curated or frontier-distilled set of reference prompts and expected behaviors. | `eval/test_dataset.json` (25 complex research topics). |
| **Orthogonal Decomposition**| Breaking a topic into non-overlapping, independent research perspectives. | Evaluation dimension verifying search queries cover distinct angles. |
| **Mock Runner** | Deterministic model runner generating canned responses without GPU or APIs. | Enables instant unit testing of evaluation metrics in CI/CD environments. |
| **AST JSON Parser** | Parser extracting valid JSON objects from markdown text or raw string streams. | `extract_json_payload` ensuring tool calling scores reflect true syntax validity. |
