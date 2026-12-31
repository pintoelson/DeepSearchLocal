# Chapter 10 — Single-Turn Capability, Hybrid Retrieval & End-to-End Ragas Evaluation Suite

> **Progress:** `93% → 97%`  
> **Layer Role:** Benchmarks models at three granularities: (1) single-turn task competence (`--mode tasks`), (2) retrieval ablation (`dense` vs `sparse` vs `hybrid_rrf` vs `reranked`), and (3) full cyclic LangGraph execution (`--mode agent`) scored with section-level Ragas + deterministic citation precision.  
> **Prerequisites:** [03_rag_engine.md](./03_rag_engine.md), [04_agent_core.md](./04_agent_core.md), [05_agent_nodes.md](./05_agent_nodes.md), [09_finetuning_pipeline.md](./09_finetuning_pipeline.md)  
> **Downstream Consumers:** Benchmark scorecards under `eval/results/` and [11_verification_and_tests.md](./11_verification_and_tests.md).

---

## 1. Conceptual References

- **Two-Tier Evaluation & Judge Fallback Theory:** [eval/eval_jargon_explainer.md](../../eval/eval_jargon_explainer.md#L1-L208)
- **Ragas Triad & Section-Level Math:** [eval/ragas_jargon_explainer.md](../../eval/ragas_jargon_explainer.md#L1-L170)
- **Empirical RTX 3050 Model Comparison:** [eval/results/rtx3050_benchmarks/comparison_summary.md](../../eval/results/rtx3050_benchmarks/comparison_summary.md#L1-L38)

---

## 2. Ordered Reading Checklist

Read by evaluation tier:

1. [eval/__init__.py](../../eval/__init__.py#L1-L1) & Datasets: [eval/test_dataset_tasks.jsonl](../../eval/test_dataset_tasks.jsonl#L1-L10), [eval/retrieval_benchmark_dataset.json](../../eval/retrieval_benchmark_dataset.json#L1-L60), [eval/test_dataset.json](../../eval/test_dataset.json#L1-L252)
2. **Tier 1 & Single-Turn Tasks:** [eval/model_runner.py](../../eval/model_runner.py#L1-L285), [eval/metrics.py](../../eval/metrics.py#L1-L346), [eval/llm_judge.py](../../eval/llm_judge.py#L1-L373), [eval/chat.py](../../eval/chat.py#L1-L162)
3. **Retrieval Ablation:** [eval/retrieval_metrics.py](../../eval/retrieval_metrics.py#L1-L143), [eval/run_retrieval_benchmark.py](../../eval/run_retrieval_benchmark.py#L1-L380)
4. **End-to-End Agent + Ragas:** [eval/agent_harness.py](../../eval/agent_harness.py#L1-L439), [eval/ragas_adapters.py](../../eval/ragas_adapters.py#L1-L212), [eval/ragas_evaluator.py](../../eval/ragas_evaluator.py#L1-L552)
5. **Unified CLI Runner:** [eval/run_benchmark.py](../../eval/run_benchmark.py#L1-L1111)

---

## 3. Evaluation Architecture Across Modes

```mermaid
flowchart TD
    CLI["eval/run_benchmark.py"] -->|"--mode tasks"| TMode["Single-Turn Runner<br/>Ollama / HF (shared PEFT toggle) / Mock"]
    TMode --> Det1["eval/metrics.py<br/>JSON AST, [^chunk] precision, Jaccard"]
    TMode --> Judge1["eval/llm_judge.py<br/>RWTH-GPT -> Gemini -> OpenRouter -> Mock"]

    RetCLI["eval/run_retrieval_benchmark.py"] --> RetModes["4 Modes on :memory: Qdrant<br/>dense_only | sparse_only | hybrid_rrf | +rerank"]
    RetModes --> RetMetrics["eval/retrieval_metrics.py<br/>MRR, Hit@K, Recall@K, Prec@K, NDCG@K"]

    CLI -->|"--mode agent"| Harness["eval/agent_harness.py<br/>DeepSearchAgentHarness<br/>(captures section_records & snapshots)"]
    Harness --> Ragas["eval/ragas_evaluator.py<br/>Section Ragas + Compiled Citation Check"]
    Ragas --> Adapters["eval/ragas_adapters.py<br/>Cloud Judge + CPU FastEmbedRagasEmbeddings"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 Datasets: `test_dataset_tasks.jsonl`, `retrieval_benchmark_dataset.json`, `test_dataset.json`

- **[eval/test_dataset_tasks.jsonl](../../eval/test_dataset_tasks.jsonl):** 20 single-turn prompts (`decomp-01..05`, `tool-01..05`, synthesis, reflection) carrying expected tools/chunks/aspects.
- **[eval/retrieval_benchmark_dataset.json](../../eval/retrieval_benchmark_dataset.json) (1,346L):** Self-contained corpus of 94 curated `DocumentChunk` records (including same-domain hard-negative distractors) plus 60 categorized queries (`lexical`, `conceptual`, `mixed`, `multi_aspect`) with graded `ground_truth_relevance` maps (`{chunk_id: grade}`).
- **[eval/test_dataset.json](../../eval/test_dataset.json) (252L):** 25 cross-domain reference-free deep research topics (`bench-01`..`bench-25`) with `expected_key_aspects` (covering ML systems, batteries, security, biotech, cryptography, etc.).

---

### 4.2 Single-Turn Runners, Metrics, Pairwise Judges & Interactive Chat

- **[eval/model_runner.py](../../eval/model_runner.py) (285L):** (`GenerationResult` at `L15-L22`, `BaseModelRunner` at `L25-L36`)
  - `OllamaRunner` (`L39-L101`): Queries `/api/chat` (`stream=False`), computing tokens/sec from Ollama's nanosecond `eval_duration` when available (`L89-L93`).
  - `HuggingFaceRunner` (`L104-L221`): Loads 4-bit NF4 base weights + optional PEFT LoRA adapter. **VRAM-Sharing Optimization (`L125-L128`, `L189-L198`):** Accepts `shared_model` / `shared_tokenizer` and uses `with self.model.disable_adapter():` when `enable_adapter=False`, letting `run_benchmark.py` compare Base vs. Fine-Tuned inside a single 6 GB VRAM allocation!
  - `MockRunner` (`L224-L285`): Simulates realistic fine-tuned (`[^chunk_id]`, clean JSON) vs. base (`[1]`, chatty text) outputs for CI.

- **[eval/metrics.py](../../eval/metrics.py) (346L):**
  - `extract_json_payload` (`L15-L46`): 3-stage parser (direct -> fenced block -> outermost `{...}`).
  - `evaluate_tool_calling` (`L49-L114`): Checks DeepSearch (`{"tool": ..., "arguments": ...}`), OpenAI (`{"name": ..., "parameters": ...}`), and tool-keyed top-level schemas, scoring `1.0` / `0.8` / `0.5` / `0.2` / `0.0`.
  - `evaluate_grounded_synthesis` (`L127-L193`): Checks `[^chunk_id]` tags against `context_chunks`, computing `citation_precision`, `chunk_coverage`, `citation_density` (per 100 words), and giving `0.25` fallback credit if a base model used `[1]`/`[chunk_id]` brackets instead of `[^chunk_id]`.
  - `extract_queries_from_text` (`L201-L242`), `calculate_query_diversity` (`L245-L262`), & `evaluate_query_decomposition` (`L265-L293`): Extract queries from JSON or numbered/bulleted lines and compute pairwise word-Jaccard distance paired with `[target_min=3, target_max=5]` count compliance.
  - `evaluate_gap_reflection` (`L301-L346`): Checks gap keywords, follow-up query indicators, and 4+-char keyword overlap against `expected_gaps`.

- **[eval/llm_judge.py](../../eval/llm_judge.py) (373L):**
  - Extends `BaseJudge` (`L16-L28`) across `RWTHGPTJudge` (default `gpt-6-luna` with `reasoning_effort="low"` and HTTP 429 rollover to `mistralai-mistral-small-4-119b` at `L160-L166`), `GeminiJudge` (`gemini-2.5-flash` with `responseMimeType: "application/json"`), `OpenRouterJudge`, `MockJudge`, and cascading `FallbackJudge` (`L294-L338`) plus regex-backed `_parse_judge_json` (`L341-L373`).

- **[eval/chat.py](../../eval/chat.py) (162L):** Interactive Rich terminal REPL routing `main()` (`L145-L158`) to `chat_ollama` (`L11-L60`, streaming NDJSON `/api/chat`) and `chat_huggingface` (`L63-L142`, 4-bit NF4 + `TextStreamer`, toggling `--model ft` vs `base`).

---

### 4.3 Retrieval Ablation (`retrieval_metrics.py` & `run_retrieval_benchmark.py`)

- **[eval/retrieval_metrics.py](../../eval/retrieval_metrics.py) (143L):** Standard IR metrics (`calculate_hit_rate`, `calculate_recall_at_k`, `calculate_precision_at_k`, `calculate_mrr`, `calculate_dcg_at_k`, `calculate_ndcg_at_k`) aggregated by `evaluate_retrieval_result` across `K in (1, 3, 5, 10, 15)`.
- **[eval/run_retrieval_benchmark.py](../../eval/run_retrieval_benchmark.py) (396L):** `load_retrieval_dataset` (`L40-L46`) loads corpus/queries, `prepare_benchmark_collection` (`L49-L69`) indexes chunks into `EphemeralVectorStore(use_memory=True)` (`L278`), and `run_benchmark_for_mode` (`L72-L177`) warms up the retriever/reranker before timing all 4 modes (`dense_only`, `sparse_only`, `hybrid_rrf`, `hybrid_rrf_reranked`) under identical conditions, measuring `mean_ms`, `p50_ms`, `p95_ms` and category breakdowns before `format_markdown_report` (`L180-L266`) writes data-driven JSON/Markdown reports under `<output-dir>/latest_retrieval.*`.
- **[eval/import_beir_subset.py](../../eval/import_beir_subset.py) (170L) & [eval/validate_retrieval_dataset.py](../../eval/validate_retrieval_dataset.py) (101L):** Convert public BEIR benchmarks (e.g., `scifact`) into the shared retrieval JSON schema and validate corpus/query integrity prior to benchmarking.

---

### 4.4 Agent Harness & Native Ragas Engine

- **[eval/agent_harness.py](../../eval/agent_harness.py) (439L):**
  - `AgentTargetConfig` (`L31-L42`), `parse_target_spec` (`L45-L60`), & `build_target_llm` (`L63-L106`): Parse specs like `'base:ollama:qwen2.5:3b'` or `'mock'` into `AgentLLM` instances across `ollama`, `rwth-gpt`, `openrouter`, `gemini`, and custom OpenAI-compatible endpoints.
  - `_extract_retrieved_context_texts` (`L150-L161`), `_is_chunk_cited` (`L164-L169`), & `_build_section_records` (`L172-L194`): Pair each section draft with its `section_contexts[title]`, **sorting cited chunks (`[^chunk_id]` or 8-char prefix) ahead of uncited chunks** (`L182-L187`) so Ragas context truncation never drops an actually cited passage!
  - `DeepSearchAgentHarness._execute_graph` (`L268-L302`): Supports `--checkpoint-iters` by switching from `graph.ainvoke` to `graph.astream(..., stream_mode="updates")` + `_apply_state_update`, capturing `_build_iteration_snapshot` immediately after `"synthesis"` runs at target iteration numbers.
  - `_run_mock_graph` (`L378-L439`): Runs the real compiled LangGraph graph with mocked `web_search` / `fetch_page_markdown` and `MockAgentLLM` (`_build_mock_agent_llm` at `L109-L147`). *(Note: `ScoredChunk(...)` at `L402`, `L406-L412` passes legacy `hybrid_score`/`dense_score`/`sparse_score` kwargs ignored by Pydantic v2's `ScoredChunk` schema.)*

- **[eval/ragas_adapters.py](../../eval/ragas_adapters.py) (212L):**
  - `JudgeConfig` (`L29-L40`), `_clean_api_key` (`L43-L47`), & `resolve_judge_configs` (`L50-L130`): Clean env keys and resolve available judge APIs in priority order (`RWTH-GPT` `qwen3.8-27b` -> `Gemini` `gemini-2.5-flash` -> `OpenRouter` `llama-3.3-70b-instruct`), or insert `ollama` first if explicitly requested.
  - `build_ragas_llm` (`L133-L174`): Wraps `AsyncOpenAI` inside `ragas.llms.llm_factory(..., adapter="instructor")`. Caps OpenRouter `max_tokens` at `2048` (`L149-L150`) and sets `reasoning_effort = "none"` for Gemini `2.5` models (`L164-L165`) so reasoning tokens don't starve Ragas JSON generation!
  - `FastEmbedRagasEmbeddings` (`L177-L212`): Adapts `CPUEmbeddingPipeline` to Ragas `BaseRagasEmbedding`, running async calls via `asyncio.to_thread(...)` (`L200`, `L212`) with zero GPU VRAM cost.

- **[eval/ragas_evaluator.py](../../eval/ragas_evaluator.py) (552L):** (`RagasEvaluator` at `L161-L552`)
  - `_safe_float` (`L40-L50`), `_mean_defined` (`L53-L57`), & `_compute_composite_score` (`L60-L87`): Weighted score (`0.30` Faithfulness + `0.25` Answer Relevancy + `0.15` Context Precision + `0.10` Citation Precision + `0.10` Citation Diversity + `0.10` Unmatched Citations cleanliness `1 / (1 + unmatched_citations)`), renormalizing dynamically over non-`None` metrics.
  - `_compute_deterministic_metrics` (`L82-L134`): Evaluates draft `[^chunk_id]` tags via `evaluate_grounded_synthesis`. When `citation_map` is supplied (compiled report), scores `[N]` markers **plus any leftover `[^tag]` orphan markers** (`total_refs = len(compiled_nums) + remaining_draft_tags`, `unmatched_citations = len(invalid_nums) + remaining_draft_tags` at `L104-L113`) so untouched hallucinated tags penalize `citation_precision`!
  - `apreflight_judge` (`L213-L235`) & `_score_metric_safe` (`L266-L325`): Preflight pings `_JudgePing(ok: bool)` before running full benchmarks. On HTTP 429s, sleeps `(15s, 30s, 60s, 120s)`; on timeouts, retries twice after `5s`; on auth/quota errors (`401/402/403/404/credits`), rotates fallback **only when `allow_fallback=True`** (otherwise fails loudly so silent judge failures never masquerade as missing data).
  - `_truncate_contexts` (`L137-L151`) & `aevaluate_section_samples` (`L326-L405`): Truncate per-section contexts to `max_chunks=12` (`max_chars=1800`) and evaluate `Faithfulness`, `AnswerRelevancy(strictness=2)`, and `ContextPrecisionWithoutReference`.
  - `evaluate` (`L510-L538`): Sync wrapper spawning a single-worker `ThreadPoolExecutor` if already inside an active event loop (`L532-L537`).

---

### 4.5 [eval/run_benchmark.py](../../eval/run_benchmark.py) (1,111 lines)

Unified CLI entrypoint driving both single-turn `--mode tasks` (`L52-L384`) and end-to-end `--mode agent` (`L392-L1021`).

- **`--mode tasks` (`L52-L384`):** `load_benchmark_dataset` (`L52-L83`) expands task items, `run_benchmarks` (`L111-L259`) connects to Ollama/Mock/HuggingFace (reusing `shared_model` + `disable_adapter()` at `L153-L167`), scores each sample via `evaluate_task_response` (`L86-L108`) + `FallbackJudge`, summarizes via `aggregate_metrics` (`L262-L327`), `print_terminal_summary` (`L330-L354`), and `generate_markdown_report` (`L357-L384`), writing `benchmark_results_*.json`, `benchmark_report_*.md`, and `latest.*`.
- **`--mode agent` (`L392-L1021`):**
  - `load_agent_dataset` (`L392-L403`) loads the 25-topic suite and `main` (`L1024-L1101`) dispatches `run_agent_benchmarks` / `_run_agent_benchmark_async` (`L853-L1021`), calling `apreflight_judge()` before invoking the agent (`L872-L874`).
  - `_load_agent_checkpoint` (`L783-L799`) reads JSONL records persisted per `(target.label, topic_id)` so interrupted multi-hour runs resume cleanly via `--resume-from`.
  - `_parse_checkpoint_iters` (`L935-L940`) & `_evaluate_iteration_checkpoints` (`L802-L850`): Score snapshots captured at `--checkpoint-iters` (e.g. `0,1,3,5`), carrying forward earlier metrics (`carried_forward: True`, footnoted with `*` in Markdown) if a topic converged and exited early!
  - `aggregate_agent_results` (`L422-L509`), `_avg_metric` (`L406-L419`), `_fmt` (`L512-L513`), `_has_reference_metrics` (`L516-L525`), `_compute_column_best_values` (`L564-L586`), `print_agent_summary` (`L595-L634`), `_render_scorecard_table_rows` (`L637-L670`), `_extract_iter_metric_value` (`L673-L677`), and `generate_agent_markdown_report` (`L680-L780`): Aggregate metrics across targets/iterations, render compact progression delta and full scorecard tables, and highlight column winners (`max` for quality/citation metrics, `min` for `Unmatched Citations` and `Avg Time (s)`) via Rich `[bold green]` in terminal and `**...** ★` in Markdown.

---

### 4.6 Checked-In Benchmark Snapshots (`eval/results/`)

Checked-in outputs freeze baseline and progression runs for reproducibility:
- **RTX 3050 Model Comparison ([`rtx3050_benchmarks/comparison_summary.md`](../../eval/results/rtx3050_benchmarks/comparison_summary.md#L1-L38)):** Paired with single-model transcripts [`deepsearch-3b_latest.md`](../../eval/results/rtx3050_benchmarks/deepsearch-3b_latest.md), [`qwen2.5_3b.md`](../../eval/results/rtx3050_benchmarks/qwen2.5_3b.md), and [`qwen3.5_4b.md`](../../eval/results/rtx3050_benchmarks/qwen3.5_4b.md).
- **Single-Turn Task Snapshots:** [`benchmark_report_20261027_105627.md`](../../eval/results/benchmark_report_20261027_105627.md), [`benchmark_results_20261027_105627.json`](../../eval/results/benchmark_results_20261027_105627.json), [`latest.md`](../../eval/results/latest.md), [`latest.json`](../../eval/results/latest.json).
- **Retrieval Ablation Snapshots (Primary — BEIR SciFact):** [`beir_scifact/latest_retrieval.md`](../../eval/results/beir_scifact/latest_retrieval.md), [`beir_scifact/latest_retrieval.json`](../../eval/results/beir_scifact/latest_retrieval.json), [`beir_scifact/retrieval_benchmark_20261231_141909.md`](../../eval/results/beir_scifact/retrieval_benchmark_20261231_141909.md).
- **Retrieval Ablation Snapshots (Secondary — Internal Diagnostic):** [`retrieval_benchmark_20261231_135218.md`](../../eval/results/retrieval_benchmark_20261231_135218.md), [`retrieval_benchmark_20261231_135218.json`](../../eval/results/retrieval_benchmark_20261231_135218.json), [`latest_retrieval.md`](../../eval/results/latest_retrieval.md), [`latest_retrieval.json`](../../eval/results/latest_retrieval.json).
- **End-to-End Agent Ragas Snapshots:** [`agent_ragas_report_20261129_170409.md`](../../eval/results/agent_ragas_report_20261129_170409.md), [`agent_ragas_results_20261129_170409.json`](../../eval/results/agent_ragas_results_20261129_170409.json), [`latest_agent_ragas.md`](../../eval/results/latest_agent_ragas.md), [`latest_agent_ragas.json`](../../eval/results/latest_agent_ragas.json).

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 10 (Evaluation & Ragas Benchmark Suite)** in `DeepSearchLocal`. Read `eval/model_runner.py`, `eval/agent_harness.py`, `eval/ragas_adapters.py`, `eval/ragas_evaluator.py`, and `eval/run_benchmark.py`. Walk me through: (1) how `HuggingFaceRunner` compares Base vs Fine-Tuned models inside 6 GB VRAM, (2) why `aevaluate_report` runs Ragas at section granularity and how `_compute_deterministic_metrics` penalizes untouched `[^tag]` orphans, and (3) how `--checkpoint-iters` and `--resume-from` track iterative convergence. Quiz me with 3 questions afterwards.

### Self-Check Questions

1. **Why does `_build_section_records` in `eval/agent_harness.py` sort cited chunks before uncited chunks ahead of Ragas evaluation?**
   <details>
   <summary>Answer</summary>
   <code>aevaluate_section_samples</code> caps each section's contexts at <code>max_chunks=12</code> across iterations. Putting actually cited chunks first ensures truncation never hides the exact chunk supporting a cited claim, which would falsely depress <code>Faithfulness</code>.
   </details>

2. **How does `_compute_deterministic_metrics` treat an untouched `[^deadbeef]` tag inside a compiled report that already has a `citation_map`?**
   <details>
   <summary>Answer</summary>
   Lines 104–113 count both compiled <code>[N]</code> markers and leftover <code>[^tag]</code> markers inside <code>total_refs</code>, adding leftover draft tags to <code>unmatched_citations</code> and lowering <code>citation_precision</code>.
   </details>

3. **Why does `build_ragas_llm` pass `reasoning_effort = "none"` when `provider == "gemini"` and `"2.5"` is in the model name?**
   <details>
   <summary>Answer</summary>
   Gemini 2.5 Flash otherwise spends output tokens on hidden thinking/reasoning, truncating or starving the structured JSON responses required by Ragas Instructor adapters.
   </details>
