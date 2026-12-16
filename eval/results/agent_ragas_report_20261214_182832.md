# DeepSearch-Local: Section-Level Ragas Agent Benchmark Report
**Date:** 2026-12-14 19:10:18  
**Total Evaluated Runs:** 20

## 1. Section-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 5 | 0.840 | 0.760 | 0.901 | 0.775 | 0.400 | 2.6 | 0.786 | 364.3 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | 0.942 | 0.819 | **1.000** ★ | 0.986 | 1.200 | 3.8 | 0.874 | 565.6 |
| **finetuned (ollama:deepsearch-3b:latest)** | 5 | 0.946 | 0.790 | 0.968 | 0.838 | 35.000 | 4.4 | 0.838 | 338.9 |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | **0.953** ★ | **0.824** ★ | 0.964 | **1.000** ★ | **0.000** ★ | **5.4** ★ | **0.933** ★ | **291.2** ★ |

## 2. Iteration Progression Delta (Compact)

| Target Model | Metric | Iter 1 | Iter 3 | Δ (1→3) |
| :--- | :--- | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | Composite | 0.715 | 0.788 | +0.072 |
|  | Sec. Faithfulness | 0.782 | 0.779 | -0.003 |
|  | Sec. Ans. Relevancy | 0.679 | 0.750 | +0.070 |
|  | Sec. Ctx Precision | 0.865 | 0.910 | +0.045 |
| **qwen3.5 (ollama:qwen3.5:4b)** | Composite | 0.727 | 0.891* | +0.164 |
|  | Sec. Faithfulness | 0.957 | 0.916* | -0.041 |
|  | Sec. Ans. Relevancy | 0.769 | 0.825* | +0.056 |
|  | Sec. Ctx Precision | 0.995 | 1.000* | +0.005 |
| **finetuned (ollama:deepsearch-3b:latest)** | Composite | 0.856 | 0.814 | -0.042 |
|  | Sec. Faithfulness | 0.914 | 0.933 | +0.019 |
|  | Sec. Ans. Relevancy | 0.767 | 0.763 | -0.003 |
|  | Sec. Ctx Precision | 0.975 | 0.931 | -0.044 |
| **cloud (rwth-gpt:gpt-oss-120b)** | Composite | 0.930 | 0.927* | -0.003 |
|  | Sec. Faithfulness | 0.935 | 0.951* | +0.015 |
|  | Sec. Ans. Relevancy | 0.824 | 0.799* | -0.025 |
|  | Sec. Ctx Precision | 0.955 | 0.946* | -0.009 |

*\*Includes topics that converged early and carried forward their final iteration's scores.*

## 3. Full Metrics by Iteration

### Iteration 1

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 4 | 0.782 | 0.679 | 0.865 | 0.487 | 0.250 | 3.2 | 0.715 | 250.1 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | **0.957** ★ | 0.769 | **0.995** ★ | 0.778 | 1.600 | 6.6 | 0.727 | 267.7 |
| **finetuned (ollama:deepsearch-3b:latest)** | 4 | 0.914 | 0.767 | 0.975 | 0.954 | 2.000 | **9.5** ★ | 0.856 | **172.9** ★ |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | 0.935 | **0.824** ★ | 0.955 | **1.000** ★ | **0.000** ★ | 9.4 | **0.930** ★ | 194.4 |

### Iteration 3

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 4 | 0.779 | 0.750 | 0.910 | 0.750 | **0.000** ★ | 3.5 | 0.788 | 413.9 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | 0.916\* | **0.825\*** ★ | **1.000\*** ★ | 0.985\* | 1.200\* | 9.6\* | 0.891\* | 537.8\* |
| **finetuned (ollama:deepsearch-3b:latest)** | 4 | 0.933 | 0.763 | 0.931 | 0.795 | 43.750 | **13.0** ★ | 0.814 | 399.9 |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | **0.951\*** ★ | 0.799\* | 0.946\* | **1.000\*** ★ | **0.000\*** ★ | 9.2\* | **0.927\*** ★ | **287.4\*** ★ |


## 4. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 550.05s | **Iterations:** 3 | **Citations:** 3
- **Scores:** SecFaithfulness=0.808, SecAnswerRelevancy=0.685, SecContextPrecision=0.750, CitationPrecision=0.909, UnmatchedCitations=1, CitationDiversity=0.600, Composite=0.727

### 2. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 165.44s | **Iterations:** 1 | **Citations:** 3
- **Scores:** SecFaithfulness=0.977, SecAnswerRelevancy=0.822, SecContextPrecision=1.000, CitationPrecision=0.964, UnmatchedCitations=1, CitationDiversity=0.600, Composite=0.855

### 3. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 339.87s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.756, SecAnswerRelevancy=0.827, SecContextPrecision=0.916, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.811

### 4. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 385.98s | **Iterations:** 3 | **Citations:** 0
- **Scores:** SecFaithfulness=0.879, SecAnswerRelevancy=0.754, SecContextPrecision=1.000, CitationPrecision=0.000, UnmatchedCitations=0, CitationDiversity=0.000, Composite=0.702

### 5. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 380.02s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.777, SecAnswerRelevancy=0.711, SecContextPrecision=0.839, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.837

### 6. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 804.48s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=0.923, SecAnswerRelevancy=0.811, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.910

### 7. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 209.34s | **Iterations:** 3 | **Citations:** 3
- **Scores:** SecFaithfulness=0.833, SecAnswerRelevancy=0.860, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.600, Composite=0.875

### 8. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 827.74s | **Iterations:** 3 | **Citations:** 3
- **Scores:** SecFaithfulness=0.976, SecAnswerRelevancy=0.850, SecContextPrecision=1.000, CitationPrecision=0.971, UnmatchedCitations=3, CitationDiversity=0.600, Composite=0.837

### 9. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 498.07s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=1.000, SecAnswerRelevancy=0.757, SecContextPrecision=1.000, CitationPrecision=0.988, UnmatchedCitations=1, CitationDiversity=0.800, Composite=0.868

### 10. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 488.43s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.978, SecAnswerRelevancy=0.818, SecContextPrecision=1.000, CitationPrecision=0.969, UnmatchedCitations=2, CitationDiversity=1.000, Composite=0.878

### 11. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 344.52s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.924, SecAnswerRelevancy=0.799, SecContextPrecision=1.000, CitationPrecision=0.982, UnmatchedCitations=1, CitationDiversity=1.000, Composite=0.875

### 12. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 620.55s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.922, SecAnswerRelevancy=0.799, SecContextPrecision=0.842, CitationPrecision=0.375, UnmatchedCitations=165, CitationDiversity=1.000, Composite=0.741

### 13. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 282.27s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.956, SecAnswerRelevancy=0.863, SecContextPrecision=1.000, CitationPrecision=0.889, UnmatchedCitations=7, CitationDiversity=1.000, Composite=0.854

### 14. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 352.42s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=0.976, SecAnswerRelevancy=0.637, SecContextPrecision=1.000, CitationPrecision=0.946, UnmatchedCitations=2, CitationDiversity=0.800, Composite=0.810

### 15. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 94.84s | **Iterations:** 1 | **Citations:** 3
- **Scores:** SecFaithfulness=0.954, SecAnswerRelevancy=0.852, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.600, Composite=0.909

### 16. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 266.89s | **Iterations:** 2 | **Citations:** 6
- **Scores:** SecFaithfulness=0.984, SecAnswerRelevancy=0.809, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.947

### 17. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 253.39s | **Iterations:** 2 | **Citations:** 4
- **Scores:** SecFaithfulness=0.936, SecAnswerRelevancy=0.835, SecContextPrecision=0.967, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.914

### 18. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 317.62s | **Iterations:** 3 | **Citations:** 6
- **Scores:** SecFaithfulness=0.958, SecAnswerRelevancy=0.778, SecContextPrecision=0.931, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.921

### 19. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 387.38s | **Iterations:** 3 | **Citations:** 6
- **Scores:** SecFaithfulness=0.995, SecAnswerRelevancy=0.810, SecContextPrecision=0.983, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.948

### 20. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 230.53s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.895, SecAnswerRelevancy=0.889, SecContextPrecision=0.940, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.932
