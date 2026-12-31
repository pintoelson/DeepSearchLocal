# DeepSearch-Local: Section-Level Ragas Agent Benchmark Report
**Date:** 2026-12-18 16:52:09  
**Total Evaluated Runs:** 20

## 1. Section-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 5 | 0.835 | 0.753 | 0.901 | 0.600 | **0.000** ★ | 1.2 | 0.650 | 402.2 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | **0.960** ★ | 0.808 | 0.981 | 0.999 | 0.200 | 4.6 | 0.911 | 444.7 |
| **finetuned (ollama:deepsearch-3b:latest)** | 5 | 0.844 | 0.749 | 0.924 | 0.808 | 37.000 | 3.0 | 0.761 | **296.2** ★ |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | 0.940 | **0.840** ★ | **0.994** ★ | **1.000** ★ | **0.000** ★ | **5.8** ★ | **0.925** ★ | 341.9 |

## 2. Iteration Progression Delta (Compact)

| Target Model | Metric | Iter 1 | Iter 3 | Δ (1→3) |
| :--- | :--- | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | Composite | 0.554 | 0.657* | +0.103 |
|  | Sec. Faithfulness | 0.890 | 0.853* | -0.036 |
|  | Sec. Ans. Relevancy | 0.719 | 0.753* | +0.034 |
|  | Sec. Ctx Precision | 0.940 | 0.907* | -0.033 |
| **qwen3.5 (ollama:qwen3.5:4b)** | Composite | 0.915 | 0.927 | +0.012 |
|  | Sec. Faithfulness | 0.964 | 0.959 | -0.004 |
|  | Sec. Ans. Relevancy | 0.806 | 0.807 | +0.001 |
|  | Sec. Ctx Precision | 0.975 | 0.983 | +0.008 |
| **finetuned (ollama:deepsearch-3b:latest)** | Composite | 0.787 | 0.786 | -0.002 |
|  | Sec. Faithfulness | 0.816 | 0.903 | +0.088 |
|  | Sec. Ans. Relevancy | 0.748 | 0.752 | +0.004 |
|  | Sec. Ctx Precision | 0.810 | 0.837 | +0.027 |
| **cloud (rwth-gpt:gpt-oss-120b)** | Composite | 0.943 | 0.937 | -0.006 |
|  | Sec. Faithfulness | 0.949 | 0.934 | -0.015 |
|  | Sec. Ans. Relevancy | 0.846 | 0.835 | -0.011 |
|  | Sec. Ctx Precision | 0.980 | 0.988 | +0.007 |

*\*Includes topics that converged early and carried forward their final iteration's scores.*

## 3. Full Metrics by Iteration

### Iteration 1

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 5 | 0.890 | 0.719 | 0.940 | 0.400 | **0.000** ★ | 1.2 | 0.554 | 251.7 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | **0.964** ★ | 0.806 | 0.975 | 0.998 | 0.200 | 7.0 | 0.915 | 241.0 |
| **finetuned (ollama:deepsearch-3b:latest)** | 5 | 0.816 | 0.748 | 0.810 | 0.960 | 1.400 | 6.4 | 0.787 | **145.0** ★ |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | 0.949 | **0.846** ★ | **0.980** ★ | **1.000** ★ | **0.000** ★ | **11.0** ★ | **0.943** ★ | 176.5 |

### Iteration 3

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 5 | 0.853\* | 0.753\* | 0.907\* | 0.600\* | **0.000\*** ★ | 1.6\* | 0.657\* | 401.4\* |
| **qwen3.5 (ollama:qwen3.5:4b)** | 5 | **0.959** ★ | 0.807 | 0.983 | 0.999 | 0.200 | 11.0 | 0.927 | 444.6 |
| **finetuned (ollama:deepsearch-3b:latest)** | 5 | 0.903 | 0.752 | 0.837 | 0.803 | 37.000 | **43.0** ★ | 0.786 | **296.2** ★ |
| **cloud (rwth-gpt:gpt-oss-120b)** | 5 | 0.934 | **0.835** ★ | **0.988** ★ | **1.000** ★ | **0.000** ★ | 10.6 | **0.937** ★ | 341.9 |


## 4. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 418.46s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.831, SecAnswerRelevancy=0.789, SecContextPrecision=0.917, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.824

### 2. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 522.19s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.886, SecAnswerRelevancy=0.842, SecContextPrecision=0.958, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.860

### 3. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 311.53s | **Iterations:** 3 | **Citations:** 0
- **Scores:** SecFaithfulness=0.720, SecAnswerRelevancy=0.592, SecContextPrecision=0.854, CitationPrecision=0.000, UnmatchedCitations=0, CitationDiversity=0.000, Composite=0.350

### 4. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 300.68s | **Iterations:** 2 | **Citations:** 2
- **Scores:** SecFaithfulness=0.937, SecAnswerRelevancy=0.780, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.866

### 5. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 458.37s | **Iterations:** 3 | **Citations:** 0
- **Scores:** SecFaithfulness=0.802, SecAnswerRelevancy=0.761, SecContextPrecision=0.775, CitationPrecision=0.000, UnmatchedCitations=0, CitationDiversity=0.000, Composite=0.350

### 6. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 352.7s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.929, SecAnswerRelevancy=0.659, SecContextPrecision=0.903, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.879

### 7. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 479.64s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=0.992, SecAnswerRelevancy=0.834, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.936

### 8. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 468.15s | **Iterations:** 3 | **Citations:** 7
- **Scores:** SecFaithfulness=0.993, SecAnswerRelevancy=0.874, SecContextPrecision=1.000, CitationPrecision=0.994, UnmatchedCitations=1, CitationDiversity=1.000, Composite=0.916

### 9. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 447.63s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.919, SecAnswerRelevancy=0.804, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.927

### 10. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 475.19s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.968, SecAnswerRelevancy=0.871, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.898

### 11. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 324.06s | **Iterations:** 3 | **Citations:** 3
- **Scores:** SecFaithfulness=0.863, SecAnswerRelevancy=0.798, SecContextPrecision=0.978, CitationPrecision=0.926, UnmatchedCitations=4, CitationDiversity=0.600, Composite=0.778

### 12. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 191.51s | **Iterations:** 3 | **Citations:** 1
- **Scores:** SecFaithfulness=0.677, SecAnswerRelevancy=0.634, SecContextPrecision=0.835, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.200, Composite=0.707

### 13. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 347.49s | **Iterations:** 3 | **Citations:** 5
- **Scores:** SecFaithfulness=0.952, SecAnswerRelevancy=0.804, SecContextPrecision=0.937, CitationPrecision=0.952, UnmatchedCitations=2, CitationDiversity=1.000, Composite=0.856

### 14. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 255.01s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.861, SecAnswerRelevancy=0.695, SecContextPrecision=0.875, CitationPrecision=0.977, UnmatchedCitations=1, CitationDiversity=0.400, Composite=0.751

### 15. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 363.12s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=0.870, SecAnswerRelevancy=0.810, SecContextPrecision=0.997, CitationPrecision=0.183, UnmatchedCitations=178, CitationDiversity=0.800, Composite=0.712

### 16. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 382.39s | **Iterations:** 3 | **Citations:** 6
- **Scores:** SecFaithfulness=0.905, SecAnswerRelevancy=0.842, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.932

### 17. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 329.66s | **Iterations:** 3 | **Citations:** 4
- **Scores:** SecFaithfulness=0.995, SecAnswerRelevancy=0.833, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.937

### 18. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 309.5s | **Iterations:** 3 | **Citations:** 10
- **Scores:** SecFaithfulness=0.970, SecAnswerRelevancy=0.882, SecContextPrecision=0.974, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.958

### 19. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 533.93s | **Iterations:** 3 | **Citations:** 7
- **Scores:** SecFaithfulness=0.881, SecAnswerRelevancy=0.813, SecContextPrecision=0.994, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=1.000, Composite=0.917

### 20. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *cloud (rwth-gpt:gpt-oss-120b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 154.02s | **Iterations:** 3 | **Citations:** 2
- **Scores:** SecFaithfulness=0.950, SecAnswerRelevancy=0.832, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.400, Composite=0.883
