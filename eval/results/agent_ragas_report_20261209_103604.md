# DeepSearch-Local: Section-Level Ragas Agent Benchmark Report
**Date:** 2026-12-09 14:51:30  
**Total Evaluated Runs:** 9

## 1. Section-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 3 | 0.793 | 0.742 | 0.749 | 0.985 | 0.333 | 3.7 | **0.784** | 430.1 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 3 | 0.948 | 0.840 | 0.986 | 0.987 | 1.000 | 5.0 | **0.928** | 765.1 |
| **finetuned (ollama:deepsearch-3b:latest)** | 3 | 0.891 | 0.823 | 0.988 | 0.911 | 7.000 | 4.0 | **0.877** | 446.9 |

## 2. Iteration Progression Delta (Compact)

| Target Model | Metric | Iter 0 | Iter 1 | Iter 3 | Iter 5 | Δ (0→5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | Composite | 0.813 | 0.814 | 0.806 | 0.812 | -0.001 |
|  | Sec. Faithfulness | 0.895 | 0.795 | 0.797 | 0.780 | -0.115 |
|  | Sec. Ans. Relevancy | 0.694 | 0.695 | 0.647 | 0.700 | +0.006 |
|  | Sec. Ctx Precision | 0.841 | 0.878 | 0.766 | 0.757 | -0.084 |
| **qwen3.5 (ollama:qwen3.5:4b)** | Composite | 0.754 | 0.929 | 0.940 | 0.933 | +0.178 |
|  | Sec. Faithfulness | 0.671 | 0.923 | 0.945 | 0.931 | +0.260 |
|  | Sec. Ans. Relevancy | 0.633 | 0.844 | 0.842 | 0.842 | +0.208 |
|  | Sec. Ctx Precision | 0.882 | 0.991 | 1.000 | 0.986 | +0.104 |
| **finetuned (ollama:deepsearch-3b:latest)** | Composite | 0.592 | 0.878 | 0.886 | 0.921 | +0.329 |
|  | Sec. Faithfulness | 0.891 | 0.856 | 0.844 | 0.924 | +0.033 |
|  | Sec. Ans. Relevancy | 0.802 | 0.788 | 0.786 | 0.833 | +0.031 |
|  | Sec. Ctx Precision | 0.940 | 0.877 | 0.974 | 0.983 | +0.043 |

## 3. Full Metrics by Iteration

### Iteration 0

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 3 | 0.895 | 0.694 | 0.841 | 1.000 | 0.000 | 3.3 | **0.813** | 107.2 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 3 | 0.671 | 0.633 | 0.882 | 0.987 | 0.667 | 5.7 | **0.754** | 135.3 |
| **finetuned (ollama:deepsearch-3b:latest)** | 3 | 0.891 | 0.802 | 0.940 | 0.667 | 0.000 | 3.3 | **0.592** | 70.1 |

### Iteration 1

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 3 | 0.795 | 0.695 | 0.878 | 1.000 | 0.000 | 5.3 | **0.814** | 186.2 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 3 | 0.923 | 0.844 | 0.991 | 0.963 | 1.667 | 9.0 | **0.929** | 249.3 |
| **finetuned (ollama:deepsearch-3b:latest)** | 3 | 0.856 | 0.788 | 0.877 | 1.000 | 0.000 | 6.3 | **0.878** | 142.6 |

### Iteration 3

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 3 | 0.797 | 0.647 | 0.766 | 1.000 | 0.000 | 6.3 | **0.806** | 312.4 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 3 | 0.945 | 0.842 | 1.000 | 0.986 | 1.000 | 9.7 | **0.940** | 498.5 |
| **finetuned (ollama:deepsearch-3b:latest)** | 3 | 0.844 | 0.786 | 0.974 | 0.980 | 1.667 | 9.7 | **0.886** | 250.7 |

### Iteration 5

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Unmatched Citations | Unique Citations | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5 (ollama:qwen2.5:3b)** | 3 | 0.780 | 0.700 | 0.757 | 1.000 | 0.000 | 6.3 | **0.812** | 430.0 |
| **qwen3.5 (ollama:qwen3.5:4b)** | 3 | 0.931 | 0.842 | 0.986 | 0.986 | 1.000 | 9.3 | **0.933** | 765.0 |
| **finetuned (ollama:deepsearch-3b:latest)** | 3 | 0.924 | 0.833 | 0.983 | 0.921 | 5.000 | 10.7 | **0.921** | 446.8 |


## 4. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 376.32s | **Iterations:** 5 | **Citations:** 3
- **Scores:** SecFaithfulness=0.750, SecAnswerRelevancy=0.522, SecContextPrecision=0.500, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.600, Composite=0.658

### 2. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 632.18s | **Iterations:** 5 | **Citations:** 4
- **Scores:** SecFaithfulness=0.765, SecAnswerRelevancy=0.844, SecContextPrecision=0.872, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.830

### 3. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen2.5 (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 281.66s | **Iterations:** 5 | **Citations:** 4
- **Scores:** SecFaithfulness=0.865, SecAnswerRelevancy=0.859, SecContextPrecision=0.874, CitationPrecision=0.955, UnmatchedCitations=1, CitationDiversity=0.800, Composite=0.864

### 4. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 880.14s | **Iterations:** 5 | **Citations:** 5
- **Scores:** SecFaithfulness=0.921, SecAnswerRelevancy=0.843, SecContextPrecision=0.957, CitationPrecision=0.983, UnmatchedCitations=1, CitationDiversity=1.000, Composite=0.925

### 5. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 638.1s | **Iterations:** 5 | **Citations:** 6
- **Scores:** SecFaithfulness=0.935, SecAnswerRelevancy=0.827, SecContextPrecision=1.000, CitationPrecision=0.977, UnmatchedCitations=2, CitationDiversity=1.000, Composite=0.932

### 6. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *qwen3.5 (ollama:qwen3.5:4b)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 777.02s | **Iterations:** 5 | **Citations:** 4
- **Scores:** SecFaithfulness=0.988, SecAnswerRelevancy=0.851, SecContextPrecision=1.000, CitationPrecision=1.000, UnmatchedCitations=0, CitationDiversity=0.800, Composite=0.929

### 7. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 599.4s | **Iterations:** 5 | **Citations:** 3
- **Scores:** SecFaithfulness=0.897, SecAnswerRelevancy=0.752, SecContextPrecision=0.994, CitationPrecision=0.963, UnmatchedCitations=1, CitationDiversity=0.600, Composite=0.837

### 8. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 420.16s | **Iterations:** 5 | **Citations:** 5
- **Scores:** SecFaithfulness=0.845, SecAnswerRelevancy=0.852, SecContextPrecision=0.987, CitationPrecision=0.833, UnmatchedCitations=17, CitationDiversity=1.000, Composite=0.890

### 9. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 321.0s | **Iterations:** 5 | **Citations:** 4
- **Scores:** SecFaithfulness=0.932, SecAnswerRelevancy=0.865, SecContextPrecision=0.983, CitationPrecision=0.936, UnmatchedCitations=3, CitationDiversity=0.800, Composite=0.904
