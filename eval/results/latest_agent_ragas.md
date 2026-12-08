# DeepSearch-Local: Section-Level Ragas Agent Benchmark Report
**Date:** 2026-12-07 20:34:47  
**Total Evaluated Runs:** 10

## 1. Section-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Outline Coverage | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **base (ollama:qwen2.5:3b)** | 5 | 0.680 | 0.855 | 0.945 | 1.000 | 0.867 | **0.825** | 278.8 |
| **finetuned (ollama:deepsearch-3b:latest)** | 5 | 0.798 | 0.821 | 0.914 | 1.000 | 0.800 | **0.857** | 191.8 |

## 2. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *base (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 218.55s | **Iterations:** 2 | **Citations:** 2
- **Scores:** SecFaithfulness=0.410, SecAnswerRelevancy=0.788, SecContextPrecision=0.805, CitationPrecision=1.000, OutlineCoverage=0.667, Composite=0.672

### 2. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *base (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 288.37s | **Iterations:** 2 | **Citations:** 3
- **Scores:** SecFaithfulness=0.794, SecAnswerRelevancy=0.838, SecContextPrecision=1.000, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.877

### 3. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *base (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 429.4s | **Iterations:** 2 | **Citations:** 3
- **Scores:** SecFaithfulness=0.763, SecAnswerRelevancy=0.909, SecContextPrecision=0.948, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.872

### 4. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *base (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 252.54s | **Iterations:** 2 | **Citations:** 2
- **Scores:** SecFaithfulness=0.657, SecAnswerRelevancy=0.825, SecContextPrecision=1.000, CitationPrecision=1.000, OutlineCoverage=0.667, Composite=0.819

### 5. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *base (ollama:qwen2.5:3b)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 205.02s | **Iterations:** 2 | **Citations:** 1
- **Scores:** SecFaithfulness=0.777, SecAnswerRelevancy=0.915, SecContextPrecision=0.972, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.884

### 6. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 181.53s | **Iterations:** 2 | **Citations:** 2
- **Scores:** SecFaithfulness=0.789, SecAnswerRelevancy=0.766, SecContextPrecision=0.958, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.849

### 7. [bench-02] Advances in solid-state battery electrolytes and commercialization timeline for EV adoption — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 207.56s | **Iterations:** 2 | **Citations:** 2
- **Scores:** SecFaithfulness=0.901, SecAnswerRelevancy=0.821, SecContextPrecision=1.000, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.916

### 8. [bench-03] Model Context Protocol (MCP) vs OpenAI Function Calling: Architecture and Ecosystem Comparison — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 155.0s | **Iterations:** 2 | **Citations:** 4
- **Scores:** SecFaithfulness=0.829, SecAnswerRelevancy=0.923, SecContextPrecision=0.694, CitationPrecision=1.000, OutlineCoverage=0.667, Composite=0.851

### 9. [bench-04] QLoRA vs LoRA vs Full Fine-Tuning: Memory-Quality Tradeoffs on Consumer GPUs — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 155.98s | **Iterations:** 2 | **Citations:** 3
- **Scores:** SecFaithfulness=0.856, SecAnswerRelevancy=0.741, SecContextPrecision=1.000, CitationPrecision=1.000, OutlineCoverage=0.333, Composite=0.877

### 10. [bench-05] Hybrid Search with Reciprocal Rank Fusion (RRF) vs Dense-Only Retrieval in RAG — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/qwen3.8-27b` (`ragas`) | **Wall Clock:** 258.71s | **Iterations:** 2 | **Citations:** 1
- **Scores:** SecFaithfulness=0.614, SecAnswerRelevancy=0.854, SecContextPrecision=0.917, CitationPrecision=1.000, OutlineCoverage=1.000, Composite=0.792
