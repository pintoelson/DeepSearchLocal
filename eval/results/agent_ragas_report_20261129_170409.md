# DeepSearch-Local: Ragas Agent Benchmark Report
**Date:** 2026-11-29 17:04:09  
**Total Evaluated Runs:** 1

## 1. Report-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Entity Recall | Citation Precision | Outline Coverage | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **finetuned (ollama:deepsearch-3b:latest)** | 1 | N/A | 0.911 | 0.917 | N/A | N/A | 1.000 | 1.000 | **0.961** | 275.6 |

## 2. Section-Level Ragas Averages

| Target Model | Section Faithfulness | Section Answer Relevancy | Section Context Precision |
| :--- | :---: | :---: | :---: |
| **finetuned (ollama:deepsearch-3b:latest)** | N/A | N/A | N/A |

## 3. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `openrouter/meta-llama/llama-3.3-70b-instruct` (`ragas`) | **Wall Clock:** 275.63s | **Iterations:** 1 | **Citations:** 4
- **Scores:** Faithfulness=N/A, AnswerRelevancy=0.911, ContextPrecision=0.917, ContextRecall=N/A, Composite=0.961
