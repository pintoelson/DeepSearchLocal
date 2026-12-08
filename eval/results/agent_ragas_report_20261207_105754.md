# DeepSearch-Local: Ragas Agent Benchmark Report
**Date:** 2026-12-07 11:03:51  
**Total Evaluated Runs:** 1

## 1. Report-Level Ragas & Deterministic Scorecard

| Target Model | Topics | Faithfulness | Answer Relevancy | Context Precision | Rubric | Citation Precision | Outline Coverage | Composite | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **finetuned (ollama:deepsearch-3b:latest)** | 1 | 0.233 | 0.901 | 1.000 | 1.000 | 1.000 | 1.000 | **0.668** | 225.9 |

## 2. Section-Level Ragas Averages

| Target Model | Section Faithfulness | Section Answer Relevancy | Section Context Precision |
| :--- | :---: | :---: | :---: |
| **finetuned (ollama:deepsearch-3b:latest)** | 0.932 | 0.778 | 1.000 |

## 3. Per-Topic Run Details

### 1. [bench-01] Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58) — *finetuned (ollama:deepsearch-3b:latest)*
- **Judge:** `rwth-gpt/mistralai-mistral-small-4-119b` (`ragas`) | **Wall Clock:** 225.9s | **Iterations:** 2 | **Citations:** 3
- **Scores:** Faithfulness=0.233, AnswerRelevancy=0.901, ContextPrecision=1.000, Rubric=1.000, Composite=0.668
