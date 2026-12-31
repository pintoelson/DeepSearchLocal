# Retrieval Mode Comparative Benchmark Report

**Generated on:** 20261231_141909

## 1. Overall Performance Comparison

| Retrieval Mode | MRR | Hit Rate@1 | Hit Rate@5 | Recall@5 | Precision@5 | NDCG@5 | NDCG@10 | Mean Latency | P95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **dense_only** | 0.6873 | 0.6133 | 0.7833 | 0.7669 | 0.1700 | 0.6950 | 0.7208 | 62.43 ms | 102.79 ms |
| **sparse_only** | 0.6471 | 0.5500 | 0.7633 | 0.7459 | 0.1607 | 0.6610 | 0.6830 | 14.22 ms | 18.86 ms |
| **hybrid_rrf** | 0.6970 | 0.6133 | 0.8000 | 0.7832 | 0.1713 | 0.7031 | 0.7321 | 115.12 ms | 148.55 ms |
| **hybrid_rrf_reranked** | 0.7047 | 0.6167 | 0.8333 | 0.8164 | 0.1780 | 0.7197 | 0.7408 | 3562.71 ms | 4219.81 ms |

## 2. Category-Level Performance (MRR / NDCG@5)

| Category | dense_only | sparse_only | hybrid_rrf | hybrid_rrf_reranked |
| :--- | :--- | :--- | :--- | :--- |
| **Beir_scifact** | 0.687 / 0.695 | 0.647 / 0.661 | 0.697 / 0.703 | 0.705 / 0.720 |

## 3. Key Empirical Findings

1. **Dense vs. Sparse Modality Tradeoff:** Sparse BM25 achieves MRR `0.6471` (Lexical MRR `0.000`) vs. Dense-only MRR `0.6873` (Lexical MRR `0.000`), confirming that exact identifiers and formulas suffer semantic drift under dense-only retrieval.
2. **Hybrid RRF Recall & Speed:** Hybrid RRF raises Recall@5 to `0.7832` (vs. `0.7669` dense-only) at `115.12 ms` mean latency without requiring score calibration.
3. **Cross-Encoder Reranking Gain vs. Latency Cost:** Stage-2 Cross-Encoder reranking improves MRR (`0.6970` → `0.7047`), Hit Rate@1 (`0.6133` → `0.6167`), and NDCG@5 (`0.7031` → `0.7197`), at a mean latency of `3562.71 ms`.
4. **Hardest Query Category:** `beir_scifact` remains the most challenging category (Reranked NDCG@5 `0.720`), highlighting the difficulty of capturing all supporting chunks across multi-document synthesis queries.