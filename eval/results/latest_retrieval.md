# Retrieval Mode Comparative Benchmark Report

**Generated on:** 20261229_192802

## 1. Overall Performance Comparison

| Retrieval Mode | MRR | Hit Rate@1 | Hit Rate@5 | Recall@5 | Precision@5 | NDCG@5 | NDCG@10 | Mean Latency | P95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **dense_only** | 0.9200 | 0.8833 | 0.9833 | 0.9111 | 0.3100 | 0.8982 | 0.9139 | 6.76 ms | 8.55 ms |
| **sparse_only** | 0.9750 | 0.9500 | 1.0000 | 0.9403 | 0.3233 | 0.9544 | 0.9659 | 1.79 ms | 2.0 ms |
| **hybrid_rrf** | 0.9611 | 0.9333 | 1.0000 | 0.9486 | 0.3267 | 0.9411 | 0.9561 | 10.14 ms | 12.48 ms |
| **hybrid_rrf_reranked** | 1.0000 | 1.0000 | 1.0000 | 0.9611 | 0.3367 | 0.9749 | 0.9846 | 1443.85 ms | 1626.62 ms |

## 2. Category-Level Performance (MRR / NDCG@5)

| Category | Dense Only | Sparse Only | Hybrid RRF | Hybrid + Reranker |
| :--- | :--- | :--- | :--- | :--- |
| **Conceptual** | 0.927 / 0.907 | 0.938 / 0.903 | 0.958 / 0.940 | 1.000 / 0.971 |
| **Lexical** | 0.906 / 0.904 | 1.000 / 0.996 | 0.969 / 0.973 | 1.000 / 0.998 |
| **Mixed** | 1.000 / 0.984 | 1.000 / 1.000 | 1.000 / 0.987 | 1.000 / 0.996 |
| **Multi_aspect** | 0.822 / 0.765 | 0.958 / 0.907 | 0.903 / 0.838 | 1.000 / 0.923 |

## 3. Key Empirical Findings

1. **Dense vs. Sparse Modality Tradeoff:** Sparse BM25 achieves MRR `0.9750` (Lexical MRR `1.000`) vs. Dense-only MRR `0.9200` (Lexical MRR `0.906`), confirming that exact identifiers and formulas suffer semantic drift under dense-only retrieval.
2. **Hybrid RRF Recall & Speed:** Hybrid RRF raises Recall@5 to `0.9486` (vs. `0.9111` dense-only) at `10.14 ms` mean latency without requiring score calibration.
3. **Cross-Encoder Reranking Gain vs. Latency Cost:** Stage-2 Cross-Encoder reranking improves MRR (`0.9611` → `1.0000`), Hit Rate@1 (`0.9333` → `1.0000`), and NDCG@5 (`0.9411` → `0.9749`), at a mean latency of `1443.85 ms`.
4. **Hardest Query Category:** `multi_aspect` remains the most challenging category (Reranked NDCG@5 `0.923`), highlighting the difficulty of capturing all supporting chunks across multi-document synthesis queries.