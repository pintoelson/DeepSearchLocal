# Retrieval Mode Comparative Benchmark Report

**Generated on:** 20261231_135218

## 1. Overall Performance Comparison

| Retrieval Mode | MRR | Hit Rate@1 | Hit Rate@5 | Recall@5 | Precision@5 | NDCG@5 | NDCG@10 | Mean Latency | P95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **dense_only** | 0.7008 | 0.5800 | 0.8700 | 0.6967 | 0.2420 | 0.6693 | 0.6991 | 9.64 ms | 12.91 ms |
| **sparse_only** | 0.9314 | 0.8800 | 0.9900 | 0.8692 | 0.3140 | 0.8834 | 0.8989 | 2.34 ms | 2.97 ms |
| **hybrid_rrf** | 0.8188 | 0.7000 | 0.9600 | 0.8117 | 0.2900 | 0.7995 | 0.8206 | 10.99 ms | 14.33 ms |
| **hybrid_rrf_reranked** | 0.8953 | 0.8200 | 0.9700 | 0.8458 | 0.3060 | 0.8617 | 0.8734 | 1064.23 ms | 1211.21 ms |

## 2. Category-Level Performance (MRR / NDCG@5)

| Category | Dense Only | Sparse Only | Hybrid RRF | Hybrid + Reranker |
| :--- | :--- | :--- | :--- | :--- |
| **Conceptual** | 0.686 / 0.638 | 0.897 / 0.855 | 0.828 / 0.805 | 0.885 / 0.853 |
| **Lexical** | 0.703 / 0.715 | 0.942 / 0.945 | 0.852 / 0.854 | 0.923 / 0.916 |
| **Mixed** | 0.865 / 0.832 | 0.981 / 0.927 | 0.885 / 0.862 | 0.942 / 0.897 |
| **Multi_aspect** | 0.521 / 0.461 | 0.900 / 0.793 | 0.691 / 0.655 | 0.820 / 0.765 |

## 3. Key Empirical Findings

1. **Dense vs. Sparse Modality Tradeoff:** Sparse BM25 achieves MRR `0.9314` (Lexical MRR `0.942`) vs. Dense-only MRR `0.7008` (Lexical MRR `0.703`), confirming that exact identifiers and formulas suffer semantic drift under dense-only retrieval.
2. **Hybrid RRF Recall & Speed:** Hybrid RRF raises Recall@5 to `0.8117` (vs. `0.6967` dense-only) at `10.99 ms` mean latency without requiring score calibration.
3. **Cross-Encoder Reranking Gain vs. Latency Cost:** Stage-2 Cross-Encoder reranking improves MRR (`0.8188` → `0.8953`), Hit Rate@1 (`0.7000` → `0.8200`), and NDCG@5 (`0.7995` → `0.8617`), at a mean latency of `1064.23 ms`.
4. **Hardest Query Category:** `multi_aspect` remains the most challenging category (Reranked NDCG@5 `0.765`), highlighting the difficulty of capturing all supporting chunks across multi-document synthesis queries.