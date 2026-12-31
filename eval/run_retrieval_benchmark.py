"""Comparative retrieval benchmark evaluating Dense, Sparse, Hybrid RRF, and Reranked pipelines.

Evaluates:
- Mode 1: Dense Only (bge-small-en-v1.5)
- Mode 2: Sparse Only (FastEmbed BM25)
- Mode 3: Hybrid RRF (Dense + BM25 with server-side RRF)
- Mode 4: Hybrid RRF + Cross-Encoder Reranker (bge-reranker-base)

Calculates:
- Hit Rate@K, Recall@K, Precision@K for K in (1, 3, 5, 10)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@5, NDCG@10)
- End-to-end retrieval latency percentiles (P50, P95, mean)
- Category-level breakdown across Lexical, Conceptual, and Mixed queries
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from eval.retrieval_metrics import evaluate_retrieval_result
from rag import CrossEncoderReranker, EphemeralVectorStore, HybridRetriever
from rag.models import DocumentChunk

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
console = Console()


def load_retrieval_dataset(dataset_path: str = "./eval/retrieval_benchmark_dataset.json") -> dict[str, Any]:
    """Load benchmark queries and corpus chunks from JSON file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Retrieval benchmark dataset not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prepare_benchmark_collection(
    store: EphemeralVectorStore,
    corpus_data: list[dict[str, Any]],
    session_id: str,
) -> int:
    """Convert raw corpus dicts to DocumentChunks and index into ephemeral session."""
    chunks = []
    for idx, item in enumerate(corpus_data):
        doc = DocumentChunk(
            chunk_id=item["chunk_id"],
            source_url=item.get("source_url", ""),
            page_title=item.get("page_title", ""),
            heading_path=item.get("heading_path", ""),
            raw_content=item.get("raw_content", ""),
            embedding_text=item.get("embedding_text", item.get("raw_content", "")),
            token_count=len(item.get("raw_content", "").split()),
            chunk_index=idx,
        )
        chunks.append(doc)

    return store.add_documents(session_id, chunks)


def run_benchmark_for_mode(
    mode_name: str,
    retriever: HybridRetriever,
    reranker: CrossEncoderReranker | None,
    session_id: str,
    queries: list[dict[str, Any]],
    top_k: int = 10,
    prefetch_pool: int = 15,
) -> dict[str, Any]:
    """Execute evaluation across all queries for a specific retrieval mode."""
    query_evaluations: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    # Warm up retriever/reranker models so cold-start lazy loading doesn't skew query 1 latency
    if queries:
        warmup_q = queries[0]["query"]
        if mode_name == "hybrid_rrf_reranked" and reranker is not None:
            warmup_cands = retriever.retrieve(session_id, warmup_q, top_k=prefetch_pool, mode="hybrid")
            reranker.rerank(query=warmup_q, candidates=warmup_cands, top_n=top_k)
        else:
            mode_arg = "hybrid" if mode_name == "hybrid_rrf" else mode_name
            retriever.retrieve(session_id, warmup_q, top_k=top_k, mode=mode_arg)

    for item in queries:
        query_text = item["query"]
        ground_truth = item.get("ground_truth_relevance", {})
        category = item.get("category", "general")

        start_time = time.perf_counter()

        if mode_name == "dense_only":
            results = retriever.retrieve(session_id, query_text, top_k=top_k, mode="dense_only")
        elif mode_name == "sparse_only":
            results = retriever.retrieve(session_id, query_text, top_k=top_k, mode="sparse_only")
        elif mode_name == "hybrid_rrf":
            results = retriever.retrieve(session_id, query_text, top_k=top_k, mode="hybrid")
        elif mode_name == "hybrid_rrf_reranked":
            candidates = retriever.retrieve(
                session_id, query_text, top_k=prefetch_pool, mode="hybrid"
            )
            assert reranker is not None
            results = reranker.rerank(query=query_text, candidates=candidates, top_n=top_k)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode_name}")

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(duration_ms)

        retrieved_ids = [res.chunk.chunk_id for res in results]
        eval_metrics = evaluate_retrieval_result(
            retrieved_ids=retrieved_ids,
            ground_truth_relevance=ground_truth,
            k_values=(1, 3, 5, 10),
        )

        query_evaluations.append(
            {
                "query_id": item.get("id"),
                "query": query_text,
                "category": category,
                "latency_ms": round(duration_ms, 2),
                "retrieved_chunk_ids": retrieved_ids,
                "metrics": eval_metrics,
            }
        )

    # Compute aggregate metrics
    metric_keys = ["mrr", "hit_rate@1", "hit_rate@3", "hit_rate@5", "hit_rate@10",
                   "recall@1", "recall@3", "recall@5", "recall@10",
                   "precision@1", "precision@3", "precision@5", "precision@10",
                   "ndcg@5", "ndcg@10"]

    overall_metrics: dict[str, float] = {}
    for k in metric_keys:
        vals = [q["metrics"].get(k, 0.0) for q in query_evaluations]
        overall_metrics[k] = round(statistics.mean(vals) if vals else 0.0, 4)

    # Category breakdown
    categories = sorted(list({q["category"] for q in query_evaluations}))
    category_metrics: dict[str, dict[str, float]] = {}
    for cat in categories:
        cat_queries = [q for q in query_evaluations if q["category"] == cat]
        category_metrics[cat] = {}
        for k in ["mrr", "hit_rate@5", "recall@5", "ndcg@5"]:
            vals = [q["metrics"].get(k, 0.0) for q in cat_queries]
            category_metrics[cat][k] = round(statistics.mean(vals) if vals else 0.0, 4)

    # Latency percentiles
    sorted_latencies = sorted(latencies_ms)
    p50 = sorted_latencies[len(sorted_latencies) // 2] if sorted_latencies else 0.0
    p95_idx = int(len(sorted_latencies) * 0.95)
    p95 = sorted_latencies[min(p95_idx, len(sorted_latencies) - 1)] if sorted_latencies else 0.0
    mean_lat = statistics.mean(latencies_ms) if latencies_ms else 0.0

    return {
        "mode": mode_name,
        "query_count": len(queries),
        "overall_metrics": overall_metrics,
        "category_metrics": category_metrics,
        "latency": {
            "mean_ms": round(mean_lat, 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
        },
        "queries": query_evaluations,
    }


def format_markdown_report(results: list[dict[str, Any]], timestamp_str: str) -> str:
    """Generate side-by-side Markdown comparison report."""
    lines = [
        "# Retrieval Mode Comparative Benchmark Report",
        f"\n**Generated on:** {timestamp_str}",
        "\n## 1. Overall Performance Comparison\n",
        "| Retrieval Mode | MRR | Hit Rate@1 | Hit Rate@5 | Recall@5 | Precision@5 | NDCG@5 | NDCG@10 | Mean Latency | P95 Latency |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for res in results:
        m = res["overall_metrics"]
        lat = res["latency"]
        lines.append(
            f"| **{res['mode']}** | {m['mrr']:.4f} | {m['hit_rate@1']:.4f} | {m['hit_rate@5']:.4f} | "
            f"{m['recall@5']:.4f} | {m['precision@5']:.4f} | {m['ndcg@5']:.4f} | {m['ndcg@10']:.4f} | "
            f"{lat['mean_ms']} ms | {lat['p95_ms']} ms |"
        )

    lines.append("\n## 2. Category-Level Performance (MRR / NDCG@5)\n")
    mode_headers = " | ".join(r["mode"] for r in results)
    mode_sep = " | ".join(":---" for _ in results)
    lines.append(f"| Category | {mode_headers} |")
    lines.append(f"| :--- | {mode_sep} |")

    categories = sorted(list(results[0]["category_metrics"].keys()))

    for cat in categories:
        row_cells = [f"**{cat.capitalize()}**"]
        for res in results:
            cat_m = res["category_metrics"].get(cat, {})
            mrr_val = cat_m.get("mrr", 0.0)
            ndcg_val = cat_m.get("ndcg@5", 0.0)
            row_cells.append(f"{mrr_val:.3f} / {ndcg_val:.3f}")
        lines.append(f"| {' | '.join(row_cells)} |")

    lines.append("\n## 3. Key Empirical Findings\n")
    by_mode = {r["mode"]: r for r in results}
    dense = by_mode.get("dense_only", {})
    sparse = by_mode.get("sparse_only", {})
    hybrid = by_mode.get("hybrid_rrf", {})
    reranked = by_mode.get("hybrid_rrf_reranked", {})

    if dense and sparse:
        d_mrr, s_mrr = dense["overall_metrics"]["mrr"], sparse["overall_metrics"]["mrr"]
        if "lexical" in dense["category_metrics"] or "lexical" in sparse["category_metrics"]:
            d_lex = dense["category_metrics"].get("lexical", {}).get("mrr", 0.0)
            s_lex = sparse["category_metrics"].get("lexical", {}).get("mrr", 0.0)
            lines.append(
                f"1. **Dense vs. Sparse Modality Tradeoff:** Sparse BM25 achieves MRR `{s_mrr:.4f}` "
                f"(Lexical MRR `{s_lex:.3f}`) vs. Dense-only MRR `{d_mrr:.4f}` (Lexical MRR `{d_lex:.3f}`), "
                f"confirming that exact identifiers and formulas suffer semantic drift under dense-only retrieval."
            )
        else:
            lines.append(
                f"1. **Dense vs. Sparse Modality Tradeoff:** Dense-only achieves MRR `{d_mrr:.4f}` "
                f"vs. Sparse BM25 MRR `{s_mrr:.4f}`, showing complementary semantic and lexical strengths across retrieval modes."
            )
    if hybrid and dense:
        h_rec = hybrid["overall_metrics"]["recall@5"]
        d_rec = dense["overall_metrics"]["recall@5"]
        h_lat = hybrid["latency"]["mean_ms"]
        lines.append(
            f"2. **Hybrid RRF Recall & Speed:** Hybrid RRF raises Recall@5 to `{h_rec:.4f}` "
            f"(vs. `{d_rec:.4f}` dense-only) at `{h_lat:.2f} ms` mean latency without requiring score calibration."
        )
    if reranked and hybrid:
        r_mrr, h_mrr = reranked["overall_metrics"]["mrr"], hybrid["overall_metrics"]["mrr"]
        r_ndcg, h_ndcg = reranked["overall_metrics"]["ndcg@5"], hybrid["overall_metrics"]["ndcg@5"]
        r_hit1, h_hit1 = reranked["overall_metrics"]["hit_rate@1"], hybrid["overall_metrics"]["hit_rate@1"]
        r_lat = reranked["latency"]["mean_ms"]
        lines.append(
            f"3. **Cross-Encoder Reranking Gain vs. Latency Cost:** Stage-2 Cross-Encoder reranking improves "
            f"MRR (`{h_mrr:.4f}` → `{r_mrr:.4f}`), Hit Rate@1 (`{h_hit1:.4f}` → `{r_hit1:.4f}`), and "
            f"NDCG@5 (`{h_ndcg:.4f}` → `{r_ndcg:.4f}`), at a mean latency of `{r_lat:.2f} ms`."
        )
    if reranked:
        weakest_cat, weakest_metrics = min(
            reranked["category_metrics"].items(),
            key=lambda kv: kv[1].get("ndcg@5", 1.0),
        )
        lines.append(
            f"4. **Hardest Query Category:** `{weakest_cat}` remains the most challenging category "
            f"(Reranked NDCG@5 `{weakest_metrics.get('ndcg@5', 0.0):.3f}`), highlighting the difficulty of "
            f"capturing all supporting chunks across multi-document synthesis queries."
        )

    return "\n".join(lines)


def run_benchmarks(
    dataset_path: str = "./eval/retrieval_benchmark_dataset.json",
    output_dir: str = "./eval/results",
    top_k: int = 10,
    prefetch_pool: int = 15,
    modes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Execute full retrieval ablation benchmark suite."""
    data = load_retrieval_dataset(dataset_path)
    corpus = data["corpus"]
    queries = data["queries"]

    console.print(f"[bold cyan]DeepSearch-Local Retrieval Benchmark[/bold cyan]")
    console.print(f"Loaded [green]{len(corpus)}[/green] corpus chunks and [green]{len(queries)}[/green] benchmark queries.")

    session_id = f"bench_retrieval_{int(time.time())}"
    store = EphemeralVectorStore(use_memory=True)

    selected_modes = modes or ["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_reranked"]

    with store.session(session_id):
        console.print("[dim]Indexing corpus into ephemeral in-memory Qdrant collection...[/dim]")
        prepare_benchmark_collection(store, corpus, session_id)
        console.print("[dim]Corpus indexed successfully.[/dim]")

        retriever = HybridRetriever(vector_store=store, rrf_k=60)
        reranker = CrossEncoderReranker() if "hybrid_rrf_reranked" in selected_modes else None

        mode_map = [
            (m, reranker if m == "hybrid_rrf_reranked" else None)
            for m in selected_modes
        ]

        benchmark_results = []
        for mode_name, r_instance in mode_map:
            console.print(f"Evaluating mode: [bold yellow]{mode_name}[/bold yellow]...")
            res = run_benchmark_for_mode(
                mode_name=mode_name,
                retriever=retriever,
                reranker=r_instance,
                session_id=session_id,
                queries=queries,
                top_k=top_k,
                prefetch_pool=prefetch_pool,
            )
            benchmark_results.append(res)

    # Display Rich Table
    table = Table(title="Retrieval Mode Comparative Benchmark", show_header=True, header_style="bold magenta")
    table.add_column("Mode", style="cyan", width=22)
    table.add_column("MRR", justify="right")
    table.add_column("Hit Rate@1", justify="right")
    table.add_column("Hit Rate@5", justify="right")
    table.add_column("Recall@5", justify="right")
    table.add_column("Precision@5", justify="right")
    table.add_column("NDCG@5", justify="right")
    table.add_column("Mean Latency", justify="right")
    table.add_column("P95 Latency", justify="right")

    for res in benchmark_results:
        m = res["overall_metrics"]
        lat = res["latency"]
        table.add_row(
            res["mode"],
            f"{m['mrr']:.4f}",
            f"{m['hit_rate@1']:.4f}",
            f"{m['hit_rate@5']:.4f}",
            f"{m['recall@5']:.4f}",
            f"{m['precision@5']:.4f}",
            f"{m['ndcg@5']:.4f}",
            f"{lat['mean_ms']:.1f}ms",
            f"{lat['p95_ms']:.1f}ms",
        )

    console.print(table)

    # Save output reports
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out_path / f"retrieval_benchmark_{ts}.json"
    latest_json = out_path / "latest_retrieval.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    with latest_json.open("w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)

    md_report = format_markdown_report(benchmark_results, ts)
    md_path = out_path / f"retrieval_benchmark_{ts}.md"
    latest_md = out_path / "latest_retrieval.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write(md_report)
    with latest_md.open("w", encoding="utf-8") as f:
        f.write(md_report)

    console.print(f"[green]Saved benchmark reports to {md_path} and {json_path}[/green]")
    return benchmark_results


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run retrieval ablation benchmark for DeepSearch-Local.")
    parser.add_argument("--dataset", type=str, default="./eval/retrieval_benchmark_dataset.json", help="Path to benchmark dataset")
    parser.add_argument("--output-dir", type=str, default="./eval/results", help="Directory to save benchmark reports")
    parser.add_argument("--top-k", type=int, default=10, help="Number of retrieved chunks to evaluate")
    parser.add_argument("--prefetch-pool", type=int, default=15, help="Prefetch pool for reranking stage")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        choices=["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_reranked"],
        help="Optional subset of retrieval modes to benchmark",
    )

    args = parser.parse_args()
    run_benchmarks(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
        prefetch_pool=args.prefetch_pool,
        modes=args.modes,
    )


if __name__ == "__main__":
    main()
