"""Validate retrieval benchmark dataset integrity and schema."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

VALID_CATEGORIES = {"lexical", "conceptual", "mixed", "multi_aspect"}


def validate_dataset(
    dataset_path: str = "./eval/retrieval_benchmark_dataset.json",
    allow_custom_categories: bool = False,
) -> dict[str, Any]:
    """Validate corpus chunks, queries, and ground-truth relevance references."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    corpus = data.get("corpus", [])
    queries = data.get("queries", [])
    assert isinstance(corpus, list) and len(corpus) > 0, "corpus must be a non-empty list"
    assert isinstance(queries, list) and len(queries) > 0, "queries must be a non-empty list"

    chunk_ids: list[str] = []
    for idx, chunk in enumerate(corpus):
        cid = chunk.get("chunk_id")
        assert isinstance(cid, str) and cid.strip(), f"corpus[{idx}] missing valid chunk_id"
        assert isinstance(chunk.get("raw_content"), str) and chunk["raw_content"].strip(), (
            f"corpus[{idx}] ({cid}) missing raw_content"
        )
        assert isinstance(chunk.get("embedding_text"), str) and chunk["embedding_text"].strip(), (
            f"corpus[{idx}] ({cid}) missing embedding_text"
        )
        chunk_ids.append(cid)

    dup_chunks = [cid for cid, cnt in Counter(chunk_ids).items() if cnt > 1]
    assert not dup_chunks, f"Duplicate chunk_id(s): {dup_chunks[:5]}"
    chunk_set = set(chunk_ids)

    query_ids: list[str] = []
    cat_counts: Counter[str] = Counter()
    for idx, q in enumerate(queries):
        qid = q.get("id")
        assert isinstance(qid, str) and qid.strip(), f"queries[{idx}] missing valid id"
        assert isinstance(q.get("query"), str) and q["query"].strip(), f"queries[{idx}] ({qid}) missing query text"
        cat = q.get("category")
        if allow_custom_categories:
            assert isinstance(cat, str) and cat.strip(), f"queries[{idx}] ({qid}) missing category"
        else:
            assert cat in VALID_CATEGORIES, f"queries[{idx}] ({qid}) invalid category: {cat}"
        cat_counts[cat] += 1

        rel_map = q.get("ground_truth_relevance")
        assert isinstance(rel_map, dict) and len(rel_map) > 0, (
            f"queries[{idx}] ({qid}) must have non-empty ground_truth_relevance"
        )
        for cid, grade in rel_map.items():
            assert cid in chunk_set, f"queries[{idx}] ({qid}) references unknown chunk_id: {cid}"
            assert grade in (0, 1, 2), f"queries[{idx}] ({qid}) has invalid grade {grade} for {cid}"
        assert any(grade > 0 for grade in rel_map.values()), (
            f"queries[{idx}] ({qid}) must have at least one positive relevance grade"
        )
        query_ids.append(qid)

    dup_queries = [qid for qid, cnt in Counter(query_ids).items() if cnt > 1]
    assert not dup_queries, f"Duplicate query id(s): {dup_queries[:5]}"

    return {
        "corpus_count": len(corpus),
        "query_count": len(queries),
        "categories": dict(cat_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate retrieval benchmark dataset.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="./eval/retrieval_benchmark_dataset.json",
        help="Path to retrieval benchmark JSON dataset",
    )
    parser.add_argument(
        "--allow-custom-categories",
        action="store_true",
        help="Allow category labels outside the default 4-category set (e.g. beir_scifact)",
    )
    args = parser.parse_args()
    summary = validate_dataset(args.dataset, allow_custom_categories=args.allow_custom_categories)
    print(f"Dataset valid: {summary['corpus_count']} chunks, {summary['query_count']} queries, categories={summary['categories']}")


if __name__ == "__main__":
    main()
