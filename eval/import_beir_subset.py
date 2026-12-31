"""Download and convert a public BEIR dataset into DeepSearch-Local's retrieval benchmark schema."""

from __future__ import annotations

import argparse
import csv
import json
import random
import zipfile
from pathlib import Path
from typing import Any

import httpx

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


def download_beir_archive(dataset_name: str, cache_dir: Path) -> Path:
    """Download and extract a BEIR zip archive into cache_dir if not already extracted."""
    extract_dir = cache_dir / dataset_name
    if (extract_dir / "corpus.jsonl").is_file() and (extract_dir / "queries.jsonl").is_file():
        return extract_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / f"{dataset_name}.zip"
    if not zip_path.is_file():
        url = f"{BEIR_BASE_URL}/{dataset_name}.zip"
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_dir)

    if not (extract_dir / "corpus.jsonl").is_file():
        raise FileNotFoundError(f"Expected {extract_dir / 'corpus.jsonl'} after extracting {zip_path}")
    return extract_dir


def convert_beir_dir(
    beir_dir: Path,
    dataset_name: str,
    split: str = "test",
    max_queries: int | None = None,
    max_chunks: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert an extracted BEIR dataset directory to DeepSearch-Local's JSON format."""
    qrels_path = beir_dir / "qrels" / f"{split}.tsv"
    if not qrels_path.is_file():
        raise FileNotFoundError(f"BEIR qrels file not found: {qrels_path}")

    # Load qrels: query_id -> {doc_id: grade}
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            raw_score = int(float(row["score"]))
            if raw_score <= 0:
                continue
            grade = 2 if raw_score >= 2 else 1
            qrels.setdefault(qid, {})[did] = grade

    # Load queries that have at least one positive qrel
    all_queries: list[dict[str, Any]] = []
    with (beir_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item["_id"])
            if qid not in qrels:
                continue
            all_queries.append(
                {
                    "id": qid,
                    "query": item["text"].strip(),
                    "category": f"beir_{dataset_name}",
                    "description": f"BEIR {dataset_name} ({split}) query {qid}",
                    "ground_truth_relevance": qrels[qid],
                }
            )

    rng = random.Random(seed)
    if max_queries is not None and max_queries < len(all_queries):
        selected_queries = rng.sample(all_queries, max_queries)
    else:
        selected_queries = all_queries

    required_doc_ids = {
        did
        for q in selected_queries
        for did in q["ground_truth_relevance"]
    }

    # Load corpus
    required_chunks: list[dict[str, str]] = []
    other_chunks: list[dict[str, str]] = []
    with (beir_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            did = str(item["_id"])
            title = (item.get("title") or "").strip()
            text = (item.get("text") or "").strip()
            if not text:
                continue
            raw_content = f"{title}\n\n{text}" if title else text
            embedding_text = f"[Context: {title}] {text}" if title else text
            chunk = {
                "chunk_id": did,
                "source_url": f"beir://{dataset_name}/{did}",
                "page_title": title or f"BEIR {dataset_name} {did}",
                "heading_path": f"BEIR > {dataset_name}",
                "raw_content": raw_content,
                "embedding_text": embedding_text,
            }
            if did in required_doc_ids:
                required_chunks.append(chunk)
            else:
                other_chunks.append(chunk)

    if max_chunks is not None and max_chunks < len(required_chunks) + len(other_chunks):
        remaining = max(max_chunks - len(required_chunks), 0)
        sampled_others = rng.sample(other_chunks, min(remaining, len(other_chunks)))
        corpus = required_chunks + sampled_others
    else:
        corpus = required_chunks + other_chunks

    return {"corpus": corpus, "queries": selected_queries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a BEIR dataset into DeepSearch-Local JSON format.")
    parser.add_argument("--dataset", type=str, default="scifact", help="BEIR dataset name (e.g. scifact, nfcorpus)")
    parser.add_argument("--split", type=str, default="test", help="Qrels split (default: test)")
    parser.add_argument("--cache-dir", type=str, default="./.cache/beir", help="Directory to cache downloaded BEIR archives")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (default: ./eval/beir_<dataset>_dataset.json)")
    parser.add_argument("--max-queries", type=int, default=None, help="Optional cap on number of queries")
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional cap on number of corpus chunks")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling")

    args = parser.parse_args()
    out_path = Path(args.output or f"./eval/beir_{args.dataset}_dataset.json")
    beir_dir = download_beir_archive(args.dataset, Path(args.cache_dir))
    converted = convert_beir_dir(
        beir_dir=beir_dir,
        dataset_name=args.dataset,
        split=args.split,
        max_queries=args.max_queries,
        max_chunks=args.max_chunks,
        seed=args.seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, indent=2, ensure_ascii=False)

    print(
        f"Exported BEIR '{args.dataset}' ({args.split}): "
        f"{len(converted['corpus'])} chunks, {len(converted['queries'])} queries -> {out_path}"
    )


if __name__ == "__main__":
    main()
