"""Offline unit tests for BEIR dataset importer and validator compatibility."""

import json
from pathlib import Path

from eval.import_beir_subset import convert_beir_dir
from eval.validate_retrieval_dataset import validate_dataset


def _write_synthetic_beir(root: Path) -> Path:
    beir_dir = root / "scifact"
    (beir_dir / "qrels").mkdir(parents=True)

    corpus_rows = [
        {"_id": "d1", "title": "Paper One", "text": "Alpha mechanism in cells."},
        {"_id": "d2", "title": "Paper Two", "text": "Beta pathway suppresses tumors."},
        {"_id": "d3", "title": "Distractor", "text": "Unrelated background abstract."},
        {"_id": "d4", "title": "Distractor 2", "text": "Another unrelated abstract."},
    ]
    with (beir_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in corpus_rows:
            f.write(json.dumps(row) + "\n")

    query_rows = [
        {"_id": "q1", "text": "Does alpha mechanism occur in cells?"},
        {"_id": "q2", "text": "Does beta pathway suppress tumors?"},
        {"_id": "q_no_qrel", "text": "Query without positive qrels"},
    ]
    with (beir_dir / "queries.jsonl").open("w", encoding="utf-8") as f:
        for row in query_rows:
            f.write(json.dumps(row) + "\n")

    with (beir_dir / "qrels" / "test.tsv").open("w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.write("q1\td1\t2\n")
        f.write("q1\td2\t0\n")
        f.write("q2\td2\t1\n")

    return beir_dir


def test_convert_beir_dir_full_and_validate(tmp_path: Path):
    beir_dir = _write_synthetic_beir(tmp_path)
    converted = convert_beir_dir(beir_dir, dataset_name="scifact", split="test")

    assert len(converted["corpus"]) == 4
    assert len(converted["queries"]) == 2
    q_by_id = {q["id"]: q for q in converted["queries"]}
    assert q_by_id["q1"]["ground_truth_relevance"] == {"d1": 2}
    assert q_by_id["q2"]["ground_truth_relevance"] == {"d2": 1}
    assert q_by_id["q1"]["category"] == "beir_scifact"

    out_file = tmp_path / "beir_scifact.json"
    out_file.write_text(json.dumps(converted), encoding="utf-8")
    summary = validate_dataset(str(out_file), allow_custom_categories=True)
    assert summary["corpus_count"] == 4
    assert summary["query_count"] == 2


def test_convert_beir_dir_sampling_preserves_positives(tmp_path: Path):
    beir_dir = _write_synthetic_beir(tmp_path)
    converted = convert_beir_dir(
        beir_dir,
        dataset_name="scifact",
        split="test",
        max_queries=1,
        max_chunks=2,
        seed=123,
    )

    assert len(converted["queries"]) == 1
    assert len(converted["corpus"]) == 2
    corpus_ids = {c["chunk_id"] for c in converted["corpus"]}
    for cid in converted["queries"][0]["ground_truth_relevance"]:
        assert cid in corpus_ids
