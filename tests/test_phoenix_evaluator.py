"""Unit tests for PhoenixEvaluator."""

from eval.phoenix_evaluator import PhoenixEvaluator


def test_phoenix_evaluator_deterministic_metrics():
    """Verify PhoenixEvaluator accurately evaluates citations, outline coverage, and faithfulness."""
    evaluator = PhoenixEvaluator(force_mock=True)

    report = (
        "# Hardware Review\n\n"
        "AMD Ryzen 7950X consumes 230W under full AVX-512 workload [^c8a1f29b].\n"
        "Power efficiency is improved over previous generations.\n"
    )

    ground_truth_sources = [
        {
            "chunk_id": "c8a1f29b",
            "title": "AnandTech Ryzen 7000",
            "content": "AMD Ryzen 7950X consumes 230W under full AVX-512 workload.",
        }
    ]

    expected_outline = ["Hardware Review", "Power efficiency"]

    results = evaluator.evaluate_report(
        report=report,
        ground_truth_sources=ground_truth_sources,
        expected_outline_topics=expected_outline,
        trace_id="test_trace_123",
    )

    assert results["citation_precision"] == 1.0
    assert results["outline_coverage"] == 1.0
    assert results["chunk_coverage"] == 1.0
    assert results["composite_score"] > 0.8
    assert results["trace_id"] == "test_trace_123"


def test_phoenix_evaluator_unsupported_citation():
    """Verify evaluator penalizes hallucinated citation hashes."""
    evaluator = PhoenixEvaluator(force_mock=True)

    report = "Some fact without valid chunk [^hallucinated_hash]."
    ground_truth_sources = [{"chunk_id": "valid_chunk"}]

    results = evaluator.evaluate_report(
        report=report,
        ground_truth_sources=ground_truth_sources,
    )

    assert results["citation_precision"] == 0.0


def test_phoenix_evaluator_trace_annotation_logging():
    """Verify evaluator pushes trace annotations to Phoenix Client when trace_id is supplied."""
    from unittest.mock import MagicMock

    evaluator = PhoenixEvaluator(force_mock=True)
    mock_client = MagicMock()
    evaluator._client = mock_client

    results = evaluator.evaluate_report(
        report="Valid report statement [^c1].",
        ground_truth_sources=[{"chunk_id": "c1"}],
        expected_outline_topics=["Valid"],
        trace_id="trace_test_xyz",
    )

    assert results["trace_id"] == "trace_test_xyz"
    assert mock_client.traces.add_trace_annotation.call_count == 2

