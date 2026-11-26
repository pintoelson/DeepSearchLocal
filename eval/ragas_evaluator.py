"""Backwards-compatibility bridge aliasing RagasEvaluator to PhoenixEvaluator."""

from __future__ import annotations

from typing import Any

from eval.phoenix_evaluator import PhoenixEvaluator


class RagasEvaluator:
    """Backwards-compatible wrapper delegating to PhoenixEvaluator."""

    def __init__(self, force_mock: bool = False):
        self._evaluator = PhoenixEvaluator(force_mock=force_mock)

    def evaluate(
        self,
        report: str,
        ground_truth_sources: list[dict[str, Any]],
        expected_outline_topics: list[str] | None = None,
    ) -> dict[str, float]:
        """Compute Faithfulness, Citation Precision, and Outline Coverage metrics."""
        res = self._evaluator.evaluate_report(
            report=report,
            ground_truth_sources=ground_truth_sources,
            expected_outline_topics=expected_outline_topics,
        )
        return {
            "citation_precision": res["citation_precision"],
            "chunk_coverage": res["chunk_coverage"],
            "citation_density": res["citation_density"],
            "outline_coverage": res["outline_coverage"],
            "composite_score": res["composite_score"],
        }

