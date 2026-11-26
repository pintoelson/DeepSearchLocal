"""Arize Phoenix evaluation harness supporting LLM-as-a-judge for DeepSearch-Local."""

from __future__ import annotations

import logging
import os
from typing import Any

from eval.metrics import evaluate_grounded_synthesis

logger = logging.getLogger(__name__)

try:
    import phoenix.evals as pe
    from phoenix.client import Client
    from phoenix.evals.llm.adapters import OpenAIAdapter

    HAS_PHOENIX_EVALS = True
except ImportError:
    HAS_PHOENIX_EVALS = False


# 1. Define Native Phoenix Code-Based Evaluators using @pe.create_evaluator
if HAS_PHOENIX_EVALS:
    @pe.create_evaluator(name="citation_precision", kind="code")
    def _eval_citation_precision(report: str, context_chunks: list[str]) -> float:
        """Deterministic citation precision evaluator in phoenix.evals."""
        return evaluate_grounded_synthesis(report, context_chunks=context_chunks)["citation_precision"]

    @pe.create_evaluator(name="outline_coverage", kind="code")
    def _eval_outline_coverage(report: str, expected_outline_topics: list[str]) -> float:
        """Deterministic outline coverage evaluator in phoenix.evals."""
        if not expected_outline_topics:
            return 1.0
        lower_report = report.lower()
        matched = sum(1 for topic in expected_outline_topics if topic.lower() in lower_report)
        return round(matched / len(expected_outline_topics), 4)
else:
    def _eval_citation_precision(report: str, context_chunks: list[str]) -> float:
        return evaluate_grounded_synthesis(report, context_chunks=context_chunks)["citation_precision"]

    def _eval_outline_coverage(report: str, expected_outline_topics: list[str]) -> float:
        if not expected_outline_topics:
            return 1.0
        lower_report = report.lower()
        matched = sum(1 for topic in expected_outline_topics if topic.lower() in lower_report)
        return round(matched / len(expected_outline_topics), 4)


class PhoenixEvaluator:
    """Evaluates generated deep research reports using native Arize Phoenix Evals & LLM-as-a-judge."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:6006",
        project_name: str = "deepsearch-local",
        judge_model_name: str = "gpt-4o-mini",
        force_mock: bool = False,
    ) -> None:
        self.endpoint = endpoint
        self.project_name = project_name
        self.judge_model_name = judge_model_name
        self.force_mock = force_mock

        self._client: Client | None = None
        self._llm_classifier: Any = None

        if HAS_PHOENIX_EVALS and not force_mock:
            try:
                self._client = Client(endpoint=endpoint)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not connect Phoenix Client to %s: %s", endpoint, exc)

            # Initialize LLM-as-a-judge classifier via phoenix.evals if API key is present
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            base_url = (
                "https://openrouter.ai/api/v1"
                if os.getenv("OPENROUTER_API_KEY")
                else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            )
            if api_key:
                try:
                    import openai

                    client = openai.OpenAI(api_key=api_key, base_url=base_url)
                    llm_adapter = OpenAIAdapter(client=client, model=self.judge_model_name)

                    # Build native phoenix.evals ClassificationEvaluator
                    self._llm_classifier = pe.create_classifier(
                        name="faithfulness",
                        prompt_template=(
                            "You are an expert evaluator auditing a research report for factual faithfulness against source context.\n\n"
                            "SOURCE CONTEXT CHUNKS:\n{context}\n\n"
                            "GENERATED REPORT:\n{report}\n\n"
                            "Audit the report carefully. Respond with 'supported' if all factual claims and numbers in the report "
                            "are grounded in the source context chunks without hallucination. Respond with 'unsupported' if the report "
                            "invents facts, numbers, or conclusions not supported by the sources."
                        ),
                        llm=llm_adapter,
                        choices={"unsupported": 0.0, "supported": 1.0},
                        direction="maximize",
                    )
                    logger.info("Initialized phoenix.evals LLM judge using model '%s'", self.judge_model_name)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to initialize phoenix.evals LLM judge classifier: %s", exc)

    def evaluate_report(
        self,
        report: str,
        ground_truth_sources: list[dict[str, Any]],
        expected_outline_topics: list[str] | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate report using phoenix.evals code evaluators and LLM-as-a-judge classifier.

        Args:
            report: The compiled Markdown research report.
            ground_truth_sources: Retrieved context chunks / scraped pages.
            expected_outline_topics: List of topics expected from initial research outline.
            trace_id: Optional Phoenix trace ID to attach evaluation scores directly in UI.

        Returns:
            Dictionary containing precision, faithfulness, coverage, and composite scores.
        """
        # 1. Extract context chunk identifiers
        chunk_ids: list[str] = []
        for src in ground_truth_sources:
            cid = src.get("chunk_id") or src.get("id")
            if cid:
                chunk_ids.append(str(cid))

        # 2. Execute phoenix.evals Code Evaluators
        citation_precision = _eval_citation_precision(report=report, context_chunks=chunk_ids)
        outline_cov = _eval_outline_coverage(
            report=report, expected_outline_topics=expected_outline_topics or []
        )
        synth_metrics = evaluate_grounded_synthesis(report, context_chunks=chunk_ids)

        # 3. Execute phoenix.evals LLM-as-a-judge Classifier
        faithfulness_score = citation_precision
        judge_explanation = "Evaluated via deterministic citation verification."
        judge_label = "supported" if faithfulness_score >= 0.7 else "unsupported"

        if self._llm_classifier and not self.force_mock:
            try:
                context_str = "\n---\n".join(
                    f"[{s.get('chunk_id', idx)}] {s.get('content', '')[:500]}"
                    for idx, s in enumerate(ground_truth_sources[:8])
                )
                eval_scores = self._llm_classifier.evaluate(
                    eval_input={"context": context_str, "report": report}
                )
                if eval_scores:
                    first_score = eval_scores[0]
                    faithfulness_score = float(first_score.score if first_score.score is not None else 1.0)
                    judge_label = first_score.label or judge_label
                    judge_explanation = first_score.explanation or judge_explanation
                    logger.info("phoenix.evals judge scored faithfulness: %s (%s)", faithfulness_score, judge_label)
            except Exception as exc:  # noqa: BLE001
                logger.warning("phoenix.evals LLM evaluation failed: %s. Using deterministic metrics.", exc)

        results = {
            "citation_precision": citation_precision,
            "chunk_coverage": synth_metrics["chunk_coverage"],
            "citation_density": synth_metrics["citation_density"],
            "outline_coverage": outline_cov,
            "faithfulness": faithfulness_score,
            "faithfulness_label": judge_label,
            "composite_score": round(
                (citation_precision * 0.4) + (outline_cov * 0.3) + (faithfulness_score * 0.3),
                4,
            ),
            "judge_explanation": judge_explanation,
            "trace_id": trace_id,
        }

        # 4. Attach Trace Annotations directly into Phoenix UI via client.traces.add_trace_annotation
        if self._client and trace_id:
            try:
                self._client.traces.add_trace_annotation(
                    trace_id=trace_id,
                    annotation_name="faithfulness",
                    annotator_kind="LLM" if self._llm_classifier else "CODE",
                    label=judge_label,
                    score=faithfulness_score,
                    explanation=judge_explanation,
                )
                self._client.traces.add_trace_annotation(
                    trace_id=trace_id,
                    annotation_name="citation_precision",
                    annotator_kind="CODE",
                    score=citation_precision,
                    explanation=f"Deterministic chunk verification ({len(chunk_ids)} known chunks).",
                )
                logger.info("Successfully pushed evaluations to Phoenix trace: %s", trace_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed logging evaluation annotations to Phoenix trace %s: %s", trace_id, exc)

        return results
