"""Native Ragas evaluation harness for DeepSearch-Local (section-level Ragas + deterministic report checks)."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import Any

from pydantic import BaseModel
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    Faithfulness,
)

from eval.metrics import evaluate_grounded_synthesis
from eval.ragas_adapters import (
    FastEmbedRagasEmbeddings,
    JudgeConfig,
    build_ragas_llm,
    resolve_judge_configs,
)

logger = logging.getLogger(__name__)

# Matches compiled numerical markers like [1], [2] (excluding markdown links like [1](url))
COMPILED_CITATION_REGEX = re.compile(r"(?<!\[)\[(\d+)\](?!\()")
_CODE_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")

RESEARCH_RIGOR_RUBRICS = {
    "score1_description": "Off-topic, heavily hallucinated, incoherent, or lacks factual support.",
    "score2_description": "Superficial coverage with unsupported claims or major logical omissions.",
    "score3_description": "Partially addresses the prompt with acceptable grounding but misses key technical details.",
    "score4_description": "Well-structured, mostly grounded in sources, and covers major research angles accurately.",
    "score5_description": "Comprehensive, rigorously grounded, directly answers the prompt with clear technical precision.",
}


def _safe_float(value: Any, default: float | None = None) -> float | None:
    """Convert Ragas numeric outputs safely, turning NaN/inf into default."""
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num) or math.isinf(num):
        return default
    return round(num, 4)


def _mean_defined(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _compute_composite_score(
    faith: float | None,
    relevancy: float | None,
    ctx_prec: float | None,
    citation_precision: float | None,
    citation_diversity: float | None = None,
    unmatched_citations: int | None = None,
) -> float:
    """Compute weighted reference-free composite score, renormalizing over available metrics."""
    unmatched_score = (
        round(1.0 / (1.0 + max(int(unmatched_citations), 0)), 4)
        if unmatched_citations is not None
        else None
    )
    weighted_terms = [
        (faith, 0.30),
        (relevancy, 0.25),
        (ctx_prec, 0.15),
        (citation_precision, 0.10),
        (citation_diversity, 0.10),
        (unmatched_score, 0.10),
    ]
    available = [(val, weight) for val, weight in weighted_terms if val is not None]
    if not available:
        return 0.0
    total_weight = sum(weight for _, weight in available)
    raw_score = round(sum(val * weight for val, weight in available) / total_weight, 4)
    has_zero_valid_citations = (
        citation_precision == 0.0
        and (citation_diversity is None or citation_diversity == 0.0)
    )
    if has_zero_valid_citations:
        return round(min(raw_score, 0.35), 4)
    return raw_score


def _compute_deterministic_metrics(
    report: str,
    ground_truth_sources: list[dict[str, Any]] | None,
    citation_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute deterministic citation precision, chunk coverage, density, and citation diversity."""
    chunk_ids: list[str] = []
    for src in ground_truth_sources or []:
        cid = src.get("chunk_id") or src.get("id")
        if cid:
            chunk_ids.append(str(cid))

    # First check draft [^chunk_id] style via eval.metrics
    synth_metrics = evaluate_grounded_synthesis(report, context_chunks=chunk_ids)
    citation_precision = synth_metrics["citation_precision"]
    chunk_coverage = synth_metrics["chunk_coverage"]
    citation_density = synth_metrics["citation_density"]
    unique_citations = len(set(synth_metrics.get("valid_citations", [])))
    unmatched_citations = len(synth_metrics.get("hallucinated_citations", []))

    # If the report is already compiled with [1], [2] markers and citation_map is provided,
    # score compiled [N] markers alongside any untouched [^tag] markers left by the compiler.
    if citation_map:
        prose_only = _CODE_SPAN_RE.sub("", report)
        max_plausible_ref = max(len(citation_map) * 2, 20)
        compiled_nums = [
            n
            for n in COMPILED_CITATION_REGEX.findall(prose_only)
            if n in citation_map or (1 <= int(n) <= max_plausible_ref and len(n) <= 2)
        ]
        remaining_draft_tags = synth_metrics["citation_count"]
        total_refs = len(compiled_nums) + remaining_draft_tags
        if total_refs > 0:
            valid_nums = [n for n in compiled_nums if n in citation_map]
            invalid_nums = [n for n in compiled_nums if n not in citation_map]
            unique_citations = len(set(valid_nums))
            unmatched_citations = len(invalid_nums) + remaining_draft_tags
            citation_precision = round(len(valid_nums) / total_refs, 4)
            cited_cids = {
                str(citation_map[n].get("chunk_id", ""))
                for n in valid_nums
                if citation_map[n].get("chunk_id")
            }
            if chunk_ids:
                chunk_coverage = round(len(cited_cids & set(chunk_ids)) / len(set(chunk_ids)), 4)
            else:
                chunk_coverage = round(len(set(valid_nums)) / max(len(citation_map), 1), 4)
            word_count = max(len(report.split()), 1)
            citation_density = round((total_refs / word_count) * 100.0, 2)

    citation_diversity = round(min(unique_citations / 5.0, 1.0), 4)
    return {
        "citation_precision": citation_precision,
        "chunk_coverage": chunk_coverage,
        "citation_density": citation_density,
        "unique_citations": unique_citations,
        "unmatched_citations": unmatched_citations,
        "citation_diversity": citation_diversity,
    }


def _truncate_contexts(contexts: list[str], max_chunks: int = 12, max_chars: int = 1800) -> list[str]:
    """Trim retrieved contexts to prevent judge prompt overflow while preserving top-ranked chunks."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for ctx in contexts:
        text = (ctx or "").strip()
        if not text:
            continue
        snippet = text[:max_chars]
        if snippet not in seen:
            seen.add(snippet)
            cleaned.append(snippet)
        if len(cleaned) >= max_chunks:
            break
    return cleaned


class RagasEvaluator:
    """Evaluates DeepSearch-Local section drafts and compiled reports using native Ragas metrics."""

    def __init__(
        self,
        judge_provider: str | None = None,
        judge_model: str | None = None,
        force_mock: bool = False,
        embeddings: FastEmbedRagasEmbeddings | None = None,
        judge_llm: Any = None,
        allow_fallback: bool = False,
    ) -> None:
        self.force_mock = force_mock
        self.judge_provider = judge_provider
        self.judge_model = judge_model
        self.allow_fallback = allow_fallback
        self._embeddings = embeddings
        self._judge_configs: list[JudgeConfig] = (
            [] if force_mock else resolve_judge_configs(judge_provider, judge_model)
        )
        self._active_judge_config: JudgeConfig | None = (
            self._judge_configs[0] if self._judge_configs else None
        )
        self._judge_llm = judge_llm

    @property
    def judge_label(self) -> str:
        if self.force_mock:
            return "mock-deterministic"
        if self._active_judge_config:
            return self._active_judge_config.label
        if self._judge_llm is not None:
            return "custom-ragas-llm"
        return "unavailable-fallback"

    def _get_embeddings(self) -> FastEmbedRagasEmbeddings:
        if self._embeddings is None:
            self._embeddings = FastEmbedRagasEmbeddings()
        return self._embeddings

    def _get_llm(self) -> Any:
        if self._judge_llm is not None:
            return self._judge_llm
        if not self._judge_configs:
            return None
        self._active_judge_config = self._judge_configs[0]
        self._judge_llm = build_ragas_llm(self._active_judge_config)
        return self._judge_llm

    def _rotate_fallback_judge(self) -> bool:
        """Advance to the next configured judge provider if fallback is enabled."""
        if not self.allow_fallback or len(self._judge_configs) <= 1:
            return False
        self._judge_configs.pop(0)
        self._active_judge_config = self._judge_configs[0]
        self._judge_llm = build_ragas_llm(self._active_judge_config)
        logger.warning("Rotated Ragas judge fallback to '%s'", self._active_judge_config.label)
        return True

    async def apreflight_judge(self) -> str:
        """Verify the active Ragas Judge LLM responds to structured output."""
        if self.force_mock:
            return self.judge_label

        class _JudgePing(BaseModel):
            ok: bool

        while True:
            llm = self._get_llm()
            if llm is None:
                raise RuntimeError("No Ragas Judge LLM configured.")
            try:
                await llm.agenerate('Return {"ok": true}', _JudgePing)
                logger.info("Ragas judge preflight passed: %s", self.judge_label)
                return self.judge_label
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ragas judge preflight failed on %s: %s", self.judge_label, exc)
                if not self._rotate_fallback_judge():
                    raise RuntimeError(
                        f"Ragas judge preflight failed on {self.judge_label}: {exc}"
                    ) from exc

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """Return True if exception indicates transient rate limiting (HTTP 429)."""
        msg = str(exc).lower()
        return "429" in msg or "rate limit" in msg or "ratelimit" in msg or "too many requests" in msg

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        """Return True if exception indicates a transient request timeout."""
        msg = str(exc).lower()
        return "timed out" in msg or "timeout" in msg

    @staticmethod
    def _is_provider_level_error(exc: Exception) -> bool:
        """Return True if exception indicates auth/quota/connectivity failure of the judge endpoint."""
        msg = str(exc).lower()
        indicators = (
            "401",
            "402",
            "403",
            "404",
            "permission",
            "unauthorized",
            "api key",
            "credits",
            "connection",
            "service unavailable",
        )
        return any(tok in msg for tok in indicators)

    async def _score_metric_safe(self, metric_name: str, coro_factory: Any) -> tuple[float | None, str | None]:
        """Run a Ragas metric coroutine with 429/timeout backoff; fail loudly on provider errors when fallback is disabled."""
        rate_limit_retries = 0
        timeout_retries = 0
        backoff_schedule = (15.0, 30.0, 60.0, 120.0)
        while True:
            try:
                res = await coro_factory()
                val = _safe_float(getattr(res, "value", res))
                reason = getattr(res, "reason", None)
                return val, reason
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ragas metric '%s' failed on %s: %s", metric_name, self.judge_label, exc)
                if self._is_rate_limit_error(exc):
                    if rate_limit_retries < len(backoff_schedule):
                        delay = backoff_schedule[rate_limit_retries]
                        rate_limit_retries += 1
                        logger.info(
                            "Rate-limited on %s; sleeping %.1fs before retry %d/%d...",
                            self.judge_label,
                            delay,
                            rate_limit_retries,
                            len(backoff_schedule),
                        )
                        await asyncio.sleep(delay)
                        continue
                    if self._rotate_fallback_judge():
                        rate_limit_retries = 0
                        continue
                    if not self.allow_fallback:
                        raise RuntimeError(
                            f"Ragas metric '{metric_name}' exhausted rate-limit retries on {self.judge_label}: {exc}"
                        ) from exc
                elif self._is_timeout_error(exc):
                    if timeout_retries < 2:
                        timeout_retries += 1
                        logger.info(
                            "Timeout on %s; retrying %d/2 after 5s...",
                            self.judge_label,
                            timeout_retries,
                        )
                        await asyncio.sleep(5.0)
                        continue
                    if self._rotate_fallback_judge():
                        timeout_retries = 0
                        continue
                    if not self.allow_fallback:
                        raise RuntimeError(
                            f"Ragas metric '{metric_name}' timed out after retries on {self.judge_label}: {exc}"
                        ) from exc
                elif self._is_provider_level_error(exc):
                    if self._rotate_fallback_judge():
                        rate_limit_retries = 0
                        continue
                    if not self.allow_fallback:
                        raise RuntimeError(
                            f"Ragas judge error for '{metric_name}' on {self.judge_label}: {exc}"
                        ) from exc
                return None, f"Error: {exc}"

    async def aevaluate_section_samples(
        self,
        topic: str,
        section_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Evaluate per-section synthesis drafts against their retrieved chunks (up to 12 across iterations).

        Each item in `section_records` should include:
            - `section_title`: str
            - `draft`: str
            - `contexts`: list[str]
        """
        if not section_records:
            return {"sections": [], "averages": {}}

        llm = None if self.force_mock else self._get_llm()
        per_section_results: list[dict[str, Any]] = []

        if llm is None or self.force_mock:
            for rec in section_records:
                per_section_results.append({
                    "section_title": rec.get("section_title", ""),
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "context_precision": None,
                    "chunk_count": len(rec.get("contexts", [])),
                })
            return {"sections": per_section_results, "averages": {}}

        embeddings = self._get_embeddings()

        for rec in section_records:
            title = str(rec.get("section_title", "")).strip()
            draft = str(rec.get("draft", "")).strip()
            contexts = _truncate_contexts([str(c) for c in rec.get("contexts", [])], max_chunks=12)
            query = f"{topic}: {title}".strip(": ")

            if not draft or not contexts:
                per_section_results.append({
                    "section_title": title,
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "context_precision": None,
                    "chunk_count": len(contexts),
                })
                continue

            faith_val, _ = await self._score_metric_safe(
                f"section_faithfulness[{title}]",
                lambda q=query, d=draft, c=contexts: Faithfulness(llm=self._get_llm()).ascore(
                    user_input=q, response=d, retrieved_contexts=c
                ),
            )
            rel_val, _ = await self._score_metric_safe(
                f"section_answer_relevancy[{title}]",
                lambda q=query, d=draft: AnswerRelevancy(
                    llm=self._get_llm(), embeddings=embeddings, strictness=2
                ).ascore(user_input=q, response=d),
            )
            cp_val, _ = await self._score_metric_safe(
                f"section_context_precision[{title}]",
                lambda q=query, d=draft, c=contexts: ContextPrecisionWithoutReference(
                    llm=self._get_llm()
                ).ascore(user_input=q, response=d, retrieved_contexts=c),
            )

            per_section_results.append({
                "section_title": title,
                "faithfulness": faith_val,
                "answer_relevancy": rel_val,
                "context_precision": cp_val,
                "chunk_count": len(contexts),
            })

        averages = {
            "section_faithfulness": _mean_defined([s["faithfulness"] for s in per_section_results]),
            "section_answer_relevancy": _mean_defined([s["answer_relevancy"] for s in per_section_results]),
            "section_context_precision": _mean_defined([s["context_precision"] for s in per_section_results]),
        }
        return {"sections": per_section_results, "averages": averages}

    async def aevaluate_report(
        self,
        topic: str,
        report: str,
        retrieved_contexts: list[str] | None = None,
        reference: str | None = None,
        expected_outline_topics: list[str] | None = None,
        ground_truth_sources: list[dict[str, Any]] | None = None,
        citation_map: dict[str, dict[str, str]] | None = None,
        section_records: list[dict[str, Any]] | None = None,
        run_ragas: bool = True,
    ) -> dict[str, Any]:
        """Run section-level Ragas (live mode) or deterministic proxy checks (--no-ragas/mock) plus citation metrics."""
        det = _compute_deterministic_metrics(
            report=report,
            ground_truth_sources=ground_truth_sources,
            citation_map=citation_map,
        )

        # Build retrieved_contexts from ground_truth_sources if not explicitly passed
        contexts = list(retrieved_contexts or [])
        if not contexts and ground_truth_sources:
            contexts = [
                str(src.get("content") or src.get("raw_content") or src.get("snippet") or "")
                for src in ground_truth_sources
            ]
        contexts = _truncate_contexts(contexts, max_chunks=6)

        ragas_metrics: dict[str, Any] = {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
            "context_entity_recall": None,
            "factual_correctness": None,
            "aspect_critique_score": None,
            "aspect_critique_raw": None,
            "aspect_critique_reason": None,
        }
        section_eval: dict[str, Any] = {"sections": [], "averages": {}}

        llm = None if (self.force_mock or not run_ragas) else self._get_llm()

        if self.force_mock or not run_ragas:
            # Deterministic offline baseline proxies for CI / --no-ragas runs (reference-free)
            ragas_metrics["faithfulness"] = det["citation_precision"]
            ragas_metrics["context_precision"] = 1.0 if contexts else 0.0
            if reference:
                ragas_metrics["context_recall"] = det["chunk_coverage"]
                ragas_metrics["context_entity_recall"] = det["chunk_coverage"]
            if section_records:
                section_eval = await self.aevaluate_section_samples(topic, section_records)
        elif llm is not None and section_records:
            # Section-level Ragas only (avoids unfair 6-chunk truncation across multi-section reports)
            section_eval = await self.aevaluate_section_samples(topic, section_records)

        # Compute transparent reference-free composite score from section-level Ragas + citation precision
        sec_avgs = section_eval.get("averages", {})
        faith = (
            sec_avgs.get("section_faithfulness")
            if sec_avgs.get("section_faithfulness") is not None
            else (
                ragas_metrics["faithfulness"]
                if ragas_metrics["faithfulness"] is not None
                else det["citation_precision"]
            )
        )
        relevancy = sec_avgs.get("section_answer_relevancy")
        ctx_prec = (
            sec_avgs.get("section_context_precision")
            if sec_avgs.get("section_context_precision") is not None
            else (
                ragas_metrics["context_precision"]
                if ragas_metrics["context_precision"] is not None
                else det["chunk_coverage"]
            )
        )
        composite = _compute_composite_score(
            faith=faith,
            relevancy=relevancy,
            ctx_prec=ctx_prec,
            citation_precision=det["citation_precision"],
            citation_diversity=det["citation_diversity"],
            unmatched_citations=det["unmatched_citations"],
        )

        return {
            **det,
            **ragas_metrics,
            "section_averages": section_eval.get("averages", {}),
            "section_details": section_eval.get("sections", []),
            "composite_score": composite,
            "judge_model": self.judge_label,
            "mode": "mock" if (self.force_mock or not run_ragas) else "ragas",
        }

    def evaluate(
        self,
        report: str,
        ground_truth_sources: list[dict[str, Any]],
        expected_outline_topics: list[str] | None = None,
        topic: str = "",
        reference: str | None = None,
    ) -> dict[str, Any]:
        """Synchronous convenience wrapper returning report-level Ragas + deterministic metrics."""
        inferred_topic = topic or (expected_outline_topics[0] if expected_outline_topics else "Research Report")
        coro = self.aevaluate_report(
            topic=inferred_topic,
            report=report,
            ground_truth_sources=ground_truth_sources,
            expected_outline_topics=expected_outline_topics,
            reference=reference,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Avoid nested loop errors if called from an already-running event loop
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(coro)).result()
        return asyncio.run(coro)
