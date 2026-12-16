"""Synthesis loop node: Section-by-section hybrid retrieval, CPU reranking, and grounded drafting."""

from __future__ import annotations

import logging
import re
from typing import Any

from agent.llm import BaseAgentLLM, emit_progress, stream_context
from agent.prompts.synth_prompts import (
    SYNTH_REVISION_SYSTEM_PROMPT,
    SYNTH_SYSTEM_PROMPT,
    build_chunk_alias_map,
    build_synth_revision_user_prompt,
    build_synth_user_prompt,
    rewrite_chunk_aliases_in_text,
)
from agent.state import ResearchState, merge_section_contexts
from mcp_server.tools.search import extract_relevance_terms
from rag.hybrid_retriever import HybridRetriever
from rag.models import ScoredChunk
from rag.reranker import CrossEncoderReranker
from telemetry.spans import rag_retrieval_span, rerank_span

logger = logging.getLogger(__name__)

DEFAULT_MIN_RERANK_SCORE = 0.15

_GENERIC_COVERAGE_TERMS = frozenset({
    "analysis", "architectural", "architecture", "aspect", "aspects",
    "background", "benchmark", "benchmarks", "bottleneck", "bottlenecks",
    "card", "cards", "comparison", "conclusion", "consumer", "context",
    "core", "data", "detail", "details", "each", "empirical", "evaluation",
    "evidence", "factor", "factors", "finding", "findings", "future",
    "general", "gpu", "gpus", "impact", "implication", "implications",
    "introduction", "key", "limitation", "limitations", "mechanism",
    "mechanisms", "memory", "metric", "metrics", "method", "methods",
    "model", "models", "one", "outlook", "overview", "pattern", "patterns",
    "performance", "principle", "principles", "real", "report", "requirement",
    "requirements", "research", "result", "results", "review", "role",
    "section", "sections", "series", "study", "summary", "system", "systems",
    "technical", "technique", "techniques", "test", "testing", "topic",
    "trade", "tradeoff", "tradeoffs", "offs", "workload", "workloads", "world",
})

_LEAKED_XML_BLOCK_PATTERN = re.compile(
    r"<(evidence_passages|evidence_coverage_warning|information_gaps|outline|instructions)>"
    r"[\s\S]*?(?:</\1>|(?=\n#{1,6}\s+)|\Z)",
    re.IGNORECASE,
)
_WRAPPER_TAG_PATTERN = re.compile(
    r"</?(?:evidence_passages|evidence_coverage_warning|information_gaps|current_draft|outline|instructions)>",
    re.IGNORECASE,
)
_LEAKED_PROMPT_SECTION_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+|\*\*)?"
    r"(?:Newly Retrieved Evidence Passages|Verified Evidence Passages|"
    r"Evidence Passages|Evidence Coverage Warning|"
    r"Identified Information Gaps to Address|Information Gaps|"
    r"Full Report Outline Context|Outline|Instructions)\s*:?\*{0,2}[ \t]*\n[\s\S]*?(?=\n#{1,6}[ \t]+|\Z)"
)
_LEAKED_HEADER_LINE_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+|\*\*)?"
    r"(?:Current Section Draft|Current Draft|Target Section(?: to (?:Write|Revise))?|Research Topic)"
    r"\s*:?\*{0,2}[ \t]*(?:\n|$)"
)
_LEAKED_CHUNK_BLOCK_PATTERN = re.compile(
    r"(?m)^[ \t]*\[Chunk\s+[A-Za-z0-9_-]+\](?::|\s*(?:\(|Title:|Section:|Source:))[\s\S]*?(?=\n#{1,6}[ \t]+|\Z)"
)


def sanitize_synthesized_section(text: str) -> str:
    """Strip leaked prompt scaffolding, XML delimiters, and raw [Chunk ...] blocks from section text."""
    if not text:
        return ""

    cleaned = text
    cleaned = _LEAKED_XML_BLOCK_PATTERN.sub("", cleaned)
    cleaned = _WRAPPER_TAG_PATTERN.sub("", cleaned)
    cleaned = _LEAKED_PROMPT_SECTION_PATTERN.sub("", cleaned)
    cleaned = _LEAKED_HEADER_LINE_PATTERN.sub("", cleaned)
    cleaned = _LEAKED_CHUNK_BLOCK_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"(?:\n[ \t]*---[ \t]*)+\Z", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _find_uncovered_section_terms(
    topic: str,
    section_title: str,
    evidence_chunks: list[dict[str, Any]],
    max_terms: int = 6,
) -> list[str]:
    """Identify distinctive topic/section terms absent from all retrieved evidence chunks."""
    if not evidence_chunks:
        return []

    raw_source = f"{topic} {section_title}"
    display_forms: dict[str, str] = {}
    for token in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", raw_source):
        lower = token.lower()
        display_forms.setdefault(lower, token)
        if "-" in lower:
            display_forms.setdefault(lower.replace("-", ""), token)

    candidate_terms = extract_relevance_terms(raw_source)
    # Remove hyphen-joined duplicates if the base hyphenated or split terms are checked cleanly
    distinctive = [
        term for term in sorted(candidate_terms)
        if term not in _GENERIC_COVERAGE_TERMS and not term.isdigit()
    ]
    if not distinctive:
        return []

    evidence_blob = " ".join(
        f"{c.get('page_title', '')} {c.get('heading_path', '')} {c.get('raw_content', '')}"
        for c in evidence_chunks
    )
    evidence_terms = extract_relevance_terms(evidence_blob)

    uncovered: list[str] = []
    seen_display: set[str] = set()
    for term in distinctive:
        if term not in evidence_terms:
            # Skip redundant joined form if the unjoined form is already covered or already listed
            label = display_forms.get(term, term)
            norm_label = label.lower()
            if norm_label not in seen_display:
                uncovered.append(label)
                seen_display.add(norm_label)
            if len(uncovered) >= max_terms:
                break

    return uncovered


def _build_insufficient_evidence_note(section_title: str, topic: str) -> str:
    """Build a deterministic fallback when zero evidence chunks meet the relevance threshold."""
    return (
        f"Insufficient verified evidence was retrieved from indexed web sources to "
        f"support technical claims for **{section_title}** within the context of "
        f"\"{topic}\". Further targeted search and source ingestion are required before "
        f"quantitative specifications or benchmarks can be reported for this section."
    )


async def synthesis_loop(
    state: ResearchState,
    llm: BaseAgentLLM,
    retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    top_candidates: int = 15,
    top_reranked: int = 4,
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
) -> dict[str, Any]:
    """Execute section-by-section grounded drafting loop.

    Hardware & Context Preservation:
    - Restricts prompt contents to only immediate section outline and top-4 reranked chunks.
    - Operates sequentially to strictly preserve single-context 6 GB VRAM budget on consumer GPU.
    - Employs temporary chunk identifiers ([^chunk_id]) to prevent arithmetic hallucination.
    - Emits newly surfaced evidence chunks into state.evidence_chunks channel reducer.
    """
    logger.info(
        "Executing synthesis_loop (iteration=%d). Total outline sections=%d",
        state.iteration_count,
        len(state.outline),
    )

    # Determine sections to synthesize
    if state.iteration_count > 0 and state.sections_to_revise:
        # Targeted revision mode
        sections_to_process = [
            s for s in state.outline
            if any(rev.lower() in s.lower() or s.lower() in rev.lower() for rev in state.sections_to_revise)
        ]
        if not sections_to_process:
            sections_to_process = state.sections_to_revise
        logger.info("Targeted revision mode: revising %d sections", len(sections_to_process))
    else:
        # Full initial synthesis
        sections_to_process = list(state.outline)
        if not sections_to_process:
            sections_to_process = [f"Overview of {state.research_topic}"]

    updated_sections: dict[str, str] = dict(state.sections)
    iter_section_contexts: dict[str, list[dict[str, Any]]] = {}
    all_used_chunks: list[dict[str, Any]] = []

    for idx, section_title in enumerate(sections_to_process, 1):
        logger.info(
            "Synthesizing section [%d/%d]: %s",
            idx,
            len(sections_to_process),
            section_title,
        )
        is_revision = section_title in state.sections
        action_verb = "Revising" if is_revision else "Drafting"
        await emit_progress({
            "node": "synthesis",
            "phase": "started",
            "status": f"{action_verb} section [{idx}/{len(sections_to_process)}]: {section_title}",
            "section": section_title,
            "section_index": idx,
            "total_sections": len(sections_to_process),
            "iteration": state.iteration_count,
            "is_revision": is_revision,
        })

        query = f"{state.research_topic} {section_title}"

        # 1. Hybrid dense + sparse retrieval (Server-side RRF on CPU)
        try:
            with rag_retrieval_span(query=query, top_k=top_candidates, attributes={"session_id": state.session_id}):
                candidates: list[ScoredChunk] = retriever.retrieve(
                    session_id=state.session_id,
                    query=query,
                    top_k=top_candidates,
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("Retrieval failed for query '%s': %s", query, e)
            candidates = []

        # 2. CPU Cross-Encoder Re-Ranking (top-15 -> top-4) with minimum relevance gate
        if candidates:
            try:
                with rerank_span(query=query, candidate_count=len(candidates), top_k=top_reranked):
                    reranked_chunks: list[ScoredChunk] = reranker.rerank(
                        query=query,
                        candidates=candidates,
                        top_n=top_reranked,
                    )
                filtered_chunks = [
                    sc
                    for sc in reranked_chunks
                    if sc.reranker_score is None or sc.reranker_score >= min_rerank_score
                ]
                dropped_count = len(reranked_chunks) - len(filtered_chunks)
                if dropped_count > 0:
                    logger.info(
                        "Filtered %d low-relevance chunks (< %.2f) for section '%s'",
                        dropped_count,
                        min_rerank_score,
                        section_title,
                    )
                evidence_chunk_dicts = [sc.chunk.model_dump() for sc in filtered_chunks]
            except Exception as e:  # noqa: BLE001
                logger.warning("Reranking failed for '%s': %s. Using top un-reranked chunks.", query, e)
                evidence_chunk_dicts = [sc.chunk.model_dump() for sc in candidates[:top_reranked]]
        else:
            evidence_chunk_dicts = []

        if not evidence_chunk_dicts:
            if is_revision:
                logger.info(
                    "No chunks met relevance threshold (>= %.2f) during revision of '%s'; keeping prior draft.",
                    min_rerank_score,
                    section_title,
                )
                prior_clean = sanitize_synthesized_section(state.sections[section_title])
                final_draft = prior_clean or _build_insufficient_evidence_note(
                    section_title, state.research_topic
                )
            else:
                logger.info(
                    "No chunks met relevance threshold (>= %.2f) for '%s'; skipping LLM and emitting gap notice.",
                    min_rerank_score,
                    section_title,
                )
                final_draft = _build_insufficient_evidence_note(
                    section_title, state.research_topic
                )

            updated_sections[section_title] = final_draft
            await emit_progress({
                "node": "synthesis",
                "phase": "section_sync",
                "section": section_title,
                "content": final_draft,
                "iteration": state.iteration_count,
                "is_revision": is_revision,
            })
            continue

        all_used_chunks.extend(evidence_chunk_dicts)
        iter_section_contexts[section_title] = evidence_chunk_dicts

        if evidence_chunk_dicts:
            preview_payload = [
                {
                    "chunk_id": str(c.get("chunk_id", "")),
                    "title": str(c.get("page_title", "") or "Web Source"),
                    "url": str(c.get("source_url", "")),
                    "snippet": str(c.get("raw_content", ""))[:200].replace("\n", " ").strip(),
                }
                for c in evidence_chunk_dicts
                if c.get("chunk_id")
            ]
            if preview_payload:
                await emit_progress({
                    "node": "synthesis",
                    "phase": "evidence",
                    "section": section_title,
                    "evidence_chunks": preview_payload,
                })

        uncovered_terms = _find_uncovered_section_terms(
            topic=state.research_topic,
            section_title=section_title,
            evidence_chunks=evidence_chunk_dicts,
        )
        if uncovered_terms:
            logger.info(
                "Detected uncovered terms for section '%s': %s",
                section_title,
                uncovered_terms,
            )

        # 3. Formulate grounded generation prompt with short c1..cN chunk aliases
        extra_draft_cids = (
            re.findall(r"\[\^([a-zA-Z0-9_-]+)\]", state.sections[section_title])
            if is_revision
            else None
        )
        cid_to_alias, alias_to_cid = build_chunk_alias_map(
            evidence_chunk_dicts,
            extra_chunk_ids=extra_draft_cids,
        )

        if is_revision:
            messages = [
                {"role": "system", "content": SYNTH_REVISION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_synth_revision_user_prompt(
                        section_title=section_title,
                        research_topic=state.research_topic,
                        current_draft=state.sections[section_title],
                        unresolved_gaps=state.unresolved_gaps,
                        new_evidence_chunks=evidence_chunk_dicts,
                        uncovered_terms=uncovered_terms,
                        alias_map=cid_to_alias,
                    ),
                },
            ]
        else:
            messages = [
                {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_synth_user_prompt(
                        section_title=section_title,
                        research_topic=state.research_topic,
                        outline=state.outline,
                        evidence_chunks=evidence_chunk_dicts,
                        uncovered_terms=uncovered_terms,
                        alias_map=cid_to_alias,
                    ),
                },
            ]

        # 4. Invoke SLM
        try:
            with stream_context(
                "synthesis",
                section=section_title,
                iteration=state.iteration_count,
                is_revision=is_revision,
            ):
                draft_text = await llm.agenerate(messages, temperature=0.2, max_tokens=1500)
        except Exception as e:  # noqa: BLE001
            logger.error("Synthesis LLM call failed for section '%s': %s", section_title, e)
            draft_text = f"*(Synthesis failed for this section due to generation error: {e})*"

        raw_trimmed = draft_text.strip()
        clean_draft = sanitize_synthesized_section(raw_trimmed)
        clean_draft = rewrite_chunk_aliases_in_text(clean_draft, alias_to_cid)
        if not clean_draft:
            clean_draft = (
                sanitize_synthesized_section(state.sections[section_title])
                if is_revision
                else _build_insufficient_evidence_note(section_title, state.research_topic)
            )
            if not clean_draft:
                clean_draft = _build_insufficient_evidence_note(section_title, state.research_topic)

        if clean_draft != rewrite_chunk_aliases_in_text(raw_trimmed, alias_to_cid):
            logger.warning(
                "Sanitized prompt leakage from section '%s' (%d -> %d chars)",
                section_title,
                len(raw_trimmed),
                len(clean_draft),
            )
            await emit_progress({
                "node": "synthesis",
                "phase": "section_sync",
                "section": section_title,
                "content": clean_draft,
                "iteration": state.iteration_count,
                "is_revision": is_revision,
            })

        updated_sections[section_title] = clean_draft

    # Deduplicate newly used chunks against existing state.evidence_chunks
    existing_cids = {str(c.get("chunk_id", "")) for c in state.evidence_chunks}
    new_chunks_to_record = []
    for chunk_dict in all_used_chunks:
        cid = str(chunk_dict.get("chunk_id", ""))
        if cid and cid not in existing_cids:
            new_chunks_to_record.append(chunk_dict)
            existing_cids.add(cid)

    return {
        "sections": updated_sections,
        "section_contexts": merge_section_contexts(state.section_contexts, iter_section_contexts),
        "sections_to_revise": [],
        "evidence_chunks": new_chunks_to_record,
    }
