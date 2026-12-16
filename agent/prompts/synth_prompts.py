"""Prompt templates for grounded section synthesis with temporary chunk citations."""

from __future__ import annotations

import re
from typing import Any

_CITATION_TAG_RE = re.compile(r"\[\^([a-zA-Z0-9_-]+)\]")

SYNTH_SYSTEM_PROMPT = """You are an objective, rigorous scientific research synthesizer.
Your task is to write a detailed, highly technical section for a deep research report using ONLY the provided verified context passages.

CRITICAL GROUNDING & CITATION RULES:
1. Every factual assertion, benchmark number, architectural specification, or metric MUST be directly cited inline using the verbatim chunk identifier: [^<id>].
2. Every evidence passage starts with `[Chunk <id>]:`. Cite facts from a passage by copying the EXACT identifier between `Chunk ` and `]` into `[^<id>]` (for example `[^c1]`).
3. NEVER invent, guess, or extrapolate numbers, hardware specs, future trends, limitations, or citation identifiers. ONLY state facts explicitly supported by the Evidence Passages and ONLY cite identifiers present in the Allowed Citation Tags list.
4. NEVER use plain numeric brackets like `[1]` or `[2]` or section heading names as citations.
5. If the Evidence Passages do not cover a technology, GPU, limitation, future direction, or metric mentioned in the section title or outline, explicitly write: *"Retrieved sources do not provide evidence on [aspect]."* without attaching any citation or extrapolating.
6. Write ONLY the section prose in comprehensive, analytical Markdown (subsections, bullet points, or tables if appropriate). NEVER echo prompt headings, raw `[Chunk ...]` blocks, or a References/Bibliography section.
"""

SYNTH_REVISION_SYSTEM_PROMPT = """You are an objective scientific research synthesizer performing an iterative revision on a research draft.
Your task is to enrich and update the existing draft for a section using ONLY the newly retrieved evidence passages.

CRITICAL REVISION RULES:
1. Address missing facts, unresolved questions, or unverified claims ONLY when the Evidence Passages explicitly supply the needed facts.
2. If the Evidence Passages do not cover an identified gap, limitation, or future direction, explicitly state that retrieved sources do not report it—NEVER invent numbers, benchmarks, or hardware specs, and NEVER extrapolate beyond the text.
3. Every new or updated factual claim MUST be cited with the EXACT identifier from the Allowed Citation Tags list (`[^<id>]`, for example `[^c1]`). NEVER invent sequential numbers or cite prompt section names.
4. Retain valid existing citations from the Current Draft while removing or softening any ungrounded claims not backed by evidence.
5. Output ONLY the complete, updated section prose in Markdown. NEVER echo prompt headings or raw `[Chunk ...]` blocks.
"""


def build_chunk_alias_map(
    chunks: list[dict[str, Any]],
    extra_chunk_ids: list[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Map canonical chunk_ids to short c1..cN aliases and back."""
    cid_to_alias: dict[str, str] = {}
    alias_to_cid: dict[str, str] = {}
    counter = 1
    for cid in [*(str(c.get("chunk_id", "")).strip() for c in chunks), *(extra_chunk_ids or [])]:
        if cid and cid not in cid_to_alias:
            alias = f"c{counter}"
            cid_to_alias[cid] = alias
            alias_to_cid[alias] = cid
            counter += 1
    return cid_to_alias, alias_to_cid


def rewrite_chunk_aliases_in_text(text: str, mapping: dict[str, str]) -> str:
    """Rewrite [^id] markers using a deterministic ID mapping while preserving unknown tags."""
    if not text or not mapping:
        return text

    def _replace(match: re.Match[str]) -> str:
        tag = match.group(1).strip()
        mapped = mapping.get(tag)
        return f"[^{mapped}]" if mapped else match.group(0)

    return _CITATION_TAG_RE.sub(_replace, text)


def format_evidence_passages(
    chunks: list[dict[str, Any]],
    alias_map: dict[str, str] | None = None,
) -> str:
    """Format candidate chunks into clear, tagged context blocks for the prompt."""
    if not chunks:
        return "No specific evidence chunks available for this section."

    formatted_blocks = []
    for chunk in chunks:
        raw_cid = str(chunk.get("chunk_id", "unknown")).strip() or "unknown"
        cid = alias_map.get(raw_cid, raw_cid) if alias_map else raw_cid
        url = chunk.get("source_url", "")
        title = chunk.get("page_title", "")
        heading = chunk.get("heading_path", "")
        content = chunk.get("raw_content", "").strip()

        meta_parts = []
        if title:
            meta_parts.append(f"Title: {title}")
        if heading:
            meta_parts.append(f"Section: {heading}")
        if url:
            meta_parts.append(f"Source: {url}")

        meta_suffix = f" ({' | '.join(meta_parts)})" if meta_parts else ""
        block = f"[Chunk {cid}]:{meta_suffix}\n{content}"
        formatted_blocks.append(block)

    return "\n\n---\n\n".join(formatted_blocks)


def format_coverage_warning(uncovered_terms: list[str] | None) -> str:
    """Format an explicit warning when key section/topic terms are missing from retrieved chunks."""
    if not uncovered_terms:
        return ""

    terms_list = ", ".join(uncovered_terms)
    return (
        "### Evidence Coverage Warning\n"
        f"The retrieved passages below do NOT contain direct evidence for: {terms_list}.\n"
        "Do NOT fabricate benchmarks, metrics, or architectural claims for those missing subjects, "
        "and do NOT attach unrelated chunk citations to claims about them. Explicitly note this evidence gap.\n\n"
    )


def _format_allowed_citation_tags(
    chunks: list[dict[str, Any]],
    alias_map: dict[str, str] | None = None,
) -> str:
    """Return a comma-separated whitelist of exact [^chunk_id] tags for the prompt."""
    tags: list[str] = []
    for c in chunks:
        raw_cid = str(c.get("chunk_id") or "").strip()
        if raw_cid:
            cid = alias_map.get(raw_cid, raw_cid) if alias_map else raw_cid
            tags.append(f"[^{cid}]")
    return ", ".join(dict.fromkeys(tags)) or "(none)"


def build_synth_user_prompt(
    section_title: str,
    research_topic: str,
    outline: list[str],
    evidence_chunks: list[dict[str, Any]],
    uncovered_terms: list[str] | None = None,
    alias_map: dict[str, str] | None = None,
) -> str:
    """Build synthesis prompt for an initial section draft."""
    effective_map = alias_map if alias_map is not None else build_chunk_alias_map(evidence_chunks)[0]
    evidence_text = format_evidence_passages(evidence_chunks, alias_map=effective_map)
    outline_context = "\n".join(f"- {item}" for item in outline)
    coverage_warning = format_coverage_warning(uncovered_terms)
    allowed_tags = _format_allowed_citation_tags(evidence_chunks, alias_map=effective_map)

    return f"""Research Topic: {research_topic}
Target Section: ## {section_title}

### Outline
{outline_context}

{coverage_warning}### Evidence Passages
{evidence_text}

### Instructions
Draft the comprehensive technical content for section "## {section_title}" using ONLY facts in the Evidence Passages above.
Allowed Citation Tags (copy verbatim): {allowed_tags}
If the Evidence Passages lack evidence for an aspect (including limitations or future work), state that retrieved sources do not report it without guessing or attaching a citation. Output only the Markdown prose for this section.
"""


def build_synth_revision_user_prompt(
    section_title: str,
    research_topic: str,
    current_draft: str,
    unresolved_gaps: list[str],
    new_evidence_chunks: list[dict[str, Any]],
    uncovered_terms: list[str] | None = None,
    alias_map: dict[str, str] | None = None,
) -> str:
    """Build synthesis prompt for revising an existing section with new evidence."""
    effective_map = alias_map if alias_map is not None else build_chunk_alias_map(new_evidence_chunks)[0]
    evidence_text = format_evidence_passages(new_evidence_chunks, alias_map=effective_map)
    gaps_text = (
        "\n".join(f"- {gap}" for gap in unresolved_gaps)
        if unresolved_gaps
        else "Enhance factual grounding and precision."
    )
    coverage_warning = format_coverage_warning(uncovered_terms)
    allowed_tags = _format_allowed_citation_tags(new_evidence_chunks, alias_map=effective_map)
    aliased_draft = rewrite_chunk_aliases_in_text(current_draft, effective_map)

    return f"""Research Topic: {research_topic}
Target Section to Revise: ## {section_title}

### Information Gaps
{gaps_text}

### Current Draft
{aliased_draft}

{coverage_warning}### Evidence Passages
{evidence_text}

### Instructions
Revise and expand the Current Draft above ONLY where the Evidence Passages provide explicit supporting facts.
Allowed New Citation Tags (copy verbatim): {allowed_tags}
If the Evidence Passages lack evidence for a gap, state the limitation explicitly without guessing. Return only the revised Markdown prose for this section.
"""
