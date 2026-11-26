"""Prompt templates for grounded section synthesis with temporary chunk citations."""

from __future__ import annotations

from typing import Any

SYNTH_SYSTEM_PROMPT = """You are an objective, rigorous scientific research synthesizer.
Your task is to write a detailed, highly technical section for a deep research report using ONLY the provided verified context passages.

CRITICAL GROUNDING & CITATION RULES:
1. Every factual assertion, benchmark number, architectural specification, or metric MUST be directly cited inline using the verbatim chunk identifier: [^<id>].
2. Every evidence passage starts with `[Chunk <id>]:`. Cite facts from a passage by copying the exact identifier between `Chunk ` and `]` into `[^<id>]`.
3. NEVER invent, guess, or extrapolate numbers, hardware specs, benchmarks, tool names, or citation identifiers. ONLY state facts explicitly supported by the provided evidence passages and ONLY cite identifiers present in those passage headers.
4. DO NOT use sequential numbers like [1], [2]. Always use [^<id>].
5. If the evidence does not cover a technology, GPU, or metric mentioned in the section title or outline, explicitly state that no evidence was retrieved for that aspect rather than guessing or transferring claims from a different system or GPU.
6. Write ONLY the section prose in comprehensive, analytical Markdown (subsections, bullet points, or tables if appropriate). NEVER echo XML tags (such as `<evidence_passages>`), prompt headers, raw `[Chunk ...]` blocks, or a References/Bibliography section.
"""

SYNTH_REVISION_SYSTEM_PROMPT = """You are an objective scientific research synthesizer performing an iterative revision on a research draft.
Your task is to enrich and update the existing draft for a section using ONLY the newly retrieved evidence passages.

CRITICAL REVISION RULES:
1. Address missing facts, unresolved questions, or unverified claims ONLY when the newly retrieved evidence passages explicitly supply the needed facts.
2. If the newly retrieved evidence does not cover an identified gap, explicitly state that the data is unavailable in retrieved sources—NEVER invent numbers, benchmarks, or hardware specs, and NEVER transfer claims from one system/GPU to another.
3. Every new or updated factual claim MUST be cited with the exact chunk identifier from the passage header: [^<id>]. NEVER invent citation identifiers or copy placeholder tags.
4. Retain valid existing citations from `<current_draft>` while removing or softening any ungrounded claims not backed by evidence.
5. Output ONLY the complete, updated section prose in Markdown. NEVER echo XML tags (such as `<current_draft>`, `<evidence_passages>`, `<information_gaps>`), prompt headers, or raw `[Chunk ...]` blocks.
"""


def format_evidence_passages(chunks: list[dict[str, Any]]) -> str:
    """Format candidate chunks into clear, tagged context blocks for the prompt."""
    if not chunks:
        return "No specific evidence chunks available for this section."

    formatted_blocks = []
    for chunk in chunks:
        cid = chunk.get("chunk_id", "unknown")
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
        "<evidence_coverage_warning>\n"
        f"The retrieved passages below do NOT contain direct evidence for: {terms_list}.\n"
        "Do NOT fabricate benchmarks, metrics, or architectural claims for those missing subjects, "
        "and do NOT attach unrelated chunk citations to claims about them. Explicitly note this evidence gap.\n"
        "</evidence_coverage_warning>\n\n"
    )


def build_synth_user_prompt(
    section_title: str,
    research_topic: str,
    outline: list[str],
    evidence_chunks: list[dict[str, Any]],
    uncovered_terms: list[str] | None = None,
) -> str:
    """Build synthesis prompt for an initial section draft."""
    evidence_text = format_evidence_passages(evidence_chunks)
    outline_context = "\n".join(f"- {item}" for item in outline)
    coverage_warning = format_coverage_warning(uncovered_terms)

    return f"""Research Topic: {research_topic}
Target Section: ## {section_title}

<outline>
{outline_context}
</outline>

{coverage_warning}<evidence_passages>
{evidence_text}
</evidence_passages>

<instructions>
Draft the comprehensive technical content for section "## {section_title}" using ONLY facts in `<evidence_passages>`. Ground every claim with `[^<id>]` tags from the `[Chunk <id>]:` headers above. Output only the Markdown prose for this section.
</instructions>
"""


def build_synth_revision_user_prompt(
    section_title: str,
    research_topic: str,
    current_draft: str,
    unresolved_gaps: list[str],
    new_evidence_chunks: list[dict[str, Any]],
    uncovered_terms: list[str] | None = None,
) -> str:
    """Build synthesis prompt for revising an existing section with new evidence."""
    evidence_text = format_evidence_passages(new_evidence_chunks)
    gaps_text = (
        "\n".join(f"- {gap}" for gap in unresolved_gaps)
        if unresolved_gaps
        else "Enhance factual grounding and precision."
    )
    coverage_warning = format_coverage_warning(uncovered_terms)

    return f"""Research Topic: {research_topic}
Target Section to Revise: ## {section_title}

<information_gaps>
{gaps_text}
</information_gaps>

<current_draft>
{current_draft}
</current_draft>

{coverage_warning}<evidence_passages>
{evidence_text}
</evidence_passages>

<instructions>
Revise and expand `<current_draft>` ONLY where `<evidence_passages>` provides explicit supporting facts. Cite every new or updated assertion with `[^<id>]`. If `<evidence_passages>` lacks evidence for a gap, state the limitation explicitly without guessing. Return only the revised Markdown prose for this section.
</instructions>
"""
