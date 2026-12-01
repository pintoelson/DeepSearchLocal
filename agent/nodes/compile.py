"""Compiler node: Two-pass citation normalization, bibliography compilation, and ephemeral teardown."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from agent.nodes.synth import sanitize_synthesized_section
from agent.state import ResearchState
from rag.vector_store import EphemeralVectorStore

logger = logging.getLogger(__name__)

# Matches [^chunk_id] syntax
CITATION_TAG_PATTERN = re.compile(r"\[\^([a-zA-Z0-9_-]+)\]")
# Only skip prepending "## {title}" when the draft already begins with an H2 heading
SECTION_H2_PREFIX_PATTERN = re.compile(r"^##(?!#)\s+")
ADJACENT_DUP_CITATION_PATTERN = re.compile(r"\[(\d+)\](?:[ \t]*\[\1\])+")
_ORPHAN_SENTINEL = "\x00"
_CODE_SEGMENT_PATTERN = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)")
_INLINE_MATH_PATTERN = re.compile(
    r"(?<!\\)(?<!\$)\$(?!\$)(?!\s)([^\n$]+?)(?<!\s)(?<!\\)\$(?!\$)(?!\d)"
)


def _normalize_reference_url(url: str) -> str:
    """Normalize a source URL so duplicate chunks from the same page share one reference."""
    cleaned = url.strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if not parsed.scheme or not parsed.netloc:
        return cleaned.rstrip("/")
    return urlunsplit((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        parsed.path.rstrip("/"),
        parsed.query,
        "",
    ))


def _clean_orphan_citation_whitespace(text: str) -> str:
    """Collapse stray spaces left behind when orphan [^chunk_id] tags are stripped."""
    if _ORPHAN_SENTINEL not in text:
        return text

    # Strip spaces + sentinel before closing punctuation (e.g., "GPUs \x00." -> "GPUs.")
    cleaned = re.sub(r"[ \t]*(?:\x00[ \t]*)+(?=[.,;:!?)\]}])", "", text)
    # Strip sentinel + trailing spaces immediately after opening brackets
    cleaned = re.sub(r"(?<=[(\[{])[ \t]*(?:\x00[ \t]*)+", "", cleaned)
    # Strip sentinel + spaces at the beginning of a line
    cleaned = re.sub(r"(?m)^[ \t]*(?:\x00[ \t]*)+", "", cleaned)
    # Strip spaces + sentinel at the end of a line
    cleaned = re.sub(r"(?m)(?:[ \t]*\x00)+[ \t]*$", "", cleaned)
    # Collapse spaces around sentinels between two non-whitespace tokens (e.g., "a \x00 b" -> "a b")
    cleaned = re.sub(r"(?<=\S)[ \t]+(?:\x00[ \t]*)+(?=\S)", " ", cleaned)
    return cleaned.replace(_ORPHAN_SENTINEL, "")


def normalize_inline_latex_spacing(markdown: str) -> str:
    """Insert missing whitespace around inline $...$ spans adjacent to prose tokens."""
    if "$" not in markdown:
        return markdown

    segments = _CODE_SEGMENT_PATTERN.split(markdown)
    for idx in range(0, len(segments), 2):
        segment = segments[idx]
        if "$" not in segment:
            continue

        def _pad_math(match: re.Match[str], src: str = segment) -> str:
            start, end = match.span()
            prefix = " " if start > 0 and re.match(r"[A-Za-z0-9%]", src[start - 1]) else ""
            suffix = " " if end < len(src) and re.match(r"[A-Za-z0-9]", src[end]) else ""
            return f"{prefix}{match.group(0)}{suffix}"

        segments[idx] = _INLINE_MATH_PATTERN.sub(_pad_math, segment)

    return "".join(segments)


def compiler_node(
    state: ResearchState,
    vector_store: EphemeralVectorStore | None = None,
) -> dict[str, Any]:
    """Execute the final compilation superstep.

    Responsibilities:
    1. Consolidate section drafts in logical outline order.
    2. Pass 2 Citation Resolution:
       - Normalizes temporary chunk hash tags ([^chunk_hash]) into sequential numeric markers ([1], [2]).
       - Deduplicates citations across sections.
       - Strips unverified/hallucinated orphan tags and logs them.
    3. Generates unified Markdown bibliography with titles and source URLs.
    4. Populates final_report and citation_map for UI/SSE streaming.
    5. Tears down ephemeral Qdrant collection unless retain_collection is True.
    """
    logger.info("Executing compiler_node for session=%s", state.session_id)

    # 1. Build lookup table of recognized chunks
    chunk_lookup: dict[str, dict[str, Any]] = {}
    for chunk in state.evidence_chunks:
        cid = str(chunk.get("chunk_id", "")).strip()
        if cid:
            chunk_lookup[cid] = chunk
            # Also index 8-char prefix in case model truncated hash
            if len(cid) >= 8:
                chunk_lookup[cid[:8]] = chunk

    logger.info(
        "Compiler initialized with %d verified context chunks for citation mapping",
        len(chunk_lookup),
    )

    # 2. Sequential Citation Normalization & URL-based Reference Deduplication
    reference_key_to_num: dict[str, int] = {}
    ordered_references: list[dict[str, Any]] = []
    orphan_tags_detected: list[str] = []
    citation_counter = 1

    def normalize_match(match: re.Match[str]) -> str:
        nonlocal citation_counter
        tag = match.group(1).strip()

        if tag in chunk_lookup:
            matched_chunk = chunk_lookup[tag]
            canonical_id = str(matched_chunk.get("chunk_id", tag))
            raw_url = str(matched_chunk.get("source_url", "")).strip()
            norm_url = _normalize_reference_url(raw_url)
            dedup_key = f"url:{norm_url}" if norm_url else f"chunk:{canonical_id}"

            if dedup_key not in reference_key_to_num:
                reference_key_to_num[dedup_key] = citation_counter
                ordered_references.append({
                    "citation_num": citation_counter,
                    "chunk": matched_chunk,
                })
                citation_counter += 1

            num = reference_key_to_num[dedup_key]
            return f"[{num}]"
        else:
            # Mark orphan / hallucinated citation tag for whitespace-safe stripping
            orphan_tags_detected.append(tag)
            return _ORPHAN_SENTINEL

    # Determine section ordering
    ordered_sections: list[tuple[str, str]] = []
    if state.outline:
        for title in state.outline:
            draft = state.sections.get(title, "")
            if draft:
                ordered_sections.append((title, draft))
    # Add any sections present in state.sections that were not in outline
    existing_titles = {t for t, _ in ordered_sections}
    for title, draft in state.sections.items():
        if title not in existing_titles and draft:
            ordered_sections.append((title, draft))

    # Sanitize leaked prompt scaffolding, then normalize citations, whitespace, inline math, and headings
    compiled_sections: list[str] = []
    for title, draft in ordered_sections:
        sanitized_draft = sanitize_synthesized_section(draft)
        normalized_draft = CITATION_TAG_PATTERN.sub(normalize_match, sanitized_draft)
        normalized_draft = _clean_orphan_citation_whitespace(normalized_draft)
        normalized_draft = ADJACENT_DUP_CITATION_PATTERN.sub(r"[\1]", normalized_draft)
        normalized_draft = normalize_inline_latex_spacing(normalized_draft)
        # Ensure section begins with an H2 heading unless draft already starts with H2
        clean_draft = normalized_draft.strip()
        if not clean_draft:
            clean_draft = "*(No verified content available for this section.)*"
        if not SECTION_H2_PREFIX_PATTERN.match(clean_draft):
            section_md = f"## {title}\n\n{clean_draft}"
        else:
            section_md = clean_draft
        compiled_sections.append(section_md)

    if orphan_tags_detected:
        logger.warning(
            "Compiler stripped %d orphan citation tags not found in evidence context: %s",
            len(orphan_tags_detected),
            orphan_tags_detected[:10],
        )

    # 3. Construct Unified Bibliography
    bibliography_entries: list[str] = []
    citation_map: dict[str, dict[str, str]] = {}

    if ordered_references:
        for ref in ordered_references:
            num = ref["citation_num"]
            chunk = ref["chunk"]
            url = chunk.get("source_url", "")
            title = chunk.get("page_title", "") or "Web Source"
            snippet = chunk.get("raw_content", "")[:200].replace("\n", " ").strip()
            cid = chunk.get("chunk_id", "")

            if url:
                entry = f"[{num}] **{title}** - [{url}]({url})"
            else:
                entry = f"[{num}] **{title}**"
            bibliography_entries.append(entry)

            citation_map[str(num)] = {
                "number": str(num),
                "title": title,
                "url": url,
                "chunk_id": cid,
                "snippet": snippet,
            }
    else:
        bibliography_entries.append("*(No external citations cited in this report)*")

    # 4. Assemble Final Report
    report_title = state.research_topic.strip()
    report_header = f"# {report_title}\n\n"
    report_body = "\n\n".join(compiled_sections)
    report_footer = "\n\n## References\n\n" + "\n\n".join(bibliography_entries)

    final_report = report_header + report_body + report_footer

    # 5. Clean up ephemeral Qdrant collection
    if vector_store and not state.retain_collection:
        try:
            logger.info("Purging ephemeral Qdrant collection for session %s", state.session_id)
            vector_store.delete_session_collection(state.session_id)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to delete ephemeral session collection %s: %s", state.session_id, e)

    logger.info(
        "Compiler completed successfully. Report length=%d chars, unique citations=%d",
        len(final_report),
        len(ordered_references),
    )

    return {
        "final_report": final_report,
        "citation_map": citation_map,
    }
