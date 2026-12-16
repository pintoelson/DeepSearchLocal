"""Reflection node: Audits section drafts, detects factual gaps, and triggers revision loops."""

from __future__ import annotations

import logging
from typing import Any

from agent.llm import BaseAgentLLM, StructuredOutputParser, stream_context
from agent.prompts.reflect_prompts import (
    REFLECT_SYSTEM_PROMPT,
    build_reflect_user_prompt,
    compute_reflect_batch_chars,
    partition_sections_for_reflection,
)
from agent.state import ResearchState
from mcp_server.tools.search import GENERIC_SEARCH_TERMS, extract_relevance_terms

logger = logging.getLogger(__name__)


def _filter_on_topic_queries(
    queries: list[str],
    research_topic: str,
    outline: list[str],
) -> list[str]:
    """Drop follow-up queries that drift completely away from the research topic and outline."""
    topic_distinctive = extract_relevance_terms(research_topic) - GENERIC_SEARCH_TERMS
    if len(topic_distinctive) < 3:
        return queries

    anchor_terms = (
        extract_relevance_terms(f"{research_topic} {' '.join(outline)}") - GENERIC_SEARCH_TERMS
    )
    filtered: list[str] = []
    for query in queries:
        q_terms = extract_relevance_terms(query) - GENERIC_SEARCH_TERMS
        if len(q_terms) >= 2 and not (q_terms & anchor_terms):
            logger.info("Filtered off-topic reflection follow-up query: %r", query)
            continue
        filtered.append(query)
    return filtered


def _append_unique_strings(target: list[str], candidates: Any) -> None:
    """Append non-empty string items from candidates into target while preserving order."""
    if not isinstance(candidates, list):
        return
    for item in candidates:
        if isinstance(item, str) and item.strip() and item not in target:
            target.append(item)


async def _generate_reflection_json(
    llm: BaseAgentLLM,
    messages: list[dict[str, str]],
    current_iter: int,
) -> dict[str, Any]:
    """Invoke the reflection LLM and retry once at temperature=0.0 if JSON parsing fails."""
    with stream_context("reflection", iteration=current_iter):
        raw_output = await llm.agenerate(messages, temperature=0.2, max_tokens=1500)
    try:
        parsed = StructuredOutputParser.extract_json(raw_output)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object from reflection, got {type(parsed).__name__}")
        return parsed
    except Exception:  # noqa: BLE001
        retry_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    "Your previous response was not valid complete JSON. "
                    "Return ONLY a single valid compact JSON object matching the required schema "
                    "(max 3 short unresolved_gaps, max 4 short follow_up_queries)."
                ),
            },
        ]
        with stream_context("reflection", iteration=current_iter):
            retry_output = await llm.agenerate(retry_messages, temperature=0.0, max_tokens=1500)
        parsed = StructuredOutputParser.extract_json(retry_output)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object from reflection, got {type(parsed).__name__}")
        return parsed


async def reflection_node(state: ResearchState, llm: BaseAgentLLM) -> dict[str, Any]:
    """Execute the reflection and audit superstep.

    Evaluates full section drafts against outline:
    - If current_iter < max_iterations:
      Audits all section drafts (batched safely for model context) and identifies missing facts.
      If gaps exist, triggers targeted revision loop.
    - If current_iter >= max_iterations:
      Skips LLM audit and halts revisions to prevent wasted generation and infinite cycling.
    """
    current_iter = state.iteration_count
    next_iter = current_iter + 1
    logger.info(
        "Executing reflection_node: completed iteration %d (max=%d)",
        current_iter,
        state.max_iterations,
    )

    # Skip reflection audit once max_iterations cyclic loops have completed
    if current_iter >= state.max_iterations:
        logger.info(
            "Max iterations limit reached (current_iter=%d >= max=%d). Skipping reflection audit.",
            current_iter,
            state.max_iterations,
        )
        return {
            "iteration_count": current_iter,
            "sections_to_revise": [],
            "unresolved_gaps": state.unresolved_gaps,
            "search_queries": [],
        }

    provider = getattr(llm, "provider", None)
    context_length = await llm.get_context_length()
    max_batch_chars = compute_reflect_batch_chars(context_length, provider)
    logger.debug(
        "Reflection batch budget: %d chars (provider=%s, context_length=%s)",
        max_batch_chars,
        provider,
        context_length,
    )
    batches = partition_sections_for_reflection(
        state.sections,
        max_batch_chars=max_batch_chars,
    )
    is_multi_batch = len(batches) > 1

    has_gaps = False
    sections_to_revise: list[str] = []
    unresolved_gaps: list[str] = []
    follow_up_queries: list[str] = []

    for batch_idx, batch_sections in enumerate(batches, 1):
        if is_multi_batch:
            batch_outline = [s for s in state.outline if s in batch_sections] or list(batch_sections.keys())
        else:
            batch_outline = state.outline

        messages = [
            {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_reflect_user_prompt(
                    research_topic=state.research_topic,
                    outline=batch_outline,
                    sections=batch_sections,
                ),
            },
        ]

        try:
            parsed = await _generate_reflection_json(llm, messages, current_iter)

            if not bool(parsed.get("has_gaps", False)):
                continue

            has_gaps = True
            _append_unique_strings(sections_to_revise, parsed.get("sections_to_revise", []))
            _append_unique_strings(unresolved_gaps, parsed.get("unresolved_gaps", []))
            _append_unique_strings(follow_up_queries, parsed.get("follow_up_queries", []))

        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Reflection parsing failed for batch %d/%d (%s). Continuing.",
                batch_idx,
                len(batches),
                e,
            )

    if not has_gaps:
        sections_to_revise = []
        unresolved_gaps = []
        follow_up_queries = []
    else:
        follow_up_queries = _filter_on_topic_queries(
            follow_up_queries,
            research_topic=state.research_topic,
            outline=state.outline,
        )

    logger.info(
        "Reflection audit result across %d batch(es): %d sections to revise, %d follow-up queries generated (next_iter=%d)",
        len(batches),
        len(sections_to_revise),
        len(follow_up_queries),
        next_iter,
    )

    return {
        "iteration_count": next_iter,
        "sections_to_revise": sections_to_revise,
        "unresolved_gaps": unresolved_gaps,
        "search_queries": follow_up_queries if sections_to_revise else [],
    }
