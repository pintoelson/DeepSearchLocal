"""Reflection node: Audits section drafts, detects factual gaps, and triggers revision loops."""

from __future__ import annotations

import logging
from typing import Any

from agent.llm import BaseAgentLLM, StructuredOutputParser, stream_context
from agent.prompts.reflect_prompts import (
    CLOUD_REFLECT_BATCH_CHARS,
    DEFAULT_REFLECT_BATCH_CHARS,
    REFLECT_SYSTEM_PROMPT,
    build_reflect_user_prompt,
    partition_sections_for_reflection,
)
from agent.state import ResearchState

logger = logging.getLogger(__name__)


def _append_unique_strings(target: list[str], candidates: Any) -> None:
    """Append non-empty string items from candidates into target while preserving order."""
    if not isinstance(candidates, list):
        return
    for item in candidates:
        if isinstance(item, str) and item.strip() and item not in target:
            target.append(item)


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
    max_batch_chars = (
        CLOUD_REFLECT_BATCH_CHARS
        if isinstance(provider, str) and provider.lower() != "ollama"
        else DEFAULT_REFLECT_BATCH_CHARS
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
            with stream_context("reflection", iteration=current_iter):
                raw_output = await llm.agenerate(messages, temperature=0.2, max_tokens=1000)
            parsed = StructuredOutputParser.extract_json(raw_output)
            if not isinstance(parsed, dict):
                raise TypeError(f"Expected JSON object from reflection, got {type(parsed).__name__}")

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
