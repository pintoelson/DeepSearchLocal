"""Prompt templates for reflection, gap auditing, and follow-up query formulation."""

from __future__ import annotations

REFLECT_SYSTEM_PROMPT = """You are a critical scientific research auditor and reflection engine.
Your task is to audit the currently drafted sections of a research report against the research topic and target outline.

EVALUATION CRITERIA:
1. Coverage: Does each section answer the technical questions implied by its outline title?
2. Factual Grounding: Are there vague generalizations, missing quantitative data, or speculative assertions that lack citations?
3. Contradictions & Gaps: Are there conflicting figures or unresolved questions that require additional web search?

OUTPUT FORMAT:
Return strictly a valid JSON object matching this schema:
{
  "has_gaps": true,
  "sections_to_revise": [
    "<section title needing evidence>"
  ],
  "unresolved_gaps": [
    "Missing quantitative <metric> comparing <subject A> and <subject B>"
  ],
  "follow_up_queries": [
    "<subject> <specific metric> benchmark"
  ]
}

Keep "unresolved_gaps" to at most 3 concise items (<= 20 words each) and "follow_up_queries" to at most 4 strictly on-topic queries (3 to 6 keywords, never full sentences).
If all sections are thoroughly grounded, complete, and adequately cited, set "has_gaps" to false, "sections_to_revise" to [], "unresolved_gaps" to [], and "follow_up_queries" to [].
DO NOT include any Markdown formatting or prose outside the JSON object.
"""


DEFAULT_REFLECT_BATCH_CHARS = 8000
CLOUD_REFLECT_BATCH_CHARS = 40000
_REFLECT_OVERHEAD_TOKENS = 1500
_MIN_REFLECT_INPUT_TOKENS = 512
_CHARS_PER_TOKEN = 3.1


def compute_reflect_batch_chars(
    context_length: int | None,
    provider: str | None = None,
) -> int:
    """Compute the reflection batch character budget from the model's context window."""
    if isinstance(provider, str) and provider.lower() != "ollama":
        return CLOUD_REFLECT_BATCH_CHARS
    if context_length is None or context_length <= 0:
        return DEFAULT_REFLECT_BATCH_CHARS

    available_tokens = max(_MIN_REFLECT_INPUT_TOKENS, context_length - _REFLECT_OVERHEAD_TOKENS)
    budget_chars = int(available_tokens * _CHARS_PER_TOKEN)
    return max(DEFAULT_REFLECT_BATCH_CHARS, min(budget_chars, CLOUD_REFLECT_BATCH_CHARS))


def partition_sections_for_reflection(
    sections: dict[str, str],
    max_batch_chars: int = DEFAULT_REFLECT_BATCH_CHARS,
) -> list[dict[str, str]]:
    """Partition section drafts into full-text batches within a character budget."""
    if not sections:
        return [{}]

    batches: list[dict[str, str]] = []
    current_batch: dict[str, str] = {}
    current_chars = 0

    for title, draft in sections.items():
        entry_chars = len(title) + len(draft) + 16
        if current_batch and current_chars + entry_chars > max_batch_chars:
            batches.append(current_batch)
            current_batch = {}
            current_chars = 0
        current_batch[title] = draft
        current_chars += entry_chars

    if current_batch:
        batches.append(current_batch)

    return batches


def build_reflect_user_prompt(
    research_topic: str,
    outline: list[str],
    sections: dict[str, str],
) -> str:
    """Format user prompt for the reflection and audit node using full section drafts."""
    outline_text = "\n".join(f"- {s}" for s in outline)

    drafts_text = [
        f"### {title}\n{draft}\n"
        for title, draft in sections.items()
    ]

    combined_drafts = "\n".join(drafts_text) if drafts_text else "No sections drafted yet."

    return f"""Research Topic: {research_topic}

Expected Outline:
{outline_text}

Drafted Sections:
{combined_drafts}

Please audit the drafted sections above against the research topic and outline. Determine whether significant information gaps exist and formulate targeted follow-up queries if necessary.
"""
