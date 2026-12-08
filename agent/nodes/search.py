"""Search and Scrape node: Executes web queries and fetches Markdown with SSRF protection."""

from __future__ import annotations

import logging
from itertools import zip_longest
from typing import Any

from agent.state import ResearchState
from mcp_server.tools.models import SearchResult
from mcp_server.tools.scraper import fetch_page_markdown
from mcp_server.tools.search import (
    GENERIC_SEARCH_TERMS,
    extract_relevance_terms,
    is_junk_url,
    score_result_relevance,
    web_search,
)
from telemetry.spans import tool_span

logger = logging.getLogger(__name__)

_MIN_CONTENT_CHECK_LEN = 400
_BOT_WALL_MARKERS = (
    "enable javascript and cookies to continue",
    "verify you are human",
    "access to this page has been denied",
    "captcha",
)


def _select_unexecuted_queries(state: ResearchState, max_queries_per_step: int) -> list[str]:
    """Return unexecuted queries in FIFO order without dropping planner queries or repeating old ones."""
    executed_set = {q.strip().lower() for q in state.executed_queries if q.strip()}
    pending_queries: list[str] = []
    seen_in_step: set[str] = set()

    for query in state.search_queries:
        cleaned = query.strip()
        norm = cleaned.lower()
        if cleaned and norm not in executed_set and norm not in seen_in_step:
            pending_queries.append(cleaned)
            seen_in_step.add(norm)

    if pending_queries:
        return pending_queries[:max_queries_per_step]

    if not state.search_queries and state.research_topic.strip():
        return [state.research_topic.strip()]

    return []


def _rank_candidates_round_robin(
    per_query_results: list[tuple[str, list[SearchResult]]],
    topic: str,
    already_scraped: set[str],
) -> list[SearchResult]:
    """Deduplicate, filter junk URLs, and interleave candidates round-robin across queries."""
    seen_urls: set[str] = set(already_scraped)
    query_buckets: list[list[tuple[float, SearchResult]]] = []

    for query, results in per_query_results:
        context_query = f"{topic} {query}".strip()
        bucket: list[tuple[float, SearchResult]] = []
        for res in results:
            if not res.url or res.url in seen_urls or is_junk_url(res.url):
                continue
            seen_urls.add(res.url)
            score = score_result_relevance(res, context_query)
            bucket.append((score, res))
        bucket.sort(key=lambda item: item[0], reverse=True)
        if bucket:
            query_buckets.append(bucket)

    interleaved: list[tuple[float, int, SearchResult]] = []
    order_idx = 0
    for row in zip_longest(*query_buckets):
        for entry in row:
            if entry is not None:
                score, res = entry
                interleaved.append((score, order_idx, res))
                order_idx += 1

    # Prefer results with positive lexical overlap while preserving round-robin diversity
    positive = [item for item in interleaved if item[0] > 0.0]
    if positive:
        return [res for _, _, res in sorted(positive, key=lambda item: item[1])]

    return [res for _, _, res in interleaved]


def _is_scraped_content_relevant(
    markdown: str,
    topic: str,
    queries: list[str],
) -> bool:
    """Reject scraped pages that are bot/cookie walls or off-topic full documents."""
    lowered_head = markdown[:1000].lower()
    if len(markdown) < 1200 and any(marker in lowered_head for marker in _BOT_WALL_MARKERS):
        return False

    if len(markdown) < _MIN_CONTENT_CHECK_LEN:
        return True

    context_terms = extract_relevance_terms(f"{topic} {' '.join(queries)}")
    distinctive_terms = context_terms - GENERIC_SEARCH_TERMS
    check_terms = distinctive_terms if distinctive_terms else context_terms
    if len(check_terms) < 2:
        return True

    doc_terms = extract_relevance_terms(markdown[:4000])
    min_required = 2 if len(check_terms) >= 4 else 1
    return len(check_terms & doc_terms) >= min_required


async def search_scrape_node(
    state: ResearchState,
    max_queries_per_step: int = 5,
    max_results_per_query: int = 4,
    max_pages_to_scrape: int = 5,
) -> dict[str, Any]:
    """Execute unexecuted search queries and scrape newly discovered relevant pages.

    Features:
    - Tracks executed_queries to avoid dropping planner queries or repeating old ones.
    - URL deduplication against state.scraped_urls and junk-domain filtering.
    - Round-robin candidate balancing across queries + post-scrape relevance validation.
    - SSRF-guarded scraping via fetch_page_markdown.
    """
    logger.info(
        "Executing search_scrape_node (iteration=%d). Total queries in state=%d, executed=%d",
        state.iteration_count,
        len(state.search_queries),
        len(state.executed_queries),
    )

    queries_to_run = _select_unexecuted_queries(state, max_queries_per_step)
    if not queries_to_run:
        logger.info("No unexecuted search queries remaining for this step.")
        return {
            "scraped_urls": set(),
            "raw_documents": [],
            "executed_queries": [],
        }

    per_query_results: list[tuple[str, list[SearchResult]]] = []

    # 1. Execute search queries with exception shielding
    for query in queries_to_run:
        try:
            with tool_span("web_search", {"query": query, "max_results": max_results_per_query}):
                try:
                    results = await web_search(
                        query=query,
                        max_results=max_results_per_query,
                        relevance_query=f"{state.research_topic} {query}".strip(),
                    )
                except TypeError:
                    # Preserve compatibility with test doubles mocking web_search(query, max_results)
                    results = await web_search(query=query, max_results=max_results_per_query)
            per_query_results.append((query, results))
        except Exception as e:  # noqa: BLE001
            logger.warning("Search query failed for '%s': %s", query, e)

    # 2. Balance and select novel relevant pages, continuing past failed/403 scrapes until target met
    discovered_results = _rank_candidates_round_robin(
        per_query_results=per_query_results,
        topic=state.research_topic,
        already_scraped=state.scraped_urls,
    )
    logger.info(
        "Discovered %d novel candidate URLs across %d queries (target=%d readable pages).",
        len(discovered_results),
        len(queries_to_run),
        max_pages_to_scrape,
    )

    raw_documents: list[dict[str, Any]] = []
    newly_scraped_urls: set[str] = set()

    for item in discovered_results:
        if len(raw_documents) >= max_pages_to_scrape:
            break
        url = item.url
        title = item.title
        try:
            with tool_span("fetch_page_markdown", {"url": url}):
                markdown = await fetch_page_markdown(url=url, max_length=50000, timeout=12.0)
            if markdown and not markdown.startswith("[Error:") and not markdown.startswith("[No readable"):
                if not _is_scraped_content_relevant(markdown, state.research_topic, queries_to_run):
                    logger.info("Skipping off-topic or gated scraped page for URL %s", url)
                    newly_scraped_urls.add(url)
                    continue
                raw_documents.append({
                    "url": url,
                    "title": title,
                    "content": markdown,
                })
                newly_scraped_urls.add(url)
            else:
                logger.debug("Skipping unreadable or errored page for URL %s: %s", url, markdown[:100] if markdown else "None")
                # Still record URL to avoid re-attempting failed URL
                newly_scraped_urls.add(url)
        except Exception as e:  # noqa: BLE001
            logger.warning("Scraping failed for URL %s: %s", url, e)
            newly_scraped_urls.add(url)

    logger.info(
        "search_scrape_node completed. Successfully extracted %d readable documents.",
        len(raw_documents),
    )

    return {
        "scraped_urls": newly_scraped_urls,
        "raw_documents": raw_documents,
        "executed_queries": queries_to_run,
    }
