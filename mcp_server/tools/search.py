"""Resilient web search tool supporting DDGS with exponential backoff, SearXNG, and Tavily fallbacks."""

import asyncio
import logging
import os
import random
import re
from typing import List, Optional
from urllib.parse import parse_qs, urlparse

from ddgs import DDGS
import httpx

from .models import SearchResult

logger = logging.getLogger(__name__)

_SEARCH_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "compare", "comparison",
    "for", "from", "how", "in", "into", "is", "it", "of", "on", "or", "overview",
    "that", "the", "this", "to", "using", "versus", "vs", "what", "when",
    "where", "which", "who", "why", "with", "etc",
})

GENERIC_SEARCH_TERMS = frozenset({
    "analysis", "architecture", "benchmark", "benchmarks", "bottleneck", "bottlenecks",
    "card", "cards", "comparison", "consumer", "data", "detail", "details", "empirical",
    "evaluation", "evidence", "finding", "findings", "gpu", "gpus", "guide", "hardware",
    "impact", "introduction", "key", "limitation", "limitations", "memory", "metric",
    "metrics", "method", "methods", "model", "models", "paper", "pattern", "patterns",
    "performance", "report", "research", "result", "results", "review", "study",
    "summary", "system", "systems", "technical", "technique", "techniques", "test",
    "testing", "tradeoff", "tradeoffs", "workload", "workloads",
})

_JUNK_HOST_EXACT = frozenset({
    "copilot.com",
    "www.copilot.com",
    "bing.com",
    "www.bing.com",
    "duckduckgo.com",
    "www.duckduckgo.com",
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "facebook.com",
    "www.facebook.com",
    "instagram.com",
    "www.instagram.com",
    "tiktok.com",
    "www.tiktok.com",
})

_JUNK_DOMAIN_PREFIXES = (
    "google.",
    "www.google.",
    "maps.google.",
    "accounts.google.",
    "support.google.",
    "translate.google.",
    "lidl.",
    "www.lidl.",
    "aldi.",
    "www.aldi.",
    "kaufda.",
    "www.kaufda.",
    "tripadvisor.",
    "www.tripadvisor.",
    "yelp.",
    "www.yelp.",
    "speisekarte.",
    "www.speisekarte.",
    "weleda.",
    "www.weleda.",
    "pinterest.",
    "www.pinterest.",
    "amazon.",
    "www.amazon.",
    "ebay.",
    "www.ebay.",
    "idealo.",
    "www.idealo.",
)

_JUNK_PATH_MARKERS = (
    "/mapfiles/",
    "/grants/",
    "/intl/",
    "/search?",
)


class SearchBackendError(RuntimeError):
    """Raised when all configured search providers fail to return results."""

    pass


def sanitize_search_query(query: str, max_words: int = 14, max_chars: int = 140) -> str:
    """Normalize noisy LLM-generated queries while preserving technical identifiers."""
    cleaned = query.strip()
    if not cleaned:
        return ""

    # Remove parenthetical filler notes like "(PQKV, softmax, etc.)" -> "PQKV softmax"
    cleaned = re.sub(r"\betc\.?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[()\[\]{}\"]+", " ", cleaned)
    # Replace slash-separated hardware/model variants (e.g. 4090/4095/4099) outside URLs
    cleaned = re.sub(r"(?<!:)(?<!/)\b([A-Za-z0-9._-]+)/([A-Za-z0-9._/-]+)\b", lambda m: m.group(0).replace("/", " "), cleaned)
    cleaned = re.sub(r"[,;]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    words = cleaned.split(" ")
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words])
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip() or cleaned[:max_chars]
    return cleaned


def is_junk_url(url: str) -> bool:
    """Return True if a URL is a known search portal, map/store-finder, video, or tracking page."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return True

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return True

    host = parsed.netloc.lower().split(":")[0]
    path = parsed.path.lower()
    query_params = parse_qs(parsed.query)

    if host in _JUNK_HOST_EXACT:
        return True

    if any(host.startswith(prefix) for prefix in _JUNK_DOMAIN_PREFIXES):
        return True

    if any(marker in path for marker in _JUNK_PATH_MARKERS):
        return True

    # Reject root landing pages carrying Bing/Copilot tracking tokens
    if "msockid" in {k.lower() for k in query_params} and path in {"", "/"}:
        return True

    return False


def extract_relevance_terms(text: str) -> set[str]:
    """Extract normalized alphanumeric search terms (excluding common stopwords)."""
    if not text:
        return set()
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    terms: set[str] = set()
    for tok in raw_tokens:
        if len(tok) >= 2 and tok not in _SEARCH_STOPWORDS:
            terms.add(tok)
    # Also include joined hyphenated compounds (e.g. "flashattention-3" -> "flashattention3")
    for compound in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", text.lower()):
        joined = compound.replace("-", "")
        if len(joined) >= 3:
            terms.add(joined)
    return terms


def score_result_relevance(result: SearchResult, query: str) -> float:
    """Compute normalized lexical overlap score [0.0, 1.0] between a result and query."""
    query_terms = extract_relevance_terms(query)
    if not query_terms:
        return 1.0

    haystack = f"{result.title} {result.snippet} {result.url}"
    result_terms = extract_relevance_terms(haystack)
    overlap = len(query_terms & result_terms)
    if overlap == 0:
        return 0.0
    return overlap / len(query_terms)


def filter_relevant_results(
    results: List[SearchResult],
    query: str,
    min_overlap: int = 1,
    required_query: Optional[str] = None,
) -> List[SearchResult]:
    """Filter out junk URLs and off-topic results lacking query-specific relevance."""
    query_terms = extract_relevance_terms(query)
    req_terms = extract_relevance_terms(required_query) if required_query else query_terms
    distinctive_req = req_terms - GENERIC_SEARCH_TERMS
    anchor_terms = distinctive_req if distinctive_req else req_terms

    filtered: List[tuple[float, int, SearchResult]] = []

    for idx, res in enumerate(results):
        if is_junk_url(res.url):
            logger.debug("Filtered junk URL from search results: %s", res.url)
            continue

        if query_terms:
            haystack_terms = extract_relevance_terms(f"{res.title} {res.snippet} {res.url}")
            overlap_count = len(query_terms & haystack_terms)
            anchor_overlap = len(anchor_terms & haystack_terms) if anchor_terms else overlap_count
            if overlap_count < min_overlap or (anchor_terms and anchor_overlap < 1):
                logger.debug(
                    "Filtered off-topic search result '%s' (%s) for query '%s'",
                    res.title,
                    res.url,
                    query,
                )
                continue
            score = overlap_count / len(query_terms)
        else:
            score = 1.0

        filtered.append((score, -idx, res))

    filtered.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in filtered]


def _sync_ddg_search(
    query: str,
    max_results: int,
    region: str = "wt-wt",
) -> List[SearchResult]:
    """Synchronous worker function executing DDGS search with multi-backend fallback."""
    raw_results = []
    # Try primary 'auto' metasearch backend first; fallback to explicit 'duckduckgo' if empty
    for backend in ("auto", "duckduckgo"):
        try:
            with DDGS() as ddgs:
                raw_results = list(
                    ddgs.text(
                        query,
                        region=region,
                        max_results=max_results,
                        backend=backend,
                    )
                )
            if raw_results:
                break
        except Exception as e:
            logger.debug(f"DDGS backend '{backend}' encountered exception: {e}")
            continue

    results: List[SearchResult] = []
    for item in raw_results:
        url = item.get("href") or item.get("url") or ""
        title = item.get("title") or "Untitled"
        snippet = item.get("body") or item.get("snippet") or ""

        if url:
            results.append(SearchResult(title=title, url=url, snippet=snippet))

    return results


async def _search_duckduckgo_with_backoff(
    query: str,
    max_results: int = 5,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
    region: str = "wt-wt",
) -> List[SearchResult]:
    """Execute DDGS search with exponential backoff and randomized jitter."""
    last_exception: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            if region == "wt-wt":
                results = await asyncio.to_thread(_sync_ddg_search, query, max_results)
            else:
                results = await asyncio.to_thread(_sync_ddg_search, query, max_results, region)
            if results:
                return results
            # Empty results on first attempt could just mean no matches, return empty list
            return []
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                # Exponential backoff formula with jitter: base * 2^attempt + uniform(0, 0.5)
                sleep_duration = (base_backoff_sec * (2**attempt)) + random.uniform(0.1, 0.5)
                logger.warning(
                    f"DuckDuckGo search attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                    f"Retrying in {sleep_duration:.2f}s..."
                )
                await asyncio.sleep(sleep_duration)
            else:
                logger.error(f"DuckDuckGo search exhausted {max_retries + 1} attempts for '{query}'.")

    raise SearchBackendError(f"DuckDuckGo failed: {last_exception}") from last_exception


async def _search_searxng(
    query: str,
    base_url: str,
    max_results: int = 5,
    timeout: float = 10.0,
) -> List[SearchResult]:
    """Execute search query against a self-hosted or remote SearXNG instance."""
    clean_base = base_url.rstrip("/")
    search_url = f"{clean_base}/search"

    params = {
        "q": query,
        "format": "json",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(search_url, params=params)
        response.raise_for_status()
        data = response.json()

    results: List[SearchResult] = []
    for item in data.get("results", [])[:max_results]:
        url = item.get("url", "")
        title = item.get("title", "Untitled")
        snippet = item.get("content", "") or item.get("snippet", "")
        if url:
            results.append(SearchResult(title=title, url=url, snippet=snippet))

    return results


async def _search_tavily(
    query: str,
    api_key: str,
    max_results: int = 5,
    timeout: float = 10.0,
) -> List[SearchResult]:
    """Execute search query against Tavily Search API."""
    endpoint = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(endpoint, json=payload)
        response.raise_for_status()
        data = response.json()

    results: List[SearchResult] = []
    for item in data.get("results", [])[:max_results]:
        url = item.get("url", "")
        title = item.get("title", "Untitled")
        snippet = item.get("content", "") or item.get("snippet", "")
        if url:
            results.append(SearchResult(title=title, url=url, snippet=snippet))

    return results


async def web_search(
    query: str,
    max_results: int = 5,
    max_retries: int = 3,
    region: str = "wt-wt",
    relevance_query: Optional[str] = None,
) -> List[SearchResult]:
    """Execute a resilient web search with automatic fallback routing and relevance filtering.

    Hierarchy:
        1. DDGS Search (primary, zero-cost, exponential backoff, global region)
        2. SearXNG Fallback (if SEARXNG_BASE_URL is set in environment)
        3. Tavily Search Fallback (if TAVILY_API_KEY is set in environment)

    Args:
        query: Search string or keywords.
        max_results: Maximum number of search results to return (default: 5).
        max_retries: Retries for DDGS backoff (default: 3).
        region: Region code for DDGS search (default: "wt-wt" worldwide).
        relevance_query: Optional broader query/topic string for relevance filtering.

    Returns:
        List of SearchResult objects containing title, URL, and snippet.

    Raises:
        SearchBackendError: If all primary and configured fallback providers fail.
    """
    if not query or not query.strip():
        return []

    sanitized_query = sanitize_search_query(query) or query.strip()
    filter_basis = (relevance_query or sanitized_query).strip()
    errors: List[str] = []
    any_backend_succeeded = False

    # 1. Primary: DDGS with exponential backoff and global region
    try:
        raw_ddg = await _search_duckduckgo_with_backoff(
            query=sanitized_query,
            max_results=max_results,
            max_retries=max_retries,
            region=region,
        )
        any_backend_succeeded = True
        filtered_ddg = filter_relevant_results(
            raw_ddg,
            filter_basis,
            required_query=sanitized_query,
        )
        if filtered_ddg:
            return filtered_ddg[:max_results]
        logger.warning(
            "DDGS returned %d raw results for '%s' (0 passed relevance/junk filter). Checking fallbacks...",
            len(raw_ddg),
            sanitized_query,
        )
    except Exception as ddg_err:
        logger.warning(f"DuckDuckGo search failed for query '{sanitized_query}': {ddg_err}. Checking fallbacks...")
        errors.append(f"DuckDuckGo: {ddg_err}")

    # 2. Fallback 1: SearXNG (if configured)
    searxng_url = os.environ.get("SEARXNG_BASE_URL")
    if searxng_url:
        try:
            logger.info(f"Attempting SearXNG fallback at {searxng_url} for '{sanitized_query}'...")
            raw_searx = await _search_searxng(query=sanitized_query, base_url=searxng_url, max_results=max_results)
            any_backend_succeeded = True
            filtered_searx = filter_relevant_results(
                raw_searx,
                filter_basis,
                required_query=sanitized_query,
            )
            if filtered_searx:
                return filtered_searx[:max_results]
            logger.warning("SearXNG returned 0 relevant results for '%s'.", sanitized_query)
        except Exception as searx_err:
            logger.warning(f"SearXNG fallback failed: {searx_err}")
            errors.append(f"SearXNG: {searx_err}")

    # 3. Fallback 2: Tavily (if configured)
    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key:
        try:
            logger.info(f"Attempting Tavily fallback for '{sanitized_query}'...")
            raw_tavily = await _search_tavily(query=sanitized_query, api_key=tavily_key, max_results=max_results)
            any_backend_succeeded = True
            filtered_tavily = filter_relevant_results(
                raw_tavily,
                filter_basis,
                required_query=sanitized_query,
            )
            if filtered_tavily:
                return filtered_tavily[:max_results]
            logger.warning("Tavily returned 0 relevant results for '%s'.", sanitized_query)
        except Exception as tavily_err:
            logger.warning(f"Tavily fallback failed: {tavily_err}")
            errors.append(f"Tavily: {tavily_err}")

    if any_backend_succeeded and not errors:
        return []

    if errors:
        error_summary = "; ".join(errors)
        raise SearchBackendError(
            f"All search backends failed for query '{sanitized_query}'. Errors: {error_summary}"
        )

    return []
