"""End-to-end LangGraph agent harness for standardized Ragas benchmarking across models."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from dotenv import load_dotenv

from agent.graph import build_research_graph
from agent.llm import AgentLLM, BaseAgentLLM, MockAgentLLM
from agent.state import ResearchState, merge_section_contexts, merge_url_sets
from eval.metrics import CITATION_REGEX
from mcp_server.tools.models import SearchResult
from rag.chunking import RecursiveMarkdownChunker
from rag.hybrid_retriever import HybridRetriever
from rag.models import DocumentChunk, ScoredChunk
from rag.reranker import CrossEncoderReranker
from rag.vector_store import EphemeralVectorStore

load_dotenv()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentTargetConfig:
    """Configuration for one candidate model run inside the identical LangGraph harness."""

    name: str
    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None

    @property
    def label(self) -> str:
        return f"{self.name} ({self.provider}:{self.model})"


def parse_target_spec(spec: str) -> AgentTargetConfig:
    """Parse target spec string like 'base:ollama:qwen2.5:3b' or 'mock'."""
    cleaned = spec.strip()
    if cleaned.lower() == "mock":
        return AgentTargetConfig(name="mock", provider="mock", model="mock-deepsearch-3b")

    parts = cleaned.split(":", 2)
    if len(parts) == 2:
        provider, model = parts
        return AgentTargetConfig(name=provider, provider=provider.lower(), model=model)
    if len(parts) == 3:
        name, provider, model = parts
        return AgentTargetConfig(name=name, provider=provider.lower(), model=model)
    raise ValueError(
        f"Invalid target spec {spec!r}. Expected 'mock', 'provider:model', or 'name:provider:model'."
    )


def build_target_llm(target: AgentTargetConfig) -> BaseAgentLLM:
    """Construct an AgentLLM (or MockAgentLLM) for the specified target configuration."""
    provider = target.provider.lower()
    if provider == "mock":
        return _build_mock_agent_llm()

    if provider == "ollama":
        return AgentLLM(
            model=target.model,
            provider="ollama",
            base_url=target.base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    if provider == "rwth-gpt":
        return AgentLLM(
            model=target.model,
            provider="openai",
            base_url=target.base_url
            or os.getenv("RWTH_GPT_BASE_URL", "https://chat.kiconnect.nrw/api/v1"),
            api_key=target.api_key or os.getenv("RWTH_GPT_API_KEY", ""),
        )

    if provider == "openrouter":
        return AgentLLM(
            model=target.model,
            provider="openai",
            base_url=target.base_url or "https://openrouter.ai/api/v1",
            api_key=target.api_key or os.getenv("OPENROUTER_API_KEY", ""),
        )

    if provider == "gemini":
        return AgentLLM(
            model=target.model,
            provider="openai",
            base_url=target.base_url or "https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=target.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
        )

    return AgentLLM(
        model=target.model,
        provider=provider,
        base_url=target.base_url,
        api_key=target.api_key or os.getenv("OPENAI_API_KEY", ""),
    )


def _build_mock_agent_llm() -> MockAgentLLM:
    """Build deterministic mock LLM responding cleanly to Planner, Synth, and Reflect prompts."""

    def handler(messages: list[dict[str, str]]) -> str:
        system = (messages[0].get("content", "") if messages else "").lower()
        user = (messages[-1].get("content", "") if messages else "")

        if "research planner" in system:
            return json.dumps({
                "outline": [
                    "1. Core Architecture & Mechanisms",
                    "2. Empirical Performance & Tradeoffs",
                ],
                "search_queries": [
                    "core architecture technical specifications",
                    "empirical benchmarks performance comparison",
                ],
            })
        if "scientific research synthesizer" in system:
            # Extract first chunk ID from prompt context if available
            chunk_id = "mock_chunk_1"
            for token in user.split("[Chunk "):
                if "]" in token:
                    chunk_id = token.split("]", 1)[0].strip()
                    break
            return (
                f"Verified technical evidence demonstrates measurable efficiency gains "
                f"and architectural improvements [^{chunk_id}]."
            )
        if "research auditor" in system:
            return json.dumps({
                "has_gaps": False,
                "sections_to_revise": [],
                "unresolved_gaps": [],
                "follow_up_queries": [],
            })
        return "{}"

    return MockAgentLLM(custom_handler=handler)


def _extract_retrieved_context_texts(evidence_chunks: list[dict[str, Any]]) -> list[str]:
    """Extract deduplicated raw chunk contents in preservation order."""
    seen: set[str] = set()
    texts: list[str] = []
    for chunk in evidence_chunks:
        cid = str(chunk.get("chunk_id", ""))
        content = str(chunk.get("raw_content") or chunk.get("content") or "").strip()
        key = cid or content[:80]
        if content and key not in seen:
            seen.add(key)
            texts.append(content)
    return texts


def _is_chunk_cited(chunk: dict[str, Any], cited_ids: set[str]) -> bool:
    """Return True if chunk_id (or its 8-char prefix) appears in the draft's [^chunk_id] tags."""
    cid = str(chunk.get("chunk_id", "")).strip()
    if not cid:
        return False
    return cid in cited_ids or (len(cid) >= 8 and cid[:8] in cited_ids)


def _build_section_records(
    sections: dict[str, str],
    section_contexts: dict[str, list[dict[str, Any]]],
    fallback_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build per-section Ragas input records with cited chunks prioritized ahead of uncited ones."""
    records: list[dict[str, Any]] = []
    for title, draft in sections.items():
        chunks = section_contexts.get(title) or fallback_chunks
        cited_ids = {tag.strip() for tag in CITATION_REGEX.findall(draft)}
        ordered_chunks = (
            [c for c in chunks if _is_chunk_cited(c, cited_ids)]
            + [c for c in chunks if not _is_chunk_cited(c, cited_ids)]
            if cited_ids
            else chunks
        )
        contexts = _extract_retrieved_context_texts(ordered_chunks)
        records.append({
            "section_title": title,
            "draft": draft,
            "contexts": contexts,
        })
    return records


def _apply_state_update(state_mirror: dict[str, Any], node_update: dict[str, Any]) -> None:
    """Apply a single LangGraph node update into a local ResearchState mirror."""
    for key, val in node_update.items():
        if key in {"search_queries", "executed_queries", "evidence_chunks"}:
            existing = list(state_mirror.get(key) or [])
            state_mirror[key] = existing + list(val or [])
        elif key == "scraped_urls":
            existing_urls = set(state_mirror.get(key) or set())
            state_mirror[key] = merge_url_sets(existing_urls, set(val or set()))
        elif key == "section_contexts":
            existing_ctx = dict(state_mirror.get(key) or {})
            state_mirror[key] = merge_section_contexts(existing_ctx, dict(val or {}))
        else:
            state_mirror[key] = val


def _build_iteration_snapshot(
    iteration: int,
    state_mirror: dict[str, Any],
    wall_clock_seconds: float,
) -> dict[str, Any]:
    """Capture Ragas-ready section records and deterministic metrics inputs at one iteration."""
    evidence_chunks = list(state_mirror.get("evidence_chunks") or [])
    sections = dict(state_mirror.get("sections") or {})
    section_contexts = dict(state_mirror.get("section_contexts") or {})
    return {
        "iteration": iteration,
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "sections": sections,
        "draft_report": "\n\n".join(sections.values()),
        "evidence_chunks": evidence_chunks,
        "retrieved_contexts": _extract_retrieved_context_texts(evidence_chunks),
        "section_records": _build_section_records(sections, section_contexts, evidence_chunks),
        "unique_citations": len(
            {
                tag.strip()
                for draft in sections.values()
                for tag in CITATION_REGEX.findall(draft)
            }
        ),
    }


class DeepSearchAgentHarness:
    """Runs candidate models through the identical LangGraph DeepSearch agent pipeline."""

    def __init__(
        self,
        max_iterations: int = 2,
        retain_collection: bool = False,
    ) -> None:
        self.max_iterations = max_iterations
        self.retain_collection = retain_collection
        self._vector_store: EphemeralVectorStore | None = None
        self._retriever: HybridRetriever | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._chunker: RecursiveMarkdownChunker | None = None

    def _ensure_rag_components(self) -> tuple[
        EphemeralVectorStore, HybridRetriever, CrossEncoderReranker, RecursiveMarkdownChunker
    ]:
        if self._vector_store is None:
            self._vector_store = EphemeralVectorStore()
        if self._retriever is None:
            self._retriever = HybridRetriever(vector_store=self._vector_store)
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        if self._chunker is None:
            self._chunker = RecursiveMarkdownChunker(max_tokens=512, overlap_tokens=64)
        return self._vector_store, self._retriever, self._reranker, self._chunker

    async def _execute_graph(
        self,
        graph: Any,
        initial_state: ResearchState,
        checkpoint_iterations: tuple[int, ...] | None,
        start_time: float,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Run graph via ainvoke or stream updates to snapshot intermediate synthesis iterations."""
        if not checkpoint_iterations:
            return await graph.ainvoke(initial_state), []

        target_iters = set(checkpoint_iterations) | {0}
        state_mirror: dict[str, Any] = initial_state.model_dump()
        snapshots: list[dict[str, Any]] = []
        captured_iters: set[int] = set()

        async for event in graph.astream(initial_state, stream_mode="updates"):
            if not isinstance(event, dict):
                continue
            for node_name, node_update in event.items():
                if isinstance(node_update, dict):
                    _apply_state_update(state_mirror, node_update)
                if node_name == "synthesis":
                    current_iter = int(state_mirror.get("iteration_count", 0))
                    if current_iter in target_iters and current_iter not in captured_iters:
                        captured_iters.add(current_iter)
                        snapshots.append(
                            _build_iteration_snapshot(
                                iteration=current_iter,
                                state_mirror=state_mirror,
                                wall_clock_seconds=time.perf_counter() - start_time,
                            )
                        )

        return state_mirror, snapshots

    async def run_topic(
        self,
        target: AgentTargetConfig,
        topic_item: dict[str, Any],
        checkpoint_iterations: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        """Execute the full LangGraph pipeline for one dataset topic and capture Ragas inputs."""
        topic = str(topic_item["topic"])
        llm = build_target_llm(target)
        initial_state = ResearchState(
            research_topic=topic,
            max_iterations=self.max_iterations,
            retain_collection=self.retain_collection,
        )

        start = time.perf_counter()
        if target.provider == "mock":
            final_state, snapshots = await self._run_mock_graph(
                llm, initial_state, topic_item, checkpoint_iterations=checkpoint_iterations, start_time=start
            )
        else:
            store, retriever, reranker, chunker = self._ensure_rag_components()
            graph = build_research_graph(
                llm=llm,
                vector_store=store,
                retriever=retriever,
                reranker=reranker,
                chunker=chunker,
            )
            final_state, snapshots = await self._execute_graph(
                graph, initial_state, checkpoint_iterations=checkpoint_iterations, start_time=start
            )

        wall_clock = round(time.perf_counter() - start, 2)

        evidence_chunks: list[dict[str, Any]] = list(final_state.get("evidence_chunks", []) or [])
        sections: dict[str, str] = dict(final_state.get("sections", {}) or {})
        section_contexts: dict[str, list[dict[str, Any]]] = dict(
            final_state.get("section_contexts", {}) or {}
        )
        citation_map: dict[str, dict[str, str]] = dict(final_state.get("citation_map", {}) or {})
        final_report: str = str(final_state.get("final_report") or "")
        outline: list[str] = list(final_state.get("outline", []) or [])
        search_queries: list[str] = list(final_state.get("search_queries", []) or [])
        scraped_urls: list[str] = sorted(str(u) for u in (final_state.get("scraped_urls") or []))

        retrieved_contexts = _extract_retrieved_context_texts(evidence_chunks)
        section_records = _build_section_records(sections, section_contexts, evidence_chunks)

        return {
            "topic_id": topic_item.get("id", ""),
            "topic": topic,
            "category": topic_item.get("category", "General"),
            "target_name": target.name,
            "target_label": target.label,
            "provider": target.provider,
            "model": target.model,
            "wall_clock_seconds": wall_clock,
            "estimated_cost_usd": 0.0 if target.provider in {"ollama", "mock"} else None,
            "iterations": int(final_state.get("iteration_count", 0)),
            "outline": outline,
            "search_queries": search_queries,
            "scraped_urls": scraped_urls,
            "citation_map": citation_map,
            "unique_citations": len(citation_map),
            "evidence_chunks": evidence_chunks,
            "retrieved_contexts": retrieved_contexts,
            "section_records": section_records,
            "iteration_snapshots": snapshots,
            "final_report": final_report,
            "reference": topic_item.get("reference"),
            "expected_key_aspects": topic_item.get("expected_key_aspects", []),
        }

    async def _run_mock_graph(
        self,
        llm: BaseAgentLLM,
        initial_state: ResearchState,
        topic_item: dict[str, Any],
        checkpoint_iterations: tuple[int, ...] | None = None,
        start_time: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Run real LangGraph state machine with deterministic offline RAG/search mocks."""
        aspect_text = "; ".join(topic_item.get("expected_key_aspects", [])) or topic_item["topic"]
        ref_excerpt = str(topic_item.get("reference") or aspect_text)[:400]
        mock_chunk = DocumentChunk(
            chunk_id="mock_chunk_1",
            source_url="https://example.org/research",
            page_title=f"Reference Notes: {topic_item['topic'][:40]}",
            heading_path="Overview",
            raw_content=f"{ref_excerpt} Key aspects: {aspect_text}.",
            embedding_text=f"{ref_excerpt} Key aspects: {aspect_text}.",
            token_count=48,
            chunk_index=0,
        )
        mock_store = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            ScoredChunk(chunk=mock_chunk, hybrid_score=0.95, dense_score=0.92, sparse_score=0.90)
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            ScoredChunk(
                chunk=mock_chunk,
                hybrid_score=0.95,
                dense_score=0.92,
                sparse_score=0.90,
                reranker_score=0.97,
            )
        ]

        graph = build_research_graph(
            llm=llm,
            vector_store=mock_store,
            retriever=mock_retriever,
            reranker=mock_reranker,
            chunker=RecursiveMarkdownChunker(max_tokens=512, overlap_tokens=64),
        )
        with (
            patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search,
            patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape,
        ):
            mock_search.return_value = [
                SearchResult(
                    title="Mock Source",
                    url="https://example.org/research",
                    snippet=aspect_text,
                )
            ]
            mock_scrape.return_value = f"# {topic_item['topic']}\n\n{ref_excerpt}"
            return await self._execute_graph(
                graph,
                initial_state,
                checkpoint_iterations=checkpoint_iterations,
                start_time=start_time or time.perf_counter(),
            )
