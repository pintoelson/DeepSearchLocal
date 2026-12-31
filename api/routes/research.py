"""Research execution router providing multi-channel Server-Sent Events (SSE) streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse

from agent.graph import build_research_graph
from agent.llm import (
    AgentLLM,
    BaseAgentLLM,
    StreamingMockAgentLLM,
    get_stream_context,
    progress_callback_context,
)
from agent.state import ResearchState, merge_section_contexts, merge_url_sets
from api.session_store import SessionRecord, SessionStore, get_session_store
from rag.chunking import RecursiveMarkdownChunker
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import CrossEncoderReranker
from rag.vector_store import EphemeralVectorStore
from telemetry.manager import get_telemetry_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/research", tags=["research"])

PROVIDER_DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}


class ResearchRequest(BaseModel):
    """Schema for research topic initiation."""

    topic: str = Field(..., min_length=1, description="Research topic or query")
    max_iterations: int = Field(default=2, ge=0, le=5, description="Maximum cyclic reflection loops")
    retain_collection: bool = Field(
        default=False, description="Preserve ephemeral Qdrant collection after completion"
    )
    provider: str | None = Field(default=None, description="Optional LLM provider override")
    model: str | None = Field(default=None, description="Optional model name override")
    base_url: str | None = Field(default=None, description="Optional provider base URL override")
    api_key: str | None = Field(default=None, description="Optional transient provider API key")
    thinking_level: str | None = Field(
        default=None, description="Optional thinking/reasoning level (off, low, medium, high)"
    )


def _resolve_env_api_key(provider: str) -> str:
    """Resolve fallback API key from environment without exposing placeholder strings."""
    env_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "custom": "RWTH_GPT_API_KEY",
    }
    var_name = env_map.get(provider, "")
    val = os.getenv(var_name, "").strip() if var_name else ""
    if val.startswith("your_"):
        return ""
    return val


def _apply_request_llm_overrides(llm: BaseAgentLLM, request: ResearchRequest) -> BaseAgentLLM:
    """Build a request-scoped AgentLLM when UI selects a provider/model, leaving test mocks intact."""
    if not isinstance(llm, AgentLLM):
        return llm

    has_override = any(
        [request.provider, request.model, request.base_url, request.api_key, request.thinking_level]
    )
    if not has_override:
        return llm

    provider = (request.provider or llm.provider or "ollama").strip().lower()
    model = (request.model or llm.model).strip()
    if request.base_url:
        base_url = request.base_url.strip()
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", llm.base_url if llm.provider == "ollama" else "http://localhost:11434")
    elif provider == "custom":
        base_url = os.getenv("RWTH_GPT_BASE_URL", os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"))
    else:
        base_url = PROVIDER_DEFAULT_BASE_URLS.get(provider, llm.base_url)

    api_key = (request.api_key or "").strip() or _resolve_env_api_key(provider) or llm.api_key

    return AgentLLM(
        model=model,
        provider="openai" if provider in {"openrouter", "custom", "vllm"} else provider,
        base_url=base_url,
        api_key=api_key,
        timeout=llm.timeout,
        thinking_level=request.thinking_level,
    )


def get_llm() -> BaseAgentLLM:
    """Dependency provider for Agent LLM reading environment configuration."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower() or "ollama"
    model = os.getenv("MODEL_NAME", "deepsearch-3b:latest").strip() or "deepsearch-3b:latest"
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    elif provider in {"vllm", "custom"}:
        base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    else:
        base_url = PROVIDER_DEFAULT_BASE_URLS.get(provider)

    api_key = _resolve_env_api_key(provider)
    normalized_provider = "openai" if provider in {"openrouter", "custom", "vllm"} else provider
    return AgentLLM(model=model, provider=normalized_provider, base_url=base_url, api_key=api_key)


def get_vector_store() -> EphemeralVectorStore | None:
    """Dependency provider for Qdrant EphemeralVectorStore."""
    return None


def get_retriever() -> HybridRetriever | None:
    """Dependency provider for HybridRetriever."""
    return None


def get_reranker() -> CrossEncoderReranker | None:
    """Dependency provider for CrossEncoderReranker."""
    return None


def get_chunker() -> RecursiveMarkdownChunker | None:
    """Dependency provider for RecursiveMarkdownChunker."""
    return None


_LIST_ADD_STATE_FIELDS = frozenset({"search_queries", "executed_queries", "evidence_chunks"})
_SET_UNION_STATE_FIELDS = frozenset({"scraped_urls"})


def _dedupe_preserve_order(items: list[Any]) -> list[str]:
    """Return non-empty string items deduplicated in first-seen order."""
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _apply_state_update(state_data: dict[str, Any], node_output: dict[str, Any]) -> None:
    """Merge a LangGraph stream_mode='updates' node delta using ResearchState reducer semantics."""
    for key, value in node_output.items():
        if key in _LIST_ADD_STATE_FIELDS:
            existing = list(state_data.get(key) or [])
            if isinstance(value, list):
                existing.extend(value)
            state_data[key] = existing
        elif key in _SET_UNION_STATE_FIELDS:
            existing_set = set(state_data.get(key) or set())
            incoming_set = set(value or set())
            state_data[key] = merge_url_sets(existing_set, incoming_set)
        elif key == "section_contexts":
            existing_ctx = dict(state_data.get(key) or {})
            incoming_ctx = dict(value or {})
            state_data[key] = merge_section_contexts(existing_ctx, incoming_ctx)
        else:
            state_data[key] = value


async def run_agent_pipeline(
    request: ResearchRequest,
    queue: asyncio.Queue[ServerSentEvent | None],
    llm: BaseAgentLLM,
    vector_store: EphemeralVectorStore | None = None,
    retriever: HybridRetriever | None = None,
    reranker: CrossEncoderReranker | None = None,
    chunker: RecursiveMarkdownChunker | None = None,
    session_store: SessionStore | None = None,
) -> None:
    """Execute LangGraph agent cyclic machine and push multi-channel events into queue."""
    current_node = "start"
    effective_llm = _apply_request_llm_overrides(llm, request)
    effective_provider = (
        request.provider
        or getattr(effective_llm, "provider", None)
        or os.getenv("LLM_PROVIDER", "ollama")
    )
    effective_model = (
        request.model
        or getattr(effective_llm, "model", None)
        or os.getenv("MODEL_NAME", "deepsearch-3b:latest")
    )

    initial_state = ResearchState(
        research_topic=request.topic.strip(),
        max_iterations=request.max_iterations,
        retain_collection=request.retain_collection,
    )

    try:
        # Hook up node-scoped token streaming callback if supported by LLM
        async def _on_token(token: str) -> None:
            ctx = get_stream_context()
            await queue.put(
                ServerSentEvent(
                    event="token",
                    data=json.dumps({
                        "token": token,
                        "node": ctx.node,
                        "section": ctx.section,
                        "iteration": ctx.iteration,
                        "is_revision": ctx.is_revision,
                    }),
                )
            )

        if isinstance(effective_llm, (AgentLLM, StreamingMockAgentLLM)):
            effective_llm.token_callback = _on_token

        # Build graph
        graph = build_research_graph(
            llm=effective_llm,
            vector_store=vector_store,
            retriever=retriever,
            reranker=reranker,
            chunker=chunker,
        )

        # Initialize real OpenTelemetry root trace span for the research execution
        telemetry = get_telemetry_manager()
        start_time = time.time()
        last_state_data: dict[str, Any] = initial_state.model_dump()

        with telemetry.research_trace_span(
            session_id=initial_state.session_id,
            topic=initial_state.research_topic,
        ) as trace_session:
            trace_id = trace_session.trace_id
            trace_url = trace_session.trace_url

            # Emit initial start status with trace deep-link
            await queue.put(
                ServerSentEvent(
                    event="agent_status",
                    data=json.dumps({
                        "node": "start",
                        "phase": "started",
                        "status": f"Initializing research session for '{initial_state.research_topic}'",
                        "iteration": 0,
                        "max_iterations": initial_state.max_iterations,
                        "search_queries": [],
                        "scraped_urls": [],
                        "outline": [],
                        "sections_completed": 0,
                        "trace_id": trace_id,
                        "trace_url": trace_url,
                    }),
                )
            )

            async def _on_progress(payload: dict[str, Any]) -> None:
                nonlocal current_node
                if payload.get("phase") == "evidence" and payload.get("evidence_chunks"):
                    await queue.put(
                        ServerSentEvent(
                            event="chunk_preview",
                            data=json.dumps(payload["evidence_chunks"]),
                        )
                    )
                    return

                if payload.get("phase") == "section_sync" and "content" in payload:
                    await queue.put(
                        ServerSentEvent(
                            event="token",
                            data=json.dumps({
                                "token": payload["content"],
                                "node": "synthesis",
                                "section": payload.get("section"),
                                "iteration": payload.get("iteration", 0),
                                "is_revision": bool(payload.get("is_revision", False)),
                                "replace": True,
                            }),
                        )
                    )
                    return

                node_name = str(payload.get("node", current_node))
                current_node = node_name
                await queue.put(
                    ServerSentEvent(
                        event="agent_status",
                        data=json.dumps({
                            "node": node_name,
                            "phase": payload.get("phase", "started"),
                            "status": payload.get("status", f"Running '{node_name}'"),
                            "section": payload.get("section"),
                            "section_index": payload.get("section_index"),
                            "total_sections": payload.get("total_sections"),
                            "is_revision": payload.get("is_revision"),
                            "iteration": payload.get("iteration", last_state_data.get("iteration_count", 0)),
                            "max_iterations": initial_state.max_iterations,
                            "search_queries": _dedupe_preserve_order(last_state_data.get("search_queries", [])),
                            "scraped_urls": sorted(str(u) for u in last_state_data.get("scraped_urls", [])),
                            "outline": last_state_data.get("outline", []),
                            "sections_completed": len(last_state_data.get("sections", {})),
                            "trace_id": trace_id,
                            "trace_url": trace_url,
                        }),
                    )
                )

            # Stream graph node updates with live node/section start progress
            with progress_callback_context(_on_progress):
                async for update in graph.astream(initial_state, stream_mode="updates"):
                    for node_name, node_output in update.items():
                        current_node = node_name
                        _apply_state_update(last_state_data, node_output)

                        search_queries = _dedupe_preserve_order(last_state_data.get("search_queries", []))
                        scraped_urls = sorted(str(u) for u in last_state_data.get("scraped_urls", []))
                        outline = last_state_data.get("outline", [])
                        sections = last_state_data.get("sections", {})
                        iteration_count = last_state_data.get("iteration_count", 0)

                        await queue.put(
                            ServerSentEvent(
                                event="agent_status",
                                data=json.dumps({
                                    "node": node_name,
                                    "phase": "completed",
                                    "status": f"Node '{node_name}' completed execution",
                                    "iteration": iteration_count,
                                    "max_iterations": initial_state.max_iterations,
                                    "search_queries": search_queries,
                                    "scraped_urls": scraped_urls,
                                    "outline": outline,
                                    "sections_completed": len(sections),
                                    "trace_id": trace_id,
                                    "trace_url": trace_url,
                                }),
                            )
                        )

                        # Emit citation_map as separate event if generated by compiler
                        if node_name == "compiler" and "citation_map" in node_output:
                            await queue.put(
                                ServerSentEvent(
                                    event="citation_map",
                                    data=json.dumps(node_output["citation_map"]),
                                )
                            )

        # Emit completion summary and persist local dossier (without API keys)
        wall_clock = round(time.time() - start_time, 2)
        final_report = last_state_data.get("final_report", "") or ""
        citation_map = last_state_data.get("citation_map", {}) or {}
        iterations_done = last_state_data.get("iteration_count", 0)

        if session_store is not None:
            try:
                session_store.save_session(
                    SessionRecord(
                        session_id=initial_state.session_id,
                        topic=initial_state.research_topic,
                        wall_clock_seconds=wall_clock,
                        iterations=iterations_done,
                        max_iterations=initial_state.max_iterations,
                        provider=str(effective_provider),
                        model=str(effective_model),
                        outline=list(last_state_data.get("outline", [])),
                        search_queries=_dedupe_preserve_order(last_state_data.get("search_queries", [])),
                        scraped_urls=sorted(str(u) for u in last_state_data.get("scraped_urls", [])),
                        citation_map=citation_map,
                        evidence_chunks=list(last_state_data.get("evidence_chunks", [])),
                        section_contexts=dict(last_state_data.get("section_contexts", {})),
                        final_report=final_report,
                        trace_id=trace_id,
                        trace_url=trace_url,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to persist session %s: %s", initial_state.session_id, exc)

        await queue.put(
            ServerSentEvent(
                event="done",
                data=json.dumps({
                    "session_id": initial_state.session_id,
                    "topic": initial_state.research_topic,
                    "final_report": final_report,
                    "iterations": iterations_done,
                    "wall_clock_seconds": wall_clock,
                    "provider": str(effective_provider),
                    "model": str(effective_model),
                    "trace_id": trace_id,
                    "trace_url": trace_url,
                }),
            )
        )

    except asyncio.CancelledError:
        logger.info("Research session %s cancelled by client disconnection", initial_state.session_id)
        raise
    except Exception as exc:
        logger.exception("Research execution failed at node %s", current_node)
        await queue.put(
            ServerSentEvent(
                event="error",
                data=json.dumps({"error": str(exc), "node": current_node}),
            )
        )
    finally:
        await queue.put(None)


@router.post("/stream")
async def stream_research(
    request: ResearchRequest,
    raw_request: Request,
    llm: Annotated[BaseAgentLLM, Depends(get_llm)],
    session_store: Annotated[SessionStore, Depends(get_session_store)],
    vector_store: Annotated[EphemeralVectorStore | None, Depends(get_vector_store)] = None,
    retriever: Annotated[HybridRetriever | None, Depends(get_retriever)] = None,
    reranker: Annotated[CrossEncoderReranker | None, Depends(get_reranker)] = None,
    chunker: Annotated[RecursiveMarkdownChunker | None, Depends(get_chunker)] = None,
) -> EventSourceResponse:
    """Stream multi-channel Server-Sent Events (SSE) for cyclic deep research execution."""
    queue: asyncio.Queue[ServerSentEvent | None] = asyncio.Queue()

    pipeline_task = asyncio.create_task(
        run_agent_pipeline(
            request=request,
            queue=queue,
            llm=llm,
            vector_store=vector_store,
            retriever=retriever,
            reranker=reranker,
            chunker=chunker,
            session_store=session_store,
        )
    )

    async def event_generator() -> AsyncIterator[ServerSentEvent]:
        try:
            while True:
                if await raw_request.is_disconnected():
                    logger.info("Client disconnected from SSE stream")
                    break

                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1.0)
                except TimeoutError:
                    continue

                if event is None:
                    break
                yield event
        finally:
            if not pipeline_task.done():
                pipeline_task.cancel()
                try:
                    await pipeline_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Suppressed cancellation error on pipeline task cleanup: %s", exc)

    return EventSourceResponse(event_generator())
