"""Custom span context managers for RAG stages and in-process tool executions."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    HAS_OTEL = True
except ImportError:
    HAS_OTEL = False

from telemetry.manager import get_telemetry_manager


def _get_tracer(name: str) -> Any:
    """Resolve tracer from TelemetryManager's isolated provider, falling back to global OTel."""
    tracer = get_telemetry_manager().get_tracer(name)
    if tracer is not None:
        return tracer
    return trace.get_tracer(name)


@contextlib.contextmanager
def tool_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    """Record an OpenInference tool execution span.

    Args:
        name: Name of the tool (e.g. 'web_search', 'fetch_page_markdown').
        attributes: Dictionary of tool parameters and metadata.
    """
    if not HAS_OTEL:
        yield None
        return

    tracer = _get_tracer("deepsearch-local.tools")
    span_attributes = {
        "openinference.span.kind": "TOOL",
        "tool.name": name,
    }
    if attributes:
        for k, v in attributes.items():
            span_attributes[f"tool.parameters.{k}"] = str(v)

    start_time = time.perf_counter()
    with tracer.start_as_current_span(name=f"tool:{name}", attributes=span_attributes) as span:
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            span.set_attribute("tool.execution_duration_sec", elapsed)


@contextlib.contextmanager
def rag_retrieval_span(
    query: str,
    top_k: int = 15,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Record a Qdrant hybrid retrieval span.

    Args:
        query: Retrieval search string or section title.
        top_k: Number of candidate chunks requested.
        attributes: Additional contextual tags (e.g. collection name, RRF constant).
    """
    if not HAS_OTEL:
        yield None
        return

    tracer = _get_tracer("deepsearch-local.rag")
    span_attributes = {
        "openinference.span.kind": "RETRIEVER",
        "rag.query": query,
        "rag.top_k": top_k,
    }
    if attributes:
        for k, v in attributes.items():
            span_attributes[f"rag.{k}"] = str(v)

    start_time = time.perf_counter()
    with tracer.start_as_current_span(name="rag:hybrid_retrieval", attributes=span_attributes) as span:
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            span.set_attribute("rag.retrieval_duration_sec", elapsed)


@contextlib.contextmanager
def rerank_span(
    query: str,
    candidate_count: int,
    top_k: int = 4,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Record a cross-encoder reranking span.

    Args:
        query: Target text against which candidates are scored.
        candidate_count: Number of input candidates evaluated.
        top_k: Number of top reranked chunks retained.
        attributes: Additional metadata (e.g. model name, execution device).
    """
    if not HAS_OTEL:
        yield None
        return

    tracer = _get_tracer("deepsearch-local.rag")
    span_attributes = {
        "openinference.span.kind": "RERANKER",
        "reranker.query": query,
        "reranker.input_candidates": candidate_count,
        "reranker.top_k": top_k,
    }
    if attributes:
        for k, v in attributes.items():
            span_attributes[f"reranker.{k}"] = str(v)

    start_time = time.perf_counter()
    with tracer.start_as_current_span(name="rag:cross_encoder_rerank", attributes=span_attributes) as span:
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            span.set_attribute("reranker.duration_sec", elapsed)


@contextlib.contextmanager
def embedding_span(
    model_name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Record an OpenInference EMBEDDING span for indexed RAG chunk vectors.

    Args:
        model_name: Embedding model identifier (e.g. 'BAAI/bge-small-en-v1.5').
        attributes: Optional metadata tags (e.g. session_id, chunk_count).
    """
    if not HAS_OTEL:
        yield None
        return

    tracer = _get_tracer("deepsearch-local.rag")
    span_attributes: dict[str, Any] = {
        "openinference.span.kind": "EMBEDDING",
        "embedding.model_name": model_name,
    }
    if attributes:
        for k, v in attributes.items():
            span_attributes[f"rag.{k}"] = str(v)

    start_time = time.perf_counter()
    with tracer.start_as_current_span(name="rag:embed_chunks", attributes=span_attributes) as span:
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            span.set_attribute("embedding.duration_sec", elapsed)


def record_embedding_batch(
    span: Any,
    texts: list[str],
    vectors: list[list[float]],
    max_text_chars: int = 1000,
) -> None:
    """Attach OpenInference embedding text and vector attributes onto an EMBEDDING span."""
    if span is None or not texts or not vectors:
        return

    for idx, (text, vector) in enumerate(zip(texts, vectors)):
        span.set_attribute(
            f"embedding.embeddings.{idx}.embedding.text",
            str(text)[:max_text_chars],
        )
        span.set_attribute(
            f"embedding.embeddings.{idx}.embedding.vector",
            [float(x) for x in vector],
        )


@contextlib.contextmanager
def langgraph_node_context(config: Any = None) -> Iterator[None]:
    """Attach the active LangGraph node's OpenInference span to OTel contextvars."""
    if not HAS_OTEL or not isinstance(config, dict):
        yield
        return

    cb_manager = config.get("callbacks")
    parent_run_id = getattr(cb_manager, "parent_run_id", None)
    if cb_manager is None or parent_run_id is None:
        yield
        return

    handlers = list(getattr(cb_manager, "handlers", []) or []) + list(
        getattr(cb_manager, "inheritable_handlers", []) or []
    )
    node_span = None
    for handler in handlers:
        get_span = getattr(handler, "get_span", None)
        if callable(get_span):
            candidate = get_span(parent_run_id)
            if candidate is not None:
                node_span = candidate
                break

    if node_span is None:
        yield
        return

    with trace.use_span(node_span, end_on_exit=False):
        yield


@contextlib.contextmanager
def llm_span(
    model_name: str,
    provider: str,
    messages: list[dict[str, str]],
    invocation_params: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Record an OpenInference LLM span for direct chat completion calls."""
    if not HAS_OTEL:
        yield None
        return

    import json

    tracer = _get_tracer("deepsearch-local.llm")
    span_attributes: dict[str, Any] = {
        "openinference.span.kind": "LLM",
        "llm.model_name": model_name,
        "llm.provider": provider,
    }
    if invocation_params:
        span_attributes["llm.invocation_parameters"] = json.dumps(invocation_params)

    for idx, msg in enumerate(messages):
        span_attributes[f"llm.input_messages.{idx}.message.role"] = str(msg.get("role", "user"))
        span_attributes[f"llm.input_messages.{idx}.message.content"] = str(msg.get("content", ""))

    start_time = time.perf_counter()
    with tracer.start_as_current_span(name=f"llm:{provider}/{model_name}", attributes=span_attributes) as span:
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            span.record_exception(exc)
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            span.set_attribute("llm.duration_sec", elapsed)


def record_llm_result(
    span: Any,
    output_text: str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    """Attach output message and OpenInference token counts onto an LLM span."""
    if span is None:
        return

    span.set_attribute("llm.output_messages.0.message.role", "assistant")
    span.set_attribute("llm.output_messages.0.message.content", output_text)

    if prompt_tokens is not None:
        span.set_attribute("llm.token_count.prompt", int(prompt_tokens))
    if completion_tokens is not None:
        span.set_attribute("llm.token_count.completion", int(completion_tokens))
    if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
    if total_tokens is not None:
        span.set_attribute("llm.token_count.total", int(total_tokens))
