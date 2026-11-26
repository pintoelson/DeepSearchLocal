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

    tracer = trace.get_tracer("deepsearch-local.tools")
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

    tracer = trace.get_tracer("deepsearch-local.rag")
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

    tracer = trace.get_tracer("deepsearch-local.rag")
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
