"""Unit tests for Arize Phoenix telemetry manager and custom span context managers."""

import os

import pytest

from telemetry.manager import TelemetryManager, TraceSession, get_telemetry_manager
from telemetry.spans import HAS_OTEL, rag_retrieval_span, rerank_span, tool_span


def test_telemetry_manager_singleton():
    """Verify TelemetryManager singleton behavior and defaults."""
    mgr1 = get_telemetry_manager()
    mgr2 = TelemetryManager.get_instance()
    assert mgr1 is mgr2
    assert mgr1.project_name == os.getenv("PHOENIX_PROJECT_NAME", "deepsearch-local")
    assert mgr1.port == int(os.getenv("PHOENIX_PORT", "6006"))


def test_create_trace_session():
    """Verify deterministic trace session generation and deep link formatting."""
    mgr = get_telemetry_manager()
    session = mgr.create_trace_session(session_id="test_sess_123")

    assert isinstance(session, TraceSession)
    assert session.session_id == "test_sess_123"
    assert len(session.trace_id) == 32
    assert f":{mgr.port}/projects/{mgr.project_name}/traces/{session.trace_id}" in session.trace_url


def test_tool_span_execution():
    """Verify tool_span records execution and handles exceptions gracefully."""
    with tool_span("web_search", {"query": "test query", "max_results": 5}) as span:
        assert span is not None or not HAS_OTEL

    # Verify exception recording
    with pytest.raises(ValueError, match="Scrape failed"), tool_span("fetch_page_markdown", {"url": "https://example.com"}):
        raise ValueError("Scrape failed")


def test_rag_spans():
    """Verify RAG retrieval and rerank custom span context managers."""
    with rag_retrieval_span(query="AMD Ryzen 7000", top_k=15, attributes={"session_id": "sess_abc"}):
        pass

    with rerank_span(query="AMD Ryzen 7000", candidate_count=15, top_k=4):
        pass
