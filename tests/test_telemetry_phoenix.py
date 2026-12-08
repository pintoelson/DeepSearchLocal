"""Unit tests for Arize Phoenix telemetry manager and custom span context managers."""

import os
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag.models import DocumentChunk
from rag.vector_store import EphemeralVectorStore
from telemetry.manager import TelemetryManager, TraceSession, get_telemetry_manager
from telemetry.spans import (
    HAS_OTEL,
    embedding_span,
    langgraph_node_context,
    llm_span,
    rag_retrieval_span,
    record_embedding_batch,
    record_llm_result,
    rerank_span,
    tool_span,
)


def test_telemetry_manager_singleton():
    """Verify TelemetryManager singleton behavior and defaults."""
    mgr1 = get_telemetry_manager()
    mgr2 = TelemetryManager.get_instance()
    assert mgr1 is mgr2
    assert mgr1.project_name == os.getenv("PHOENIX_PROJECT_NAME", "deepsearch-local")
    assert mgr1.port == int(os.getenv("PHOENIX_PORT", "6006"))


def test_create_trace_session_and_relay_project_url():
    """Verify TraceSession formatting uses Relay global project ID when available and falls back safely."""
    mgr = TelemetryManager()

    # Fallback when Phoenix REST API is unreachable: points to root rather than invalid /projects/<name>
    with patch("telemetry.manager.httpx.get", side_effect=OSError("connection refused")):
        fallback_session = mgr.create_trace_session(session_id="test_sess_fallback")
        assert isinstance(fallback_session, TraceSession)
        assert fallback_session.session_id == "test_sess_fallback"
        assert len(fallback_session.trace_id) == 32
        assert fallback_session.trace_url == f"{mgr.base_url}/"

    # Resolved Relay global project ID URL formatting
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"data": {"id": "UHJvamVjdDoy", "name": mgr.project_name}}
    with patch("telemetry.manager.httpx.get", return_value=mock_resp) as mock_get:
        session = mgr.create_trace_session(session_id="test_sess_123")
        assert session.trace_url == f"{mgr.base_url}/projects/UHJvamVjdDoy/traces/{session.trace_id}"
        assert mgr.get_trace_url() == f"{mgr.base_url}/projects/UHJvamVjdDoy"
        # Second call uses cached Relay project ID without extra HTTP lookup
        assert mock_get.call_count == 1


def test_start_fails_closed_when_launch_app_returns_none():
    """Verify TelemetryManager does not mark active if px.launch_app returns None."""
    mgr = TelemetryManager()
    with patch("telemetry.manager.px.active_session", return_value=None), \
         patch.object(mgr, "_is_phoenix_listening", return_value=False), \
         patch("telemetry.manager.px.launch_app", return_value=None):
        mgr.start()
        assert mgr.is_active is False
        assert mgr.last_error is not None
        assert "failed to start" in mgr.last_error.lower()


def test_start_attaches_to_external_phoenix_server():
    """Verify TelemetryManager attaches cleanly when Phoenix is already running on host:port."""
    mgr = TelemetryManager()
    fake_provider = TracerProvider()
    fake_instrumentor = MagicMock()
    fake_instrumentor.is_instrumented_by_opentelemetry = False

    with patch("telemetry.manager.px.active_session", return_value=None), \
         patch.object(mgr, "_is_phoenix_listening", return_value=True), \
         patch("telemetry.manager.px.launch_app") as mock_launch, \
         patch("telemetry.manager.register_phoenix_tracer", return_value=fake_provider) as mock_reg, \
         patch("telemetry.manager.LangChainInstrumentor", return_value=fake_instrumentor), \
         patch.object(mgr, "resolve_project_id", return_value="UHJvamVjdDoy"):
        mgr.start()
        mock_launch.assert_not_called()
        mock_reg.assert_called_once()
        assert mock_reg.call_args.kwargs["set_global_tracer_provider"] is False
        assert mgr.is_active is True
        assert mgr.is_owned_embedded is False


def test_research_trace_span_shares_real_otel_trace_id():
    """Verify research_trace_span emits a real 32-hex OTel trace_id shared with child spans."""
    mgr = TelemetryManager()
    mgr._tracer_provider = TracerProvider()

    with (
        patch.object(mgr, "resolve_project_id", return_value="UHJvamVjdDoy"),
        patch("telemetry.spans.get_telemetry_manager", return_value=mgr),
        mgr.research_trace_span(session_id="sess_real", topic="Test Topic") as trace_sess,
    ):
        assert len(trace_sess.trace_id) == 32
        assert int(trace_sess.trace_id, 16) != 0
        assert trace_sess.trace_url == f"{mgr.base_url}/projects/UHJvamVjdDoy/traces/{trace_sess.trace_id}"
        with tool_span("web_search", {"query": "test"}) as child_span:
            child_trace_id = format(child_span.get_span_context().trace_id, "032x")
            assert child_trace_id == trace_sess.trace_id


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


def test_embedding_span_records_openinference_vectors():
    """Verify embedding_span + record_embedding_batch emits OpenInference EMBEDDING attributes."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    mgr = TelemetryManager()
    mgr._tracer_provider = provider

    with (
        patch("telemetry.spans.get_telemetry_manager", return_value=mgr),
        embedding_span(
            model_name="BAAI/bge-small-en-v1.5",
            attributes={"session_id": "sess_emb", "chunk_count": 2},
        ) as span,
    ):
        record_embedding_batch(
            span,
            texts=["Chunk one text", "Chunk two text"],
            vectors=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        )

    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = dict(finished[0].attributes or {})
    assert attrs["openinference.span.kind"] == "EMBEDDING"
    assert attrs["embedding.model_name"] == "BAAI/bge-small-en-v1.5"
    assert attrs["rag.session_id"] == "sess_emb"
    assert attrs["embedding.embeddings.0.embedding.text"] == "Chunk one text"
    assert list(attrs["embedding.embeddings.0.embedding.vector"]) == pytest.approx([0.1, 0.2, 0.3])
    assert attrs["embedding.embeddings.1.embedding.text"] == "Chunk two text"
    assert list(attrs["embedding.embeddings.1.embedding.vector"]) == pytest.approx([0.4, 0.5, 0.6])


def test_vector_store_add_documents_emits_embedding_span():
    """Verify EphemeralVectorStore.add_documents exports chunk vectors as EMBEDDING spans."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    mgr = TelemetryManager()
    mgr._tracer_provider = provider

    mock_pipeline = MagicMock()
    mock_pipeline.dense_model_name = "BAAI/bge-small-en-v1.5"
    mock_pipeline.embed_chunks_dense.return_value = [[0.25] * 384]
    mock_pipeline.embed_chunks_sparse.return_value = [{"indices": [1, 2], "values": [0.5, 0.8]}]

    store = EphemeralVectorStore(use_memory=True, embedding_pipeline=mock_pipeline)
    chunk = DocumentChunk(
        chunk_id="emb_chunk_1",
        source_url="https://example.com",
        page_title="Test Page",
        heading_path="Overview",
        raw_content="Vector telemetry test content.",
        embedding_text="Test Page > Overview\nVector telemetry test content.",
        token_count=8,
        chunk_index=0,
    )

    with patch("telemetry.spans.get_telemetry_manager", return_value=mgr):
        upserted = store.add_documents("sess_vec", [chunk])

    assert upserted == 1
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = dict(finished[0].attributes or {})
    assert attrs["openinference.span.kind"] == "EMBEDDING"
    assert attrs["rag.session_id"] == "sess_vec"
    assert len(attrs["embedding.embeddings.0.embedding.vector"]) == 384
    assert "Vector telemetry test content." in attrs["embedding.embeddings.0.embedding.text"]


def test_langgraph_node_context_nests_child_spans():
    """Verify langgraph_node_context attaches the active node span so child spans nest under it."""
    import uuid

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    mgr = TelemetryManager()
    mgr._tracer_provider = provider
    tracer = provider.get_tracer("test")

    run_id = uuid.uuid4()
    with tracer.start_as_current_span("research:session"):
        node_span = tracer.start_span("search_scrape")
        handler = MagicMock()
        handler.get_span.return_value = node_span
        cb_manager = MagicMock()
        cb_manager.parent_run_id = run_id
        cb_manager.handlers = [handler]
        cb_manager.inheritable_handlers = []

        with (
            patch("telemetry.spans.get_telemetry_manager", return_value=mgr),
            langgraph_node_context({"callbacks": cb_manager}),
            tool_span("web_search", {"query": "rag"}),
        ):
            pass
        node_span.end()

    finished = {s.name: s for s in exporter.get_finished_spans()}
    assert finished["tool:web_search"].parent.span_id == finished["search_scrape"].context.span_id
    assert finished["tool:web_search"].parent.span_id != finished["research:session"].context.span_id


def test_llm_span_records_openinference_tokens():
    """Verify llm_span and record_llm_result emit OpenInference LLM attributes and token counts."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    mgr = TelemetryManager()
    mgr._tracer_provider = provider

    with (
        patch("telemetry.spans.get_telemetry_manager", return_value=mgr),
        llm_span(
            model_name="qwen2.5:3b",
            provider="ollama",
            messages=[{"role": "user", "content": "Summarize RAG"}],
            invocation_params={"temperature": 0.2},
        ) as span,
    ):
        record_llm_result(span, output_text="RAG combines retrieval and generation.", prompt_tokens=12, completion_tokens=8)

    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = dict(finished[0].attributes or {})
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.model_name"] == "qwen2.5:3b"
    assert attrs["llm.provider"] == "ollama"
    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == "Summarize RAG"
    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert attrs["llm.output_messages.0.message.content"] == "RAG combines retrieval and generation."
    assert attrs["llm.token_count.prompt"] == 12
    assert attrs["llm.token_count.completion"] == 8
    assert attrs["llm.token_count.total"] == 20
