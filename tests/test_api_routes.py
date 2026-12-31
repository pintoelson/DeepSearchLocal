"""Integration tests for FastAPI application routes (health check and SSE research streaming)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agent.llm import StreamingMockAgentLLM
from api.main import create_app
from api.routes.research import (
    get_llm,
    get_reranker,
    get_retriever,
    get_vector_store,
)
from api.session_store import SessionStore, get_session_store
from mcp_server.tools.models import SearchResult
from rag.models import DocumentChunk, ScoredChunk


@pytest.mark.asyncio
async def test_health_check_dependencies_online(monkeypatch: pytest.MonkeyPatch):
    """Verify health check reports online when probe endpoints respond successfully."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    app = create_app()

    async def mock_probe(base_url: str, path: str = "/"):
        return {"status": "online", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert data["service"] == "deepsearch-local-api"
            assert data["dependencies"]["ollama"]["status"] == "online"
            assert data["dependencies"]["qdrant"]["status"] == "online"
            assert data["dependencies"]["qdrant"]["mode"] == "server"


@pytest.mark.asyncio
async def test_health_check_dependencies_offline(monkeypatch: pytest.MonkeyPatch):
    """Verify health check gracefully flags offline when probe connections fail in server mode."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    app = create_app()

    async def mock_probe_fail(base_url: str, path: str = "/"):
        return {"status": "offline", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe_fail):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert data["dependencies"]["ollama"]["status"] == "offline"
            assert data["dependencies"]["qdrant"]["status"] == "offline"


@pytest.mark.asyncio
async def test_health_check_qdrant_memory_mode_default(monkeypatch: pytest.MonkeyPatch):
    """Verify health check reports Qdrant online in memory mode without probing :6333."""
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    app = create_app()

    async def mock_probe_fail(base_url: str, path: str = "/"):
        return {"status": "offline", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe_fail):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["dependencies"]["qdrant"]["status"] == "online"
            assert data["dependencies"]["qdrant"]["mode"] == "memory"
            assert data["dependencies"]["qdrant"]["url"] == "memory://"


@pytest.mark.asyncio
async def test_stream_research_validation_error():
    """Verify request validation rejects empty topic and out-of-range iterations."""
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Empty topic
        resp = await client.post("/api/research/stream", json={"topic": ""})
        assert resp.status_code == 422

        # Invalid max_iterations
        resp2 = await client.post(
            "/api/research/stream", json={"topic": "Quantum", "max_iterations": 10}
        )
        assert resp2.status_code == 422


@pytest.mark.asyncio
async def test_stream_research_lifecycle_success():
    """Verify full multi-channel SSE streaming lifecycle emits agent_status, token, citation_map, and done."""
    app = create_app()

    # Setup mock LLM responses
    planner_resp = """{
      "outline": ["1. Executive Summary", "2. Technical Architecture"],
      "search_queries": ["photonic computing quantum"]
    }"""
    synth_resp = "Photonic computing leverages light [^chunk_p1]."
    reflect_resp = """{
      "has_gaps": false,
      "sections_to_revise": [],
      "unresolved_gaps": [],
      "follow_up_queries": []
    }"""

    def mock_handler(messages):
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        elif "scientific research synthesizer" in system_content:
            return synth_resp
        elif "critical scientific research auditor" in system_content:
            return reflect_resp
        return "{}"

    mock_llm = StreamingMockAgentLLM(custom_handler=mock_handler)

    doc_chunk = DocumentChunk(
        chunk_id="chunk_p1",
        source_url="https://nature.com/photonics",
        page_title="Photonic Quantum Supremacy",
        heading_path="Overview",
        raw_content="Photonic systems demonstrate speedups with zero thermal dissipation.",
        embedding_text="Photonic systems demonstrate speedups with zero thermal dissipation.",
        token_count=12,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.96, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(
            chunk=doc_chunk,
            hybrid_score=0.96,
            dense_score=0.9,
            sparse_score=0.9,
            reranker_score=0.99,
        )
    ]

    # Override FastAPI dependencies
    app.dependency_overrides[get_llm] = lambda: mock_llm
    app.dependency_overrides[get_vector_store] = lambda: mock_store
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_reranker] = lambda: mock_reranker

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(
                title="Photonics News",
                url="https://nature.com/photonics",
                snippet="Photonic quantum overview.",
            )
        ]
        mock_scrape.return_value = "# Photonic Quantum Supremacy\nBody article text."

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            events_received: list[dict[str, str]] = []

            async with client.stream(
                "POST",
                "/api/research/stream",
                json={"topic": "Photonic Computing", "max_iterations": 1},
            ) as response:
                assert response.status_code == 200
                assert "text/event-stream" in response.headers["content-type"]

                current_event = "message"
                current_data: list[str] = []

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if current_data:
                            events_received.append({
                                "event": current_event,
                                "data": "\n".join(current_data),
                            })
                            current_event = "message"
                            current_data = []
                        continue

                    if line.startswith("event:"):
                        current_event = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        current_data.append(line.replace("data:", "").strip())

                if current_data:
                    events_received.append({
                        "event": current_event,
                        "data": "\n".join(current_data),
                    })

            # Inspect received events
            event_types = [e["event"] for e in events_received]
            assert "agent_status" in event_types
            assert "token" in event_types
            assert "citation_map" in event_types
            assert "done" in event_types

            # Verify token payload
            token_events = [e for e in events_received if e["event"] == "token"]
            assert len(token_events) > 0
            first_token_data = json.loads(token_events[0]["data"])
            assert "token" in first_token_data

            # Verify citation_map payload
            citation_events = [e for e in events_received if e["event"] == "citation_map"]
            assert len(citation_events) == 1
            cmap = json.loads(citation_events[0]["data"])
            assert "1" in cmap
            assert cmap["1"]["url"] == "https://nature.com/photonics"

            # Verify live chunk_preview payload emitted during synthesis
            preview_events = [e for e in events_received if e["event"] == "chunk_preview"]
            assert len(preview_events) >= 1
            preview_items = json.loads(preview_events[0]["data"])
            assert preview_items[0]["chunk_id"] == "chunk_p1"
            assert preview_items[0]["url"] == "https://nature.com/photonics"

            # Verify done payload
            done_events = [e for e in events_received if e["event"] == "done"]
            assert len(done_events) == 1
            done_payload = json.loads(done_events[0]["data"])
            assert done_payload["topic"] == "Photonic Computing"
            assert "final_report" in done_payload
            assert "[1]" in done_payload["final_report"]


@pytest.mark.asyncio
async def test_stream_research_error_emission():
    """Verify error event is emitted to SSE stream when unhandled pipeline exception occurs."""
    app = create_app()

    def mock_exploding_handler(messages):
        raise RuntimeError("Model execution crashed unexpectedly")

    mock_llm = StreamingMockAgentLLM(custom_handler=mock_exploding_handler)
    app.dependency_overrides[get_llm] = lambda: mock_llm

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        events_received = []

        async with client.stream(
            "POST",
            "/api/research/stream",
            json={"topic": "Exploding Topic", "max_iterations": 1},
        ) as response:
            assert response.status_code == 200

            current_event = "message"
            current_data = []

            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    if current_data:
                        events_received.append({
                            "event": current_event,
                            "data": "\n".join(current_data),
                        })
                        current_event = "message"
                        current_data = []
                    continue

                if line.startswith("event:"):
                    current_event = line.replace("event:", "").strip()
                elif line.startswith("data:"):
                    current_data.append(line.replace("data:", "").strip())

        event_types = [e["event"] for e in events_received]
        assert "error" in event_types

        error_event = next(e for e in events_received if e["event"] == "error")
        error_data = json.loads(error_event["data"])
        assert "Model execution crashed unexpectedly" in error_data["error"]


@pytest.mark.asyncio
async def test_stream_research_revision_token_metadata():
    """Verify synthesis token and status events emit iteration and is_revision metadata across loops."""
    app = create_app()

    planner_resp = """{
      "outline": ["1. Overview", "2. Benchmarks"],
      "search_queries": ["initial benchmark query"]
    }"""
    reflect_first = """{
      "has_gaps": true,
      "sections_to_revise": ["2. Benchmarks"],
      "unresolved_gaps": ["Missing latency metrics"],
      "follow_up_queries": ["latency benchmark query"]
    }"""
    reflect_second = """{
      "has_gaps": false,
      "sections_to_revise": [],
      "unresolved_gaps": [],
      "follow_up_queries": []
    }"""

    reflect_calls = 0

    def mock_handler(messages):
        nonlocal reflect_calls
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        if "iterative revision" in system_content:
            return "Revised benchmarks with latency [^chunk_p1]."
        if "scientific research synthesizer" in system_content:
            return "Initial draft text [^chunk_p1]."
        if "critical scientific research auditor" in system_content:
            reflect_calls += 1
            return reflect_first if reflect_calls == 1 else reflect_second
        return "{}"

    mock_llm = StreamingMockAgentLLM(custom_handler=mock_handler)

    doc_chunk = DocumentChunk(
        chunk_id="chunk_p1",
        source_url="https://example.com/bench",
        page_title="Benchmark Report",
        heading_path="Benchmarks",
        raw_content="Latency is 1.5ms.",
        embedding_text="Latency is 1.5ms.",
        token_count=6,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(
            chunk=doc_chunk,
            hybrid_score=0.95,
            dense_score=0.9,
            sparse_score=0.9,
            reranker_score=0.98,
        )
    ]

    app.dependency_overrides[get_llm] = lambda: mock_llm
    app.dependency_overrides[get_vector_store] = lambda: mock_store
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_reranker] = lambda: mock_reranker

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(
                title="Benchmark Report",
                url="https://example.com/bench",
                snippet="Latency metrics.",
            )
        ]
        mock_scrape.return_value = "# Benchmark Report\nLatency is 1.5ms."

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            events_received: list[dict[str, str]] = []

            async with client.stream(
                "POST",
                "/api/research/stream",
                json={"topic": "GPU Benchmarks", "max_iterations": 2},
            ) as response:
                assert response.status_code == 200
                current_event = "message"
                current_data: list[str] = []

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if current_data:
                            events_received.append({
                                "event": current_event,
                                "data": "\n".join(current_data),
                            })
                            current_event = "message"
                            current_data = []
                        continue
                    if line.startswith("event:"):
                        current_event = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        current_data.append(line.replace("data:", "").strip())

                if current_data:
                    events_received.append({
                        "event": current_event,
                        "data": "\n".join(current_data),
                    })

    synth_tokens = [
        json.loads(e["data"])
        for e in events_received
        if e["event"] == "token" and json.loads(e["data"]).get("node") == "synthesis"
    ]
    assert len(synth_tokens) > 0

    iter0_tokens = [t for t in synth_tokens if t["iteration"] == 0]
    iter1_tokens = [t for t in synth_tokens if t["iteration"] == 1]

    assert {t["section"] for t in iter0_tokens} == {"1. Overview", "2. Benchmarks"}
    assert all(t["is_revision"] is False for t in iter0_tokens)

    assert {t["section"] for t in iter1_tokens} == {"2. Benchmarks"}
    assert all(t["is_revision"] is True for t in iter1_tokens)

    synth_section_statuses = [
        json.loads(e["data"])
        for e in events_received
        if e["event"] == "agent_status"
        and json.loads(e["data"]).get("node") == "synthesis"
        and json.loads(e["data"]).get("section")
    ]
    rev_status = next(s for s in synth_section_statuses if s.get("is_revision") is True)
    assert rev_status["section"] == "2. Benchmarks"
    assert rev_status["iteration"] == 1


@pytest.mark.asyncio
async def test_research_stream_emits_replace_token_on_section_sync():
    """Verify leaked prompt sanitization or zero-evidence fallback emits a replace=true token event."""
    app = create_app()
    planner_resp = """{
      "outline": ["1. Covered Section", "2. Missing Evidence Section"],
      "search_queries": ["covered query"]
    }"""
    reflect_resp = """{
      "has_gaps": false,
      "sections_to_revise": [],
      "unresolved_gaps": [],
      "follow_up_queries": []
    }"""

    def mock_handler(messages):
        sys_msg = messages[0]["content"] if messages else ""
        if "expert research planner" in sys_msg:
            return planner_resp
        if "scientific research synthesizer" in sys_msg:
            return (
                "Clean synthesis prose [^chunk_ok].\n\n"
                "Newly Retrieved Evidence Passages:\n"
                "[Chunk chunk_ok] Title: Covered Doc\n"
                "Raw evidence text."
            )
        if "critical scientific research auditor" in sys_msg:
            return reflect_resp
        return "{}"

    mock_llm = StreamingMockAgentLLM(custom_handler=mock_handler)
    doc_chunk = DocumentChunk(
        chunk_id="chunk_ok",
        source_url="https://example.com/covered",
        page_title="Covered Doc",
        heading_path="Overview",
        raw_content="Covered section empirical metric 42ms.",
        embedding_text="Covered section empirical metric 42ms.",
        token_count=8,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()

    def retrieve_side_effect(session_id: str, query: str, top_k: int = 15):
        if "Missing Evidence" in query:
            return []
        return [ScoredChunk(chunk=doc_chunk, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9)]

    mock_retriever.retrieve.side_effect = retrieve_side_effect
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(
            chunk=doc_chunk,
            hybrid_score=0.95,
            dense_score=0.9,
            sparse_score=0.9,
            reranker_score=0.95,
        )
    ]

    app.dependency_overrides[get_llm] = lambda: mock_llm
    app.dependency_overrides[get_vector_store] = lambda: mock_store
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_reranker] = lambda: mock_reranker

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(title="Covered Doc", url="https://example.com/covered", snippet="42ms")
        ]
        mock_scrape.return_value = "# Covered Doc\nCovered section empirical metric 42ms."

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            events_received: list[dict[str, str]] = []
            async with client.stream(
                "POST",
                "/api/research/stream",
                json={"topic": "Covered vs Missing", "max_iterations": 1},
            ) as response:
                assert response.status_code == 200
                current_event = "message"
                current_data: list[str] = []
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if current_data:
                            events_received.append({
                                "event": current_event,
                                "data": "\n".join(current_data),
                            })
                            current_event = "message"
                            current_data = []
                        continue
                    if line.startswith("event:"):
                        current_event = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        current_data.append(line.replace("data:", "").strip())
                if current_data:
                    events_received.append({
                        "event": current_event,
                        "data": "\n".join(current_data),
                    })

    synth_tokens = [
        json.loads(e["data"])
        for e in events_received
        if e["event"] == "token" and json.loads(e["data"]).get("node") == "synthesis"
    ]
    replace_events = [t for t in synth_tokens if t.get("replace") is True]
    assert any(
        t["section"] == "1. Covered Section" and "Newly Retrieved Evidence Passages" not in t["token"]
        for t in replace_events
    )
    assert any(
        t["section"] == "2. Missing Evidence Section" and "Insufficient verified evidence" in t["token"]
        for t in replace_events
    )

    done_payload = next(json.loads(e["data"]) for e in events_received if e["event"] == "done")
    assert "Newly Retrieved Evidence Passages" not in done_payload["final_report"]
    assert "Insufficient verified evidence" in done_payload["final_report"]


@pytest.mark.asyncio
async def test_stream_research_preserves_accumulated_queries_and_urls_across_iterations(tmp_path: Path):
    """Verify SSE status events and saved SessionRecord retain search_queries and scraped_urls across iterations."""
    app = create_app()
    store = SessionStore(base_dir=tmp_path)

    planner_resp = """{
      "outline": ["1. Architecture", "2. Benchmarks"],
      "search_queries": ["flashattention3 hopper", "pagedattention kv cache"]
    }"""
    reflect_first = """{
      "has_gaps": true,
      "sections_to_revise": ["2. Benchmarks"],
      "unresolved_gaps": ["Missing PagedAttention RTX metrics"],
      "follow_up_queries": ["pagedattention rtx 4090 benchmark"]
    }"""

    def mock_handler(messages):
        sys_msg = messages[0]["content"] if messages else ""
        if "expert research planner" in sys_msg:
            return planner_resp
        if "iterative revision" in sys_msg:
            return "Revised PagedAttention benchmarks [^chunk_iter1]."
        if "scientific research synthesizer" in sys_msg:
            return "Initial FlashAttention-3 draft [^chunk_iter0]."
        if "critical scientific research auditor" in sys_msg:
            return reflect_first
        return "{}"

    mock_llm = StreamingMockAgentLLM(custom_handler=mock_handler)

    chunk_iter0 = DocumentChunk(
        chunk_id="chunk_iter0",
        source_url="https://arxiv.org/html/2407.08608v2",
        page_title="FlashAttention-3 Paper",
        heading_path="Architecture",
        raw_content="FlashAttention-3 asynchronous warpgroup overlap.",
        embedding_text="FlashAttention-3 asynchronous warpgroup overlap.",
        token_count=8,
        chunk_index=0,
    )
    chunk_iter1 = DocumentChunk(
        chunk_id="chunk_iter1",
        source_url="https://docs.vllm.ai/paged-attention",
        page_title="vLLM PagedAttention",
        heading_path="Benchmarks",
        raw_content="PagedAttention KV cache blocks on RTX 4090.",
        embedding_text="PagedAttention KV cache blocks on RTX 4090.",
        token_count=8,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_iter0, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9),
        ScoredChunk(chunk=chunk_iter1, hybrid_score=0.94, dense_score=0.9, sparse_score=0.9),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=chunk_iter0, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9, reranker_score=0.98),
        ScoredChunk(chunk=chunk_iter1, hybrid_score=0.94, dense_score=0.9, sparse_score=0.9, reranker_score=0.97),
    ]

    app.dependency_overrides[get_llm] = lambda: mock_llm
    app.dependency_overrides[get_vector_store] = lambda: mock_store
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_reranker] = lambda: mock_reranker
    app.dependency_overrides[get_session_store] = lambda: store

    async def fake_search(query: str, max_results: int = 4, relevance_query: str | None = None):
        if "rtx 4090" in query.lower():
            return [
                SearchResult(
                    title="vLLM PagedAttention",
                    url="https://docs.vllm.ai/paged-attention",
                    snippet="PagedAttention KV cache on RTX 4090.",
                )
            ]
        return [
            SearchResult(
                title="FlashAttention-3 Paper",
                url="https://arxiv.org/html/2407.08608v2",
                snippet="FlashAttention-3 Hopper benchmarks.",
            )
        ]

    with patch("agent.nodes.search.web_search", side_effect=fake_search), \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock, return_value="Technical benchmark prose."):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            events_received: list[dict[str, str]] = []
            async with client.stream(
                "POST",
                "/api/research/stream",
                json={"topic": "FlashAttention-3 vs PagedAttention", "max_iterations": 2},
            ) as response:
                assert response.status_code == 200
                current_event = "message"
                current_data: list[str] = []
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if current_data:
                            events_received.append({
                                "event": current_event,
                                "data": "\n".join(current_data),
                            })
                            current_event = "message"
                            current_data = []
                        continue
                    if line.startswith("event:"):
                        current_event = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        current_data.append(line.replace("data:", "").strip())
                if current_data:
                    events_received.append({
                        "event": current_event,
                        "data": "\n".join(current_data),
                    })

    done_payload = next(json.loads(e["data"]) for e in events_received if e["event"] == "done")
    session_id = done_payload["session_id"]

    # Verify final compiler agent_status kept all accumulated queries and URLs
    compiler_status = next(
        json.loads(e["data"])
        for e in events_received
        if e["event"] == "agent_status"
        and json.loads(e["data"]).get("node") == "compiler"
        and json.loads(e["data"]).get("phase") == "completed"
    )
    assert compiler_status["search_queries"] == [
        "flashattention3 hopper",
        "pagedattention kv cache",
        "pagedattention rtx 4090 benchmark",
    ]
    assert set(compiler_status["scraped_urls"]) == {
        "https://arxiv.org/html/2407.08608v2",
        "https://docs.vllm.ai/paged-attention",
    }

    # Verify saved SessionRecord did not lose iter-0 URLs or have search_queries wiped to []
    saved = store.get_session(session_id)
    assert saved is not None
    assert saved.search_queries == [
        "flashattention3 hopper",
        "pagedattention kv cache",
        "pagedattention rtx 4090 benchmark",
    ]
    assert saved.scraped_urls == [
        "https://arxiv.org/html/2407.08608v2",
        "https://docs.vllm.ai/paged-attention",
    ]


def test_apply_state_update_merges_section_contexts():
    from api.routes.research import _apply_state_update

    state_data: dict = {}
    _apply_state_update(
        state_data,
        {"section_contexts": {"1. Intro": [{"chunk_id": "c1", "raw_content": "Iter 0"}]}},
    )
    _apply_state_update(
        state_data,
        {"section_contexts": {"1. Intro": [{"chunk_id": "c2", "raw_content": "Iter 1"}]}},
    )
    assert [c["chunk_id"] for c in state_data["section_contexts"]["1. Intro"]] == ["c2", "c1"]


@pytest.mark.asyncio
async def test_list_models_includes_thinking_level_and_ollama_capabilities(monkeypatch):
    from api.routes.models import list_models_and_providers

    monkeypatch.setenv("THINKING_LEVEL", "low")
    with patch("api.routes.models.fetch_ollama_models", return_value=("online", ["qwen3.5:4b", "qwen2.5:3b"])), \
         patch("api.routes.models.fetch_ollama_model_capabilities", return_value={"qwen3.5:4b": True, "qwen2.5:3b": False}):
        result = await list_models_and_providers()

    assert result["default_thinking_level"] == "low"
    assert result["ollama_thinking_support"] == {"qwen3.5:4b": True, "qwen2.5:3b": False}


def test_apply_request_llm_overrides_forwards_thinking_level():
    from agent.llm import AgentLLM
    from api.routes.research import ResearchRequest, _apply_request_llm_overrides

    base_llm = AgentLLM(model="qwen3.5:4b", provider="ollama", thinking_level="off")
    req = ResearchRequest(topic="test", thinking_level="high")
    overridden = _apply_request_llm_overrides(base_llm, req)

    assert isinstance(overridden, AgentLLM)
    assert overridden.thinking_level == "high"
