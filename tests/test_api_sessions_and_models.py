"""Tests for SessionStore, /api/sessions, /api/models, and node-scoped SSE streaming."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agent.llm import (
    AgentLLM,
    StreamingMockAgentLLM,
    _resolve_anthropic_messages_url,
    _resolve_openai_chat_url,
)
from api.main import create_app
from api.routes.research import (
    ResearchRequest,
    _apply_request_llm_overrides,
    get_llm,
    get_reranker,
    get_retriever,
    get_vector_store,
)
from api.session_store import SessionRecord, SessionStore, get_session_store
from mcp_server.tools.models import SearchResult
from rag.models import DocumentChunk, ScoredChunk


def test_url_resolution_helpers():
    assert _resolve_openai_chat_url("https://api.openai.com/v1") == "https://api.openai.com/v1/chat/completions"
    assert _resolve_openai_chat_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1/chat/completions"
    assert _resolve_openai_chat_url("https://api.example.com") == "https://api.example.com/v1/chat/completions"
    assert _resolve_openai_chat_url("https://generativelanguage.googleapis.com/v1beta/openai") == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert _resolve_anthropic_messages_url("https://api.anthropic.com") == "https://api.anthropic.com/v1/messages"
    assert _resolve_anthropic_messages_url("https://api.anthropic.com/v1") == "https://api.anthropic.com/v1/messages"


def test_session_store_crud_and_validation(tmp_path: Path):
    store = SessionStore(base_dir=tmp_path)
    record = SessionRecord(
        session_id="sess_01",
        topic="Test Photonic Architecture",
        wall_clock_seconds=4.2,
        iterations=1,
        max_iterations=2,
        provider="ollama",
        model="deepsearch-3b:latest",
        outline=["1. Intro"],
        search_queries=["photonic cpu"],
        scraped_urls=["https://example.com"],
        citation_map={"1": {"number": "1", "title": "Ex", "url": "https://example.com", "chunk_id": "c1", "snippet": "text"}},
        final_report="# Test Photonic Architecture\n\nBody [1]",
    )
    store.save_session(record)

    summaries = store.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].session_id == "sess_01"
    assert summaries[0].citation_count == 1

    loaded = store.get_session("sess_01")
    assert loaded is not None
    assert loaded.final_report == record.final_report

    assert store.delete_session("sess_01") is True
    assert store.get_session("sess_01") is None

    with pytest.raises(ValueError):
        store.get_session("../etc/passwd")


def test_apply_request_llm_overrides():
    base = AgentLLM(model="deepsearch-3b:latest", provider="ollama")
    req = ResearchRequest(
        topic="Test",
        provider="openrouter",
        model="openai/gpt-4o-mini",
        api_key="sk-test-secret",
    )
    overridden = _apply_request_llm_overrides(base, req)
    assert isinstance(overridden, AgentLLM)
    assert overridden.provider == "openai"
    assert overridden.base_url == "https://openrouter.ai/api/v1"
    assert overridden.model == "openai/gpt-4o-mini"
    assert overridden.api_key == "sk-test-secret"


@pytest.mark.asyncio
async def test_models_endpoint_with_ollama_mock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODEL_NAME", "deepsearch-3b:latest")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    app = create_app()

    with patch(
        "api.routes.models.fetch_ollama_models",
        new=AsyncMock(return_value=("online", ["deepsearch-3b:latest", "qwen2.5:3b"])),
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/api/models")
            assert resp.status_code == 200
            data = resp.json()
            assert data["ollama_status"] == "online"
            assert "deepsearch-3b:latest" in data["ollama_models"]
            openrouter = next(p for p in data["providers"] if p["id"] == "openrouter")
            assert openrouter["has_env_key"] is True
            # Ensure no actual key value is ever leaked
            assert "sk-or-test" not in json.dumps(data)


@pytest.mark.asyncio
async def test_sessions_endpoints_and_node_scoped_sse(tmp_path: Path):
    app = create_app()
    store = SessionStore(base_dir=tmp_path)

    planner_resp = '{"outline": ["Overview"], "search_queries": ["local rag"]}'
    synth_resp = "Local RAG uses Qdrant [^chunk_1]."
    reflect_resp = '{"has_gaps": false, "sections_to_revise": [], "unresolved_gaps": [], "follow_up_queries": []}'

    def mock_handler(messages):
        sys_msg = messages[0]["content"] if messages else ""
        if "expert research planner" in sys_msg:
            return planner_resp
        if "scientific research synthesizer" in sys_msg:
            return synth_resp
        if "critical scientific research auditor" in sys_msg:
            return reflect_resp
        return "{}"

    doc_chunk = DocumentChunk(
        chunk_id="chunk_1",
        source_url="https://example.org/rag",
        page_title="Local RAG Guide",
        heading_path="Overview",
        raw_content="Qdrant runs dense and sparse vectors locally.",
        embedding_text="Qdrant runs dense and sparse vectors locally.",
        token_count=8,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.9, dense_score=0.9, sparse_score=0.8)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.9, dense_score=0.9, sparse_score=0.8, reranker_score=0.95)
    ]

    app.dependency_overrides[get_llm] = lambda: StreamingMockAgentLLM(custom_handler=mock_handler)
    app.dependency_overrides[get_vector_store] = lambda: mock_store
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_reranker] = lambda: mock_reranker
    app.dependency_overrides[get_session_store] = lambda: store

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(title="RAG", url="https://example.org/rag", snippet="Local RAG")
        ]
        mock_scrape.return_value = "# Local RAG\nQdrant runs locally."

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            events: list[dict[str, str]] = []
            async with client.stream(
                "POST",
                "/api/research/stream",
                json={"topic": "Local RAG", "max_iterations": 1},
            ) as response:
                assert response.status_code == 200
                cur_evt = "message"
                cur_data: list[str] = []
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if cur_data:
                            events.append({"event": cur_evt, "data": "\n".join(cur_data)})
                            cur_evt = "message"
                            cur_data = []
                        continue
                    if line.startswith("event:"):
                        cur_evt = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        cur_data.append(line.replace("data:", "").strip())
                if cur_data:
                    events.append({"event": cur_evt, "data": "\n".join(cur_data)})

            token_payloads = [json.loads(e["data"]) for e in events if e["event"] == "token"]
            assert any(t.get("node") == "planner" for t in token_payloads)
            assert any(t.get("node") == "synthesis" and t.get("section") == "Overview" for t in token_payloads)

            status_payloads = [json.loads(e["data"]) for e in events if e["event"] == "agent_status"]
            assert any(s.get("phase") == "started" and s.get("node") == "synthesis" for s in status_payloads)
            assert any(s.get("phase") == "completed" and s.get("node") == "compiler" for s in status_payloads)

            # Verify session persisted and retrievable via REST
            list_resp = await client.get("/api/sessions")
            assert list_resp.status_code == 200
            sessions = list_resp.json()
            assert len(sessions) == 1
            sid = sessions[0]["session_id"]

            get_resp = await client.get(f"/api/sessions/{sid}")
            assert get_resp.status_code == 200
            assert "[1]" in get_resp.json()["final_report"]

            del_resp = await client.delete(f"/api/sessions/{sid}")
            assert del_resp.status_code == 200
            assert (await client.get(f"/api/sessions/{sid}")).status_code == 404
