"""End-to-end integration tests for LangGraph cyclic deep research state machine."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.graph import build_research_graph
from agent.llm import MockAgentLLM
from agent.state import ResearchState
from mcp_server.tools.models import SearchResult
from rag.models import DocumentChunk, ScoredChunk


@pytest.mark.asyncio
async def test_graph_e2e_single_iteration_pass():
    """Verify single-pass graph execution when reflection finds no gaps."""

    planner_resp = """{
      "outline": ["1. Executive Summary", "2. Technical Analysis"],
      "search_queries": ["test topic query"]
    }"""

    synth_resp = "This is a detailed analysis citing chunk [^test_chunk_1]."

    reflect_resp = """{
      "has_gaps": false,
      "sections_to_revise": [],
      "unresolved_gaps": [],
      "follow_up_queries": []
    }"""

    def mock_llm_handler(messages):
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        elif "scientific research synthesizer" in system_content:
            return synth_resp
        elif "critical scientific research auditor" in system_content:
            return reflect_resp
        return "{}"

    mock_llm = MockAgentLLM(custom_handler=mock_llm_handler)

    doc_chunk = DocumentChunk(
        chunk_id="test_chunk_1",
        source_url="https://example.com/test",
        page_title="Example Test Page",
        heading_path="Overview",
        raw_content="Empirical verification content for testing.",
        embedding_text="Empirical verification content for testing.",
        token_count=15,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.95, dense_score=0.9, sparse_score=0.9, reranker_score=0.98)
    ]

    mock_search_results = [
        SearchResult(title="Example", url="https://example.com/test", snippet="snippet")
    ]

    graph = build_research_graph(
        llm=mock_llm,
        vector_store=mock_store,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = mock_search_results
        mock_scrape.return_value = "# Example Title\nArticle body."

        initial_state = ResearchState(
            research_topic="Autonomous Agent Design",
            retain_collection=True,
        )

        final_state = await graph.ainvoke(initial_state)

        assert final_state["final_report"] is not None
        assert "# Autonomous Agent Design" in final_state["final_report"]
        assert "## 1. Executive Summary" in final_state["final_report"]
        assert "[1]" in final_state["final_report"]
        assert "## References" in final_state["final_report"]
        assert "[1] **Example Test Page** - [https://example.com/test](https://example.com/test)" in final_state["final_report"]
        assert final_state["iteration_count"] == 1


@pytest.mark.asyncio
async def test_graph_e2e_cyclic_self_correction():
    """Verify cyclic flow where reflection triggers a revision loop back to search."""

    planner_resp = """{
      "outline": ["1. Core Findings"],
      "search_queries": ["initial query"]
    }"""

    synth_initial = "Preliminary findings without enough data [^chunk_a]."
    synth_revised = "Enriched findings with complete data [^chunk_a] and [^chunk_b]."

    reflect_first_pass = """{
      "has_gaps": true,
      "sections_to_revise": ["1. Core Findings"],
      "unresolved_gaps": ["Need benchmark metrics"],
      "follow_up_queries": ["benchmark metrics query"]
    }"""

    reflect_second_pass = """{
      "has_gaps": false,
      "sections_to_revise": [],
      "unresolved_gaps": [],
      "follow_up_queries": []
    }"""

    call_counts = {"reflect": 0, "synth": 0}

    def mock_llm_handler(messages):
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        elif "scientific research synthesizer" in system_content:
            call_counts["synth"] += 1
            if call_counts["synth"] == 1:
                return synth_initial
            return synth_revised
        elif "critical scientific research auditor" in system_content:
            call_counts["reflect"] += 1
            if call_counts["reflect"] == 1:
                return reflect_first_pass
            return reflect_second_pass
        return "{}"

    mock_llm = MockAgentLLM(custom_handler=mock_llm_handler)

    chunk_a = DocumentChunk(
        chunk_id="chunk_a",
        source_url="https://source-a.com",
        page_title="Source A",
        heading_path="H1",
        raw_content="Content A",
        embedding_text="Content A",
        token_count=10,
        chunk_index=0,
    )
    chunk_b = DocumentChunk(
        chunk_id="chunk_b",
        source_url="https://source-b.com",
        page_title="Source B",
        heading_path="H2",
        raw_content="Content B",
        embedding_text="Content B",
        token_count=10,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9),
        ScoredChunk(chunk=chunk_b, hybrid_score=0.85, dense_score=0.85, sparse_score=0.85),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9, reranker_score=0.95),
        ScoredChunk(chunk=chunk_b, hybrid_score=0.85, dense_score=0.85, sparse_score=0.85, reranker_score=0.90),
    ]

    graph = build_research_graph(
        llm=mock_llm,
        vector_store=mock_store,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(title="Source", url="https://source.com", snippet="info")
        ]
        mock_scrape.return_value = "# Source\nText."

        initial_state = ResearchState(
            research_topic="Cyclic Agent Benchmark",
            max_iterations=3,
            retain_collection=True,
        )

        final_state = await graph.ainvoke(initial_state)

        # Reflection ran twice
        assert call_counts["reflect"] == 2
        # Synthesis ran at least twice (initial + revision)
        assert call_counts["synth"] >= 2
        # Final report contains both normalized citations
        assert "[1]" in final_state["final_report"]
        assert "[2]" in final_state["final_report"]
        assert "Source A" in final_state["final_report"]
        assert "Source B" in final_state["final_report"]
        assert final_state["iteration_count"] == 2


@pytest.mark.asyncio
async def test_graph_e2e_revision_preserves_prior_section_contexts():
    """Verify LangGraph revision merges new chunks with prior iteration chunks in section_contexts."""
    planner_resp = '{"outline": ["1. Core Findings"], "search_queries": ["initial query"]}'
    reflect_pass1 = (
        '{"has_gaps": true, "sections_to_revise": ["1. Core Findings"], '
        '"unresolved_gaps": ["Need new metric"], "follow_up_queries": ["followup query"]}'
    )
    reflect_pass2 = (
        '{"has_gaps": false, "sections_to_revise": [], '
        '"unresolved_gaps": [], "follow_up_queries": []}'
    )

    counts = {"reflect": 0, "synth": 0, "rerank": 0}

    def mock_llm_handler(messages):
        system = messages[0]["content"] if messages else ""
        if "expert research planner" in system:
            return planner_resp
        if "scientific research synthesizer" in system:
            counts["synth"] += 1
            return (
                "Initial claim [^chunk_iter0]."
                if counts["synth"] == 1
                else "Initial claim [^chunk_iter0] and new metric [^chunk_iter1]."
            )
        if "critical scientific research auditor" in system:
            counts["reflect"] += 1
            return reflect_pass1 if counts["reflect"] == 1 else reflect_pass2
        return "{}"

    chunk_iter0 = DocumentChunk(
        chunk_id="chunk_iter0",
        source_url="https://source-0.com",
        page_title="Source 0",
        heading_path="H1",
        raw_content="Iteration 0 evidence.",
        embedding_text="Iteration 0 evidence.",
        token_count=8,
        chunk_index=0,
    )
    chunk_iter1 = DocumentChunk(
        chunk_id="chunk_iter1",
        source_url="https://source-1.com",
        page_title="Source 1",
        heading_path="H1",
        raw_content="Iteration 1 evidence.",
        embedding_text="Iteration 1 evidence.",
        token_count=8,
        chunk_index=0,
    )

    def rerank_side_effect(query: str, candidates: list[ScoredChunk], top_n: int = 4):
        counts["rerank"] += 1
        target = chunk_iter0 if counts["rerank"] == 1 else chunk_iter1
        return [ScoredChunk(chunk=target, hybrid_score=0.95, dense_score=0.95, sparse_score=0.95, reranker_score=0.98)]

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_iter0, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = rerank_side_effect

    graph = build_research_graph(
        llm=MockAgentLLM(custom_handler=mock_llm_handler),
        vector_store=mock_store,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [SearchResult(title="Source", url="https://source.com", snippet="info")]
        mock_scrape.return_value = "# Source\nText."

        final_state = await graph.ainvoke(
            ResearchState(research_topic="Cyclic Context Merge", max_iterations=2, retain_collection=True)
        )

    sec_ctx_ids = [c["chunk_id"] for c in final_state["section_contexts"]["1. Core Findings"]]
    assert sec_ctx_ids == ["chunk_iter1", "chunk_iter0"]


@pytest.mark.asyncio
async def test_graph_e2e_skips_final_reflection_at_max_iterations():
    """Verify max_iterations=1 executes 1 reflection+revision loop and skips wasted final reflection call."""

    planner_resp = """{
      "outline": ["1. Core Findings"],
      "search_queries": ["initial query"]
    }"""

    reflect_first_pass = """{
      "has_gaps": true,
      "sections_to_revise": ["1. Core Findings"],
      "unresolved_gaps": ["Need benchmark metrics"],
      "follow_up_queries": ["benchmark metrics query"]
    }"""

    call_counts = {"reflect": 0, "synth": 0}

    def mock_llm_handler(messages):
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        elif "scientific research synthesizer" in system_content:
            call_counts["synth"] += 1
            return (
                "Initial findings [^chunk_a]."
                if call_counts["synth"] == 1
                else "Revised findings with benchmarks [^chunk_a]."
            )
        elif "critical scientific research auditor" in system_content:
            call_counts["reflect"] += 1
            return reflect_first_pass
        return "{}"

    mock_llm = MockAgentLLM(custom_handler=mock_llm_handler)

    chunk_a = DocumentChunk(
        chunk_id="chunk_a",
        source_url="https://source-a.com",
        page_title="Source A",
        heading_path="H1",
        raw_content="Content A",
        embedding_text="Content A",
        token_count=10,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9, reranker_score=0.95),
    ]

    graph = build_research_graph(
        llm=mock_llm,
        vector_store=mock_store,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(title="Source", url="https://source.com", snippet="info")
        ]
        mock_scrape.return_value = "# Source\nText."

        initial_state = ResearchState(
            research_topic="Reflection Early Stop Benchmark",
            max_iterations=1,
            retain_collection=True,
        )

        final_state = await graph.ainvoke(initial_state)

        assert call_counts["reflect"] == 1
        assert call_counts["synth"] == 2
        assert final_state["iteration_count"] == 1
        assert "Revised findings with benchmarks [1]." in final_state["final_report"]


@pytest.mark.asyncio
async def test_graph_e2e_zero_max_iterations_single_pass():
    """Verify max_iterations=0 runs a pure single pass without invoking reflection LLM."""
    planner_resp = """{
      "outline": ["1. Core Findings"],
      "search_queries": ["initial query"]
    }"""

    call_counts = {"reflect": 0, "synth": 0}

    def mock_llm_handler(messages):
        system_content = messages[0]["content"] if messages else ""
        if "expert research planner" in system_content:
            return planner_resp
        elif "scientific research synthesizer" in system_content:
            call_counts["synth"] += 1
            return "Single-pass findings [^chunk_a]."
        elif "critical scientific research auditor" in system_content:
            call_counts["reflect"] += 1
            return "{}"
        return "{}"

    mock_llm = MockAgentLLM(custom_handler=mock_llm_handler)

    chunk_a = DocumentChunk(
        chunk_id="chunk_a",
        source_url="https://source-a.com",
        page_title="Source A",
        heading_path="H1",
        raw_content="Content A",
        embedding_text="Content A",
        token_count=10,
        chunk_index=0,
    )

    mock_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=chunk_a, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9, reranker_score=0.95),
    ]

    graph = build_research_graph(
        llm=mock_llm,
        vector_store=mock_store,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_scrape:
        mock_search.return_value = [
            SearchResult(title="Source", url="https://source.com", snippet="info")
        ]
        mock_scrape.return_value = "# Source\nText."

        initial_state = ResearchState(
            research_topic="Zero Reflection Single Pass",
            max_iterations=0,
            retain_collection=True,
        )

        final_state = await graph.ainvoke(initial_state)

        assert call_counts["reflect"] == 0
        assert call_counts["synth"] == 1
        assert final_state["iteration_count"] == 0
        assert "Single-pass findings [1]." in final_state["final_report"]
