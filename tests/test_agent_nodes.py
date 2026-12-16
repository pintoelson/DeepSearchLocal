"""Unit tests for individual LangGraph agent nodes."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.llm import MockAgentLLM, progress_callback_context
from agent.nodes.ingest import ingestion_node
from agent.nodes.planner import planner_node
from agent.nodes.reflect import reflection_node
from agent.nodes.search import search_scrape_node
from agent.nodes.synth import sanitize_synthesized_section, synthesis_loop
from agent.prompts.reflect_prompts import (
    CLOUD_REFLECT_BATCH_CHARS,
    DEFAULT_REFLECT_BATCH_CHARS,
    build_reflect_user_prompt,
    compute_reflect_batch_chars,
)
from agent.prompts.synth_prompts import (
    SYNTH_REVISION_SYSTEM_PROMPT,
    SYNTH_SYSTEM_PROMPT,
    build_synth_revision_user_prompt,
    build_synth_user_prompt,
)
from agent.state import ResearchState
from mcp_server.tools.models import SearchResult
from rag.models import DocumentChunk, ScoredChunk


@pytest.mark.asyncio
async def test_planner_node_success():
    canned_json = """{
      "outline": ["1. Intro", "2. Details"],
      "search_queries": ["query 1", "query 2"]
    }"""
    mock_llm = MockAgentLLM(default_response=canned_json)
    state = ResearchState(research_topic="Quantum Computing")

    result = await planner_node(state, llm=mock_llm)
    assert result["outline"] == ["1. Intro", "2. Details"]
    assert result["search_queries"] == ["query 1", "query 2"]


@pytest.mark.asyncio
async def test_planner_node_error_raises():
    mock_llm = MockAgentLLM(default_response="Corrupted text")
    state = ResearchState(research_topic="Quantum Computing")

    with pytest.raises(ValueError):
        await planner_node(state, llm=mock_llm)


@pytest.mark.asyncio
async def test_search_scrape_node():
    state = ResearchState(
        research_topic="Test Topic",
        search_queries=["test query"],
        scraped_urls={"https://already-scraped.com"},
    )

    mock_search_results = [
        SearchResult(title="Old", url="https://already-scraped.com", snippet="old"),
        SearchResult(title="New Page", url="https://new-source.com", snippet="fresh info"),
    ]

    with patch("agent.nodes.search.web_search", new_callable=AsyncMock) as mock_web_search, \
         patch("agent.nodes.search.fetch_page_markdown", new_callable=AsyncMock) as mock_fetch:
        mock_web_search.return_value = mock_search_results
        mock_fetch.return_value = "# Markdown Article\nUseful content."

        result = await search_scrape_node(state)

        assert "https://new-source.com" in result["scraped_urls"]
        assert result["executed_queries"] == ["test query"]
        assert len(result["raw_documents"]) == 1
        assert result["raw_documents"][0]["url"] == "https://new-source.com"
        assert result["raw_documents"][0]["title"] == "New Page"


@pytest.mark.asyncio
async def test_search_scrape_node_runs_all_planner_queries_round_robin_and_filters_junk():
    """Verify planner queries are not silently truncated at 3, round-robin is used, and off-topic scrapes are rejected."""
    state = ResearchState(
        research_topic="FlashAttention-3 vs PagedAttention RTX 4090",
        search_queries=[
            "FlashAttention-3 architecture",
            "PagedAttention KV cache memory",
            "vLLM PagedAttention consumer GPU",
            "RTX 4090 attention benchmark",
            "FlashAttention-3 H100 vs RTX",
        ],
    )

    async def fake_search(query: str, max_results: int = 4, relevance_query: str | None = None):
        slug = query.lower().replace(" ", "-")[:24]
        return [
            SearchResult(
                title=f"{query} paper",
                url=f"https://example.org/{slug}-1",
                snippet=f"Technical analysis of {query}",
            ),
            SearchResult(
                title="Google Maps",
                url="https://maps.google.de/mapfiles/home3.html",
                snippet="Maps",
            ),
            SearchResult(
                title=f"{query} extra",
                url=f"https://example.org/{slug}-2",
                snippet=f"Benchmarks for {query}",
            ),
        ]

    async def fake_fetch(url: str, max_length: int = 50000, timeout: float = 12.0):
        if "pagedattention-kv-cache" in url:
            return "FlashAttention-3 and PagedAttention KV cache benchmarks on RTX 4090 GPUs. " * 10
        return "Completely unrelated German skincare store content with zero technical terms. " * 12

    with patch("agent.nodes.search.web_search", side_effect=fake_search) as mock_ws, \
         patch("agent.nodes.search.fetch_page_markdown", side_effect=fake_fetch):
        result = await search_scrape_node(state, max_pages_to_scrape=5)

    # All 5 planner queries executed (not sliced to [-3:])
    assert mock_ws.call_count == 5
    assert result["executed_queries"] == state.search_queries
    # Junk URL filtered out, round-robin sampled across all 5 queries, and off-topic scrapes rejected
    # while continuing through backup candidates until max_pages_to_scrape readable docs are collected
    assert "https://maps.google.de/mapfiles/home3.html" not in result["scraped_urls"]
    assert len(result["scraped_urls"]) == 10
    assert len(result["raw_documents"]) == 2
    assert all("pagedattention-kv-cache" in doc["url"] for doc in result["raw_documents"])

    # Iteration 1 with 1 new follow-up query must NOT re-run iteration 0 queries
    state_iter1 = ResearchState(
        research_topic=state.research_topic,
        search_queries=[*state.search_queries, "PagedAttention block size"],
        executed_queries=result["executed_queries"],
        scraped_urls=result["scraped_urls"],
        iteration_count=1,
    )
    with patch("agent.nodes.search.web_search", side_effect=fake_search) as mock_ws_iter1, \
         patch("agent.nodes.search.fetch_page_markdown", return_value="PagedAttention block size 16 tokens."):
        result_iter1 = await search_scrape_node(state_iter1)

    assert mock_ws_iter1.call_count == 1
    assert result_iter1["executed_queries"] == ["PagedAttention block size"]


@pytest.mark.asyncio
async def test_search_scrape_node_rejects_scraped_page_matching_only_generic_word():
    """Verify post-scrape check rejects long off-topic documents matching only one generic term."""
    state = ResearchState(
        research_topic="Compare FlashAttention-3 vs PagedAttention memory bottlenecks on consumer GPUs",
        search_queries=["PagedAttention KV cache RTX 4090"],
    )

    with (
        patch(
            "agent.nodes.search.web_search",
            new_callable=AsyncMock,
            return_value=[
                SearchResult(
                    title="PagedAttention KV cache RTX 4090",
                    url="https://offtopic.example.com/hsm",
                    snippet="PagedAttention KV cache RTX 4090",
                )
            ],
        ),
        patch(
            "agent.nodes.search.fetch_page_markdown",
            new_callable=AsyncMock,
            return_value=("Enterprise security appliance memory overview. " * 20),
        ),
    ):
        result = await search_scrape_node(state)

    assert result["raw_documents"] == []
    assert "https://offtopic.example.com/hsm" in result["scraped_urls"]


def test_ingestion_node():
    state = ResearchState(
        research_topic="Test Topic",
        session_id="test1234",
        raw_documents=[
            {
                "url": "https://test.com",
                "title": "Test Title",
                "content": "# Heading\nParagraph content for chunking.",
            }
        ],
    )

    mock_vector_store = MagicMock()
    mock_vector_store.add_documents.return_value = 1

    result = ingestion_node(state, vector_store=mock_vector_store)

    mock_vector_store.create_session_collection.assert_called_once_with("test1234")
    mock_vector_store.add_documents.assert_called_once()
    assert len(result["evidence_chunks"]) >= 1
    assert result["raw_documents"] == []


@pytest.mark.asyncio
async def test_synthesis_loop():
    mock_llm = MockAgentLLM(default_response="Drafted section content with [^c8a1f29b].")
    mock_retriever = MagicMock()
    mock_reranker = MagicMock()

    doc_chunk = DocumentChunk(
        chunk_id="c8a1f29b",
        source_url="https://source.com",
        page_title="Title",
        heading_path="H1",
        raw_content="Fact content.",
        embedding_text="Fact content.",
        token_count=10,
        chunk_index=0,
    )
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=doc_chunk, hybrid_score=0.9, dense_score=0.9, sparse_score=0.9, reranker_score=0.95)
    ]

    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section One"],
        evidence_chunks=[doc_chunk.model_dump()],
    )

    result = await synthesis_loop(
        state,
        llm=mock_llm,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    assert "1. Section One" in result["sections"]
    assert "Drafted section content with [^c8a1f29b]." in result["sections"]["1. Section One"]


@pytest.mark.asyncio
async def test_reflection_node_detects_gaps():
    reflection_json = """{
      "has_gaps": true,
      "sections_to_revise": ["1. Section One"],
      "unresolved_gaps": ["Missing data on power consumption"],
      "follow_up_queries": ["power consumption benchmark"]
    }"""
    mock_llm = MockAgentLLM(default_response=reflection_json)
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section One"],
        sections={"1. Section One": "Incomplete text."},
        iteration_count=0,
        max_iterations=3,
    )

    result = await reflection_node(state, llm=mock_llm)

    assert result["iteration_count"] == 1
    assert result["sections_to_revise"] == ["1. Section One"]
    assert result["unresolved_gaps"] == ["Missing data on power consumption"]
    assert result["search_queries"] == ["power consumption benchmark"]


@pytest.mark.asyncio
async def test_reflection_node_max_iterations_guardrail():
    mock_llm = MockAgentLLM(default_response="should not be called")
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section One"],
        iteration_count=2,
        max_iterations=2,
    )

    result = await reflection_node(state, llm=mock_llm)

    assert result["iteration_count"] == 2
    assert result["sections_to_revise"] == []
    assert len(mock_llm.call_history) == 0  # LLM call skipped on max iterations reached


@pytest.mark.asyncio
@pytest.mark.parametrize("iteration_count,max_iterations", [(0, 0), (1, 1), (2, 2)])
async def test_reflection_node_skips_llm_when_current_iter_reaches_max_iterations(
    iteration_count: int,
    max_iterations: int,
):
    mock_llm = MockAgentLLM(default_response="should not be called")
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section One"],
        sections={"1. Section One": "Complete text."},
        unresolved_gaps=["Prior gap"],
        iteration_count=iteration_count,
        max_iterations=max_iterations,
    )

    result = await reflection_node(state, llm=mock_llm)

    assert result["iteration_count"] == iteration_count
    assert result["sections_to_revise"] == []
    assert result["search_queries"] == []
    assert result["unresolved_gaps"] == ["Prior gap"]
    assert len(mock_llm.call_history) == 0


@pytest.mark.asyncio
async def test_reflection_node_runs_first_loop_when_max_iterations_is_one():
    reflection_json = """{
      "has_gaps": true,
      "sections_to_revise": ["1. Section One"],
      "unresolved_gaps": ["Missing benchmark data"],
      "follow_up_queries": ["section one benchmark"]
    }"""
    mock_llm = MockAgentLLM(default_response=reflection_json)
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section One"],
        sections={"1. Section One": "Initial text."},
        iteration_count=0,
        max_iterations=1,
    )

    result = await reflection_node(state, llm=mock_llm)

    assert len(mock_llm.call_history) == 1
    assert result["iteration_count"] == 1
    assert result["sections_to_revise"] == ["1. Section One"]
    assert result["search_queries"] == ["section one benchmark"]


def test_build_reflect_user_prompt_no_truncation():
    long_prefix = "A" * 1800
    tail_marker = "TAIL_FACT_MARKER_999"
    draft = f"{long_prefix}\n\n{tail_marker}"

    prompt = build_reflect_user_prompt(
        research_topic="Long Draft Audit",
        outline=["1. Deep Section"],
        sections={"1. Deep Section": draft},
    )

    assert tail_marker in prompt
    assert long_prefix in prompt


@pytest.mark.asyncio
async def test_reflection_node_batches_long_sections_without_truncation():
    sec_a = ("Alpha content. " * 250) + " END_MARKER_A"
    sec_b = ("Beta content. " * 250) + " END_MARKER_B"
    sec_c = ("Gamma content. " * 250) + " END_MARKER_C"

    def custom_handler(messages):
        user_msg = messages[1]["content"]
        if "1. Sec A" in user_msg:
            return """{
              "has_gaps": true,
              "sections_to_revise": ["1. Sec A"],
              "unresolved_gaps": ["Gap A"],
              "follow_up_queries": ["shared query", "query A"]
            }"""
        return """{
          "has_gaps": true,
          "sections_to_revise": ["3. Sec C"],
          "unresolved_gaps": ["Gap C"],
          "follow_up_queries": ["shared query", "query C"]
        }"""

    mock_llm = MockAgentLLM(custom_handler=custom_handler)
    state = ResearchState(
        research_topic="Batched Audit",
        outline=["1. Sec A", "2. Sec B", "3. Sec C"],
        sections={
            "1. Sec A": sec_a,
            "2. Sec B": sec_b,
            "3. Sec C": sec_c,
        },
        iteration_count=0,
        max_iterations=3,
    )

    result = await reflection_node(state, llm=mock_llm)

    assert len(mock_llm.call_history) == 2
    combined_prompts = "\n".join(call[1]["content"] for call in mock_llm.call_history)
    assert "END_MARKER_A" in combined_prompts
    assert "END_MARKER_B" in combined_prompts
    assert "END_MARKER_C" in combined_prompts
    assert result["sections_to_revise"] == ["1. Sec A", "3. Sec C"]
    assert result["unresolved_gaps"] == ["Gap A", "Gap C"]
    assert result["search_queries"] == ["shared query", "query A", "query C"]

    # Cloud provider with larger batch threshold fits all 3 sections in a single call
    cloud_llm = MockAgentLLM(custom_handler=custom_handler)
    cloud_llm.provider = "openai"  # type: ignore[attr-defined]
    await reflection_node(state, llm=cloud_llm)
    assert len(cloud_llm.call_history) == 1

    # Local Ollama model with a 32k context window also fits all 3 sections in a single call
    large_ollama_llm = MockAgentLLM(custom_handler=custom_handler)
    large_ollama_llm.provider = "ollama"  # type: ignore[attr-defined]
    large_ollama_llm.get_context_length = AsyncMock(return_value=32768)  # type: ignore[method-assign]
    await reflection_node(state, llm=large_ollama_llm)
    assert len(large_ollama_llm.call_history) == 1


def test_compute_reflect_batch_chars_scales_with_ollama_context_length():
    assert compute_reflect_batch_chars(None, "ollama") == DEFAULT_REFLECT_BATCH_CHARS
    assert compute_reflect_batch_chars(4096, "ollama") >= DEFAULT_REFLECT_BATCH_CHARS
    assert compute_reflect_batch_chars(8192, "ollama") > DEFAULT_REFLECT_BATCH_CHARS
    assert compute_reflect_batch_chars(32768, "ollama") == CLOUD_REFLECT_BATCH_CHARS
    assert compute_reflect_batch_chars(4096, "openai") == CLOUD_REFLECT_BATCH_CHARS


def test_synth_prompts_remove_example_chunk_id_and_use_xml_delimiters():
    assert "c8a1f29b" not in SYNTH_SYSTEM_PROMPT
    assert "c8a1f29b" not in SYNTH_REVISION_SYSTEM_PROMPT

    chunks = [
        {
            "chunk_id": "abc123def456",
            "page_title": "FlashAttention-3",
            "heading_path": "Benchmarks",
            "source_url": "https://arxiv.org/html/2407.08608v2",
            "raw_content": "FlashAttention-3 achieves 740 TFLOPs/s on H100.",
        }
    ]
    user_prompt = build_synth_user_prompt(
        section_title="1. Benchmarks",
        research_topic="FlashAttention-3 vs PagedAttention",
        outline=["1. Benchmarks"],
        evidence_chunks=chunks,
        uncovered_terms=["PagedAttention"],
    )
    assert "c8a1f29b" not in user_prompt
    assert "### Evidence Passages" in user_prompt
    assert "[Chunk c1]:" in user_prompt
    assert "Allowed Citation Tags" in user_prompt
    assert "[^c1]" in user_prompt
    assert "### Evidence Coverage Warning" in user_prompt
    assert "PagedAttention" in user_prompt
    assert "[^information_gaps]" not in user_prompt

    rev_prompt = build_synth_revision_user_prompt(
        section_title="1. Benchmarks",
        research_topic="FlashAttention-3 vs PagedAttention",
        current_draft="Initial prose.",
        unresolved_gaps=["Missing PagedAttention numbers"],
        new_evidence_chunks=chunks,
        uncovered_terms=["PagedAttention"],
    )
    assert "c8a1f29b" not in rev_prompt
    assert "### Current Draft" in rev_prompt
    assert "### Evidence Passages" in rev_prompt
    assert "### Evidence Coverage Warning" in rev_prompt
    assert "[^information_gaps]" not in rev_prompt


def test_sanitize_synthesized_section_strips_leaked_prompt_blocks():
    leaked = (
        "FlashAttention-3 reaches 740 TFLOPs/s on H100 [^47a0f453ae05].\n\n"
        "Newly Retrieved Evidence Passages:\n"
        "[Chunk 47a0f453ae05] Title: FlashAttention-3 | Source: https://arxiv.org/html/2407.08608v2\n"
        "Raw chunk text echoed verbatim.\n\n"
        "[Chunk c8a1f29b] Title: Example\n"
        "More leaked text.\n\n"
        "<evidence_coverage_warning>\nShould not appear\n</evidence_coverage_warning>\n\n"
        "### 1.1 Follow-up Heading\n\n"
        "Valid continuation after heading."
    )
    cleaned = sanitize_synthesized_section(leaked)
    assert "Newly Retrieved Evidence Passages" not in cleaned
    assert "[Chunk 47a0f453ae05]" not in cleaned
    assert "[Chunk c8a1f29b]" not in cleaned
    assert "<evidence_coverage_warning>" not in cleaned
    assert "FlashAttention-3 reaches 740 TFLOPs/s on H100 [^47a0f453ae05]." in cleaned
    assert "### 1.1 Follow-up Heading\n\nValid continuation after heading." in cleaned


@pytest.mark.asyncio
async def test_synthesis_loop_reranker_threshold_uncovered_terms_and_revision_preservation():
    fa3_chunk = DocumentChunk(
        chunk_id="fa3_chunk_1",
        source_url="https://arxiv.org/html/2407.08608v2",
        page_title="FlashAttention-3 Paper",
        heading_path="Results",
        raw_content="FlashAttention-3 achieves 1.5-2.0x speedup on H100 GPUs.",
        embedding_text="FlashAttention-3 achieves 1.5-2.0x speedup on H100 GPUs.",
        token_count=12,
        chunk_index=0,
    )
    irrelevant_chunk = DocumentChunk(
        chunk_id="junk_chunk_1",
        source_url="https://example.com/skincare",
        page_title="Skincare",
        heading_path="Products",
        raw_content="Moisturizer for dry skin.",
        embedding_text="Moisturizer for dry skin.",
        token_count=6,
        chunk_index=0,
    )

    mock_retriever = MagicMock()

    def retrieve_side_effect(session_id: str, query: str, top_k: int = 15):
        if "RTX" in query:
            # Returns only a low-scoring irrelevant chunk
            return [ScoredChunk(chunk=irrelevant_chunk, rrf_score=0.2)]
        return [ScoredChunk(chunk=fa3_chunk, rrf_score=0.9)]

    mock_retriever.retrieve.side_effect = retrieve_side_effect

    mock_reranker = MagicMock()

    def rerank_side_effect(query: str, candidates: list[ScoredChunk], top_n: int = 4):
        if "RTX" in query:
            return [ScoredChunk(chunk=irrelevant_chunk, rrf_score=0.2, reranker_score=0.03)]
        return [ScoredChunk(chunk=fa3_chunk, rrf_score=0.9, reranker_score=0.88)]

    mock_reranker.rerank.side_effect = rerank_side_effect

    mock_llm = MockAgentLLM(
        default_response=(
            "FlashAttention-3 achieves 1.5-2.0x on H100 [^fa3_chunk_1].\n\n"
            "Verified Evidence Passages:\n"
            "[Chunk fa3_chunk_1]: leaked block"
        )
    )

    progress_events: list[dict] = []

    async def capture_progress(payload: dict):
        progress_events.append(payload)

    state = ResearchState(
        research_topic="Compare FlashAttention-3 vs PagedAttention on consumer GPUs",
        outline=[
            "1. Architectural Comparison of FlashAttention-3 and PagedAttention",
            "2. Benchmarks on NVIDIA RTX Series Cards",
        ],
        evidence_chunks=[fa3_chunk.model_dump()],
        max_iterations=2,
    )

    with progress_callback_context(capture_progress):
        result = await synthesis_loop(
            state,
            llm=mock_llm,
            retriever=mock_retriever,
            reranker=mock_reranker,
        )

    # Only section 1 invoked the LLM; section 2 had 0 chunks >= 0.15 so LLM was skipped
    assert len(mock_llm.call_history) == 1
    user_prompt = mock_llm.call_history[0][1]["content"]
    assert "### Evidence Coverage Warning" in user_prompt
    assert "PagedAttention" in user_prompt

    # Section 1 had leaked prompt stripped and emitted section_sync
    sec1 = result["sections"]["1. Architectural Comparison of FlashAttention-3 and PagedAttention"]
    assert "Verified Evidence Passages" not in sec1
    assert "FlashAttention-3 achieves 1.5-2.0x on H100 [^fa3_chunk_1]." == sec1

    # Section 2 got deterministic insufficient-evidence fallback and emitted section_sync
    sec2 = result["sections"]["2. Benchmarks on NVIDIA RTX Series Cards"]
    assert "Insufficient verified evidence" in sec2

    sync_events = [e for e in progress_events if e.get("phase") == "section_sync"]
    assert len(sync_events) == 2

    # During revision, 0 passing chunks must preserve prior valid draft for section 1
    rev_state = ResearchState(
        research_topic=state.research_topic,
        outline=state.outline,
        sections=result["sections"],
        sections_to_revise=["1. Architectural Comparison of FlashAttention-3 and PagedAttention"],
        iteration_count=1,
        max_iterations=2,
    )
    mock_retriever.retrieve.side_effect = lambda session_id, query, top_k=15: []
    rev_result = await synthesis_loop(
        rev_state,
        llm=mock_llm,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )
    assert len(mock_llm.call_history) == 1  # No extra LLM call on revision with 0 chunks
    assert rev_result["sections"]["1. Architectural Comparison of FlashAttention-3 and PagedAttention"] == sec1


@pytest.mark.asyncio
async def test_synthesis_loop_revision_merges_section_contexts():
    chunk_iter0 = DocumentChunk(
        chunk_id="iter0_c1",
        source_url="https://example.com/0",
        page_title="Iter 0",
        heading_path="H1",
        raw_content="Baseline architecture details.",
        embedding_text="Baseline architecture details.",
        token_count=6,
        chunk_index=0,
    )
    chunk_iter1 = DocumentChunk(
        chunk_id="iter1_c2",
        source_url="https://example.com/1",
        page_title="Iter 1",
        heading_path="H2",
        raw_content="Updated throughput benchmark.",
        embedding_text="Updated throughput benchmark.",
        token_count=6,
        chunk_index=0,
    )

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        ScoredChunk(chunk=chunk_iter1, hybrid_score=0.92, dense_score=0.9, sparse_score=0.9)
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        ScoredChunk(chunk=chunk_iter1, hybrid_score=0.92, dense_score=0.9, sparse_score=0.9, reranker_score=0.95)
    ]
    mock_llm = MockAgentLLM(
        default_response="Baseline details [^iter0_c1] and updated throughput [^iter1_c2]."
    )

    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Architecture", "2. Unrevised"],
        sections={"1. Architecture": "Baseline details [^iter0_c1].", "2. Unrevised": "Other [^other]."},
        section_contexts={
            "1. Architecture": [chunk_iter0.model_dump()],
            "2. Unrevised": [{"chunk_id": "other", "raw_content": "Other content"}],
        },
        evidence_chunks=[chunk_iter0.model_dump()],
        sections_to_revise=["1. Architecture"],
        iteration_count=1,
        max_iterations=2,
    )

    result = await synthesis_loop(
        state,
        llm=mock_llm,
        retriever=mock_retriever,
        reranker=mock_reranker,
    )

    arch_ids = [c["chunk_id"] for c in result["section_contexts"]["1. Architecture"]]
    assert arch_ids == ["iter1_c2", "iter0_c1"]
    assert [c["chunk_id"] for c in result["section_contexts"]["2. Unrevised"]] == ["other"]


@pytest.mark.asyncio
async def test_search_scrape_node_continues_past_failed_scrapes_until_target_met():
    """Verify 403/failed scrapes do not waste slots when backup candidates exist."""
    state = ResearchState(
        research_topic="BitNet b1.58 ternary quantization",
        search_queries=["BitNet b1.58 architecture"],
    )
    search_results = [
        SearchResult(title="Blocked 1", url="https://paywall.example/1", snippet="BitNet b1.58"),
        SearchResult(title="Blocked 2", url="https://paywall.example/2", snippet="BitNet b1.58"),
        SearchResult(title="Good 1", url="https://arxiv.org/html/bitnet1", snippet="BitNet b1.58"),
        SearchResult(title="Good 2", url="https://arxiv.org/html/bitnet2", snippet="BitNet b1.58"),
    ]

    async def fake_fetch(url: str, max_length: int = 50000, timeout: float = 12.0):
        if "paywall.example" in url:
            return "[Error: 403 Forbidden]"
        return "BitNet b1.58 uses ternary weights {-1, 0, +1} for efficient inference. " * 8

    with (
        patch("agent.nodes.search.web_search", new_callable=AsyncMock, return_value=search_results),
        patch("agent.nodes.search.fetch_page_markdown", side_effect=fake_fetch),
    ):
        result = await search_scrape_node(state, max_pages_to_scrape=2)

    assert len(result["raw_documents"]) == 2
    assert {d["url"] for d in result["raw_documents"]} == {
        "https://arxiv.org/html/bitnet1",
        "https://arxiv.org/html/bitnet2",
    }


@pytest.mark.asyncio
async def test_reflection_node_filters_off_topic_follow_up_queries():
    """Verify leaked unrelated queries (e.g., i9-13900K) are dropped while on-topic ones remain."""
    reflection_json = """{
      "has_gaps": true,
      "sections_to_revise": ["2. Ternary Quantization"],
      "unresolved_gaps": ["Missing BitNet 2B4T perplexity numbers"],
      "follow_up_queries": [
        "Intel Core i9-13900K power consumption AVX-512 watts",
        "BitNet b1.58 2B4T perplexity benchmarks"
      ]
    }"""
    mock_llm = MockAgentLLM(default_response=reflection_json)
    state = ResearchState(
        research_topic="Current state and breakthroughs in 1-bit LLM architectures (BitNet b1.58)",
        outline=["1. Introduction", "2. Ternary Quantization"],
        sections={"2. Ternary Quantization": "Draft text."},
        iteration_count=0,
        max_iterations=2,
    )

    result = await reflection_node(state, llm=mock_llm)
    assert result["search_queries"] == ["BitNet b1.58 2B4T perplexity benchmarks"]


@pytest.mark.asyncio
async def test_synthesis_loop_remaps_short_aliases_and_preserves_unknown_tags():
    chunk = DocumentChunk(
        chunk_id="ec3e025dc7c46",
        source_url="https://example.org/qlora",
        page_title="QLoRA Paper",
        heading_path="Memory",
        raw_content="QLoRA uses 4-bit NormalFloat quantization.",
        embedding_text="QLoRA uses 4-bit NormalFloat quantization.",
        token_count=8,
        chunk_index=0,
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [ScoredChunk(chunk=chunk, rrf_score=0.9)]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [ScoredChunk(chunk=chunk, rrf_score=0.9, reranker_score=0.9)]

    mock_llm = MockAgentLLM(
        default_response="QLoRA uses 4-bit NF4 [^c1] and something [^hallucinated]."
    )
    state = ResearchState(
        research_topic="QLoRA",
        outline=["1. Memory"],
        evidence_chunks=[chunk.model_dump()],
        max_iterations=2,
    )
    result = await synthesis_loop(state, llm=mock_llm, retriever=mock_retriever, reranker=mock_reranker)
    prompt = mock_llm.call_history[0][1]["content"]
    assert "[Chunk c1]:" in prompt
    assert "ec3e025dc7c46" not in prompt
    assert result["sections"]["1. Memory"] == "QLoRA uses 4-bit NF4 [^ec3e025dc7c46] and something [^hallucinated]."


@pytest.mark.asyncio
async def test_reflection_node_retries_once_on_truncated_json():
    responses = iter([
        '{"has_gaps": true, "sections_to_revise": ["1. Intro"',
        '{"has_gaps": true, "sections_to_revise": ["1. Intro"], "unresolved_gaps": ["Missing metric"], "follow_up_queries": ["BitNet latency"]}',
    ])
    calls: list[dict] = []

    def handler(messages):
        calls.append({"messages": messages})
        return next(responses)

    mock_llm = MockAgentLLM(custom_handler=handler)
    state = ResearchState(
        research_topic="BitNet b1.58",
        outline=["1. Intro"],
        sections={"1. Intro": "Draft text."},
        iteration_count=0,
        max_iterations=2,
    )
    result = await reflection_node(state, llm=mock_llm)
    assert len(calls) == 2
    assert result["sections_to_revise"] == ["1. Intro"]
    assert result["search_queries"] == ["BitNet latency"]
