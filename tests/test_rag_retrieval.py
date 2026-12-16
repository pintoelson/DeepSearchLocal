"""Unit tests for rag.hybrid_retriever (HybridRetriever with server-side RRF)."""

import pytest

from rag.chunking import RecursiveMarkdownChunker
from rag.hybrid_retriever import HybridRetriever
from rag.vector_store import EphemeralVectorStore


@pytest.fixture
def hybrid_setup():
    """Set up an in-memory vector store with indexed documents and a retriever."""
    store = EphemeralVectorStore(use_memory=True)
    retriever = HybridRetriever(vector_store=store, rrf_k=60)
    session_id = "test_retrieval_sess"

    doc1 = """# RTX 3050 Laptop GPU Specifications
The NVIDIA GeForce RTX 3050 Laptop GPU features 6144 MiB of GDDR6 VRAM.
It operates on an Ampere GA107 architecture with 2048 CUDA cores and 64 Tensor cores.
"""
    doc2 = """# Small Language Models (SLMs)
A 3B parameter model like Qwen2.5-3B-Instruct quantized to 4-bit requires ~2.0 GB VRAM.
The 4096-token KV cache occupies approximately 1.0 GB of VRAM.
"""
    doc3 = """# Sourdough Bread Baking
Sourdough bread is made by the fermentation of dough using wild lactobacillaceae and yeast.
Lactic acid produced by lactobacilli gives it a sour taste.
"""
    chunker = RecursiveMarkdownChunker()
    chunks1 = chunker.chunk_document(doc1, "https://example.com/gpu", "GPU Specs")
    chunks2 = chunker.chunk_document(doc2, "https://example.com/slm", "SLM Specs")
    chunks3 = chunker.chunk_document(doc3, "https://example.com/bread", "Bread Baking")

    store.add_documents(session_id, chunks1 + chunks2 + chunks3)

    yield session_id, retriever, store

    # Teardown
    store.delete_session_collection(session_id)


def test_hybrid_retrieval_finds_relevant_chunks(hybrid_setup):
    """Verify hybrid retrieval ranks relevant technical chunks at the top."""
    session_id, retriever, _ = hybrid_setup

    query = "How much VRAM does the RTX 3050 have for running SLMs?"
    results = retriever.retrieve(session_id=session_id, query=query, top_k=5)

    assert len(results) > 0
    # Top result should mention RTX 3050 or VRAM
    top_content = results[0].chunk.raw_content
    assert "RTX 3050" in top_content or "VRAM" in top_content
    assert results[0].rrf_score > 0.0

    # Verify sourdough bread is ranked lowest or not in top matches
    assert "Sourdough" not in results[0].chunk.raw_content


def test_hybrid_retrieval_exact_keyword_match(hybrid_setup):
    """Verify BM25 sparse component boosts exact identifier matches."""
    session_id, retriever, _ = hybrid_setup

    query = "GA107 Ampere CUDA cores"
    results = retriever.retrieve(session_id=session_id, query=query, top_k=2)

    assert len(results) > 0
    assert "GA107" in results[0].chunk.raw_content


def test_hybrid_retrieval_empty_query(hybrid_setup):
    """Verify empty query returns empty list gracefully."""
    session_id, retriever, _ = hybrid_setup
    assert retriever.retrieve(session_id, "") == []
    assert retriever.retrieve(session_id, "   ") == []


def test_hybrid_retrieval_nonexistent_session(hybrid_setup):
    """Verify querying non-existent session returns empty list gracefully."""
    _, retriever, _ = hybrid_setup
    results = retriever.retrieve(session_id="nonexistent_id", query="test")
    assert results == []


def test_hybrid_retriever_invalid_rrf_k_raises(hybrid_setup):
    """Verify non-positive rrf_k is rejected upfront."""
    _, _, store = hybrid_setup
    with pytest.raises(ValueError, match="rrf_k must be >= 1"):
        HybridRetriever(vector_store=store, rrf_k=0)


def test_hybrid_retriever_custom_rrf_k_uses_rrf_query(hybrid_setup):
    """Verify custom rrf_k != 60 passes parameterized RRF smoothing to Qdrant."""
    session_id, retriever_default, store = hybrid_setup
    retriever_k10 = HybridRetriever(vector_store=store, rrf_k=10)

    res_default = retriever_default.retrieve(session_id=session_id, query="RTX 3050 VRAM", top_k=3)
    res_k10 = retriever_k10.retrieve(session_id=session_id, query="RTX 3050 VRAM", top_k=3)

    assert len(res_default) > 0
    assert len(res_k10) > 0
    assert res_k10[0].rrf_score > res_default[0].rrf_score


def test_hybrid_retriever_always_uses_rrf_query_when_remote(monkeypatch):
    """Verify RrfQuery is used uniformly even when use_memory=False and rrf_k=60."""
    from unittest.mock import MagicMock
    from qdrant_client import models

    mock_store = MagicMock()
    mock_store.use_memory = False
    mock_store._resolve_collection_name.return_value = "session_123"
    mock_store.embedding_pipeline.embed_query_dense.return_value = [0.1] * 384
    mock_store.embedding_pipeline.embed_query_sparse.return_value = {
        "indices": [1, 2],
        "values": [0.5, 0.5],
    }
    mock_store.client.query_points.return_value = MagicMock(points=[])

    retriever = HybridRetriever(vector_store=mock_store, rrf_k=60)
    retriever.retrieve(session_id="123", query="test query", top_k=5)

    call_kwargs = mock_store.client.query_points.call_args.kwargs
    assert isinstance(call_kwargs["query"], models.RrfQuery)
    assert call_kwargs["query"].rrf.k == 60
