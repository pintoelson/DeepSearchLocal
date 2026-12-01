"""Unit and integration tests for Ragas adapters, RagasEvaluator, dataset schema, and agent harness."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.state import ResearchState
from api.session_store import SessionRecord, SessionStore
from eval.agent_harness import _build_section_records, parse_target_spec
from eval.ragas_adapters import FastEmbedRagasEmbeddings, resolve_judge_configs
from eval.ragas_evaluator import RagasEvaluator, _compute_composite_score
from eval.run_benchmark import (
    aggregate_agent_results,
    generate_agent_markdown_report,
    load_agent_dataset,
    run_agent_benchmarks,
)


def test_parse_target_spec():
    mock_cfg = parse_target_spec("mock")
    assert mock_cfg.provider == "mock"

    ollama_cfg = parse_target_spec("base:ollama:qwen2.5:3b")
    assert ollama_cfg.name == "base"
    assert ollama_cfg.provider == "ollama"
    assert ollama_cfg.model == "qwen2.5:3b"

    cloud_cfg = parse_target_spec("cloud:openrouter:meta-llama/llama-3.3-70b-instruct")
    assert cloud_cfg.name == "cloud"
    assert cloud_cfg.provider == "openrouter"
    assert cloud_cfg.model == "meta-llama/llama-3.3-70b-instruct"


def test_resolve_judge_configs_priority(monkeypatch):
    monkeypatch.setenv("RWTH_GPT_API_KEY", "sk-rwth-test-key-123456")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini-test-key-123456")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-123456")

    configs = resolve_judge_configs()
    assert [c.provider for c in configs] == ["rwth-gpt", "gemini", "openrouter"]

    gemini_first = resolve_judge_configs(preferred_provider="gemini", preferred_model="gemini-2.5-pro")
    assert gemini_first[0].provider == "gemini"
    assert gemini_first[0].model == "gemini-2.5-pro"


@pytest.mark.asyncio
async def test_fastembed_ragas_embeddings_delegates_to_cpu_pipeline():
    mock_pipeline = MagicMock()
    mock_pipeline.embed_query_dense.return_value = [0.1, 0.2, 0.3]
    mock_pipeline.embed_chunks_dense.return_value = [[0.1, 0.2], [0.3, 0.4]]

    adapter = FastEmbedRagasEmbeddings(pipeline=mock_pipeline)
    assert adapter.embed_text("hello") == [0.1, 0.2, 0.3]
    assert await adapter.aembed_text("hello") == [0.1, 0.2, 0.3]
    assert adapter.embed_texts(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert await adapter.aembed_texts(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_ragas_evaluator_mock_mode_deterministic_and_compiled_citations():
    evaluator = RagasEvaluator(force_mock=True)
    report = (
        "# BitNet b1.58 Analysis\n\n"
        "BitNet uses ternary weights {-1, 0, 1} [1] and reduces energy consumption [1].\n"
    )
    citation_map = {
        "1": {
            "number": "1",
            "title": "BitNet Paper",
            "url": "https://arxiv.org/abs/2402.17764",
            "chunk_id": "chunk_bitnet_1",
            "snippet": "Ternary weights {-1, 0, 1}",
        }
    }
    sources = [{"chunk_id": "chunk_bitnet_1", "raw_content": "BitNet uses ternary weights."}]

    res = evaluator.evaluate(
        topic="BitNet b1.58",
        report=report,
        ground_truth_sources=sources,
        expected_outline_topics=["BitNet", "ternary weights"],
        reference="BitNet b1.58 uses ternary weights {-1, 0, 1} for efficiency.",
    )
    assert res["mode"] == "mock"
    assert res["outline_coverage"] == 1.0
    # Without citation_map, [1] citations are unverified (citation_precision=0.0) and
    # outline_coverage no longer inflates composite_score: only context_precision=1.0 scores.
    assert res["composite_score"] == round(0.20 / 0.75, 4)

    # Also verify compiled [1] citation_map path directly
    compiled_res = evaluator.evaluate(
        topic="BitNet b1.58",
        report=report,
        ground_truth_sources=sources,
        expected_outline_topics=["BitNet"],
    )
    assert compiled_res["outline_coverage"] == 1.0

    # Verify async path with citation_map
    import asyncio

    async_res = asyncio.run(
        evaluator.aevaluate_report(
            topic="BitNet b1.58",
            report=report,
            retrieved_contexts=["BitNet uses ternary weights {-1, 0, 1}."],
            citation_map=citation_map,
            ground_truth_sources=sources,
            expected_outline_topics=["BitNet"],
            run_ragas=False,
        )
    )
    assert async_res["citation_precision"] == 1.0
    assert async_res["chunk_coverage"] == 1.0
    assert async_res["composite_score"] == 1.0


@pytest.mark.asyncio
async def test_ragas_evaluator_native_metrics_with_mocked_metric_classes():
    mock_llm = MagicMock()
    mock_embeddings = MagicMock()
    evaluator = RagasEvaluator(force_mock=False, embeddings=mock_embeddings, judge_llm=mock_llm)

    def _make_metric_cls(val: float, reason: str | None = None):
        cls = MagicMock()
        inst = MagicMock()
        inst.ascore = AsyncMock(return_value=SimpleNamespace(value=val, reason=reason))
        cls.return_value = inst
        return cls

    with (
        patch("eval.ragas_evaluator.Faithfulness", _make_metric_cls(0.92)),
        patch("eval.ragas_evaluator.AnswerRelevancy", _make_metric_cls(0.88)),
        patch("eval.ragas_evaluator.ContextPrecisionWithoutReference", _make_metric_cls(0.85)),
        patch("eval.ragas_evaluator.ContextRecall", _make_metric_cls(0.80)),
        patch("eval.ragas_evaluator.ContextEntityRecall", _make_metric_cls(0.75)),
        patch("eval.ragas_evaluator.FactualCorrectness", _make_metric_cls(0.82)),
        patch("eval.ragas_evaluator.DomainSpecificRubrics", _make_metric_cls(4.0, "Strong grounding.")),
    ):
        result = await evaluator.aevaluate_report(
            topic="BitNet b1.58",
            report="BitNet b1.58 uses ternary weights [^c1].",
            retrieved_contexts=["BitNet b1.58 uses ternary weights {-1, 0, 1}."],
            reference="BitNet b1.58 uses ternary weights.",
            ground_truth_sources=[{"chunk_id": "c1", "raw_content": "BitNet ternary weights"}],
            expected_outline_topics=["BitNet"],
            section_records=[
                {
                    "section_title": "1. Architecture",
                    "draft": "Ternary weights [^c1].",
                    "contexts": ["BitNet b1.58 uses ternary weights."],
                }
            ],
            run_ragas=True,
        )

    assert result["mode"] == "ragas"
    assert result["faithfulness"] == 0.92
    assert result["answer_relevancy"] == 0.88
    assert result["context_precision"] == 0.85
    assert result["context_recall"] == 0.80
    assert result["context_entity_recall"] == 0.75
    assert result["factual_correctness"] == 0.82
    assert result["aspect_critique_raw"] == 4.0
    assert result["aspect_critique_score"] == 0.75
    assert result["aspect_critique_reason"] == "Strong grounding."
    assert result["section_averages"]["section_faithfulness"] == 0.92
    assert result["section_averages"]["section_context_precision"] == 0.85
    assert result["composite_score"] > 0.85


def test_25_topic_dataset_schema_reference_free():
    items = load_agent_dataset("./eval/test_dataset.json")
    assert len(items) == 25
    seen_ids = set()
    for item in items:
        assert item["id"] not in seen_ids
        seen_ids.add(item["id"])
        assert isinstance(item["topic"], str) and len(item["topic"]) > 10
        assert isinstance(item["expected_key_aspects"], list) and len(item["expected_key_aspects"]) >= 3
        assert "reference" not in item


def test_agent_benchmark_mock_e2e_run(tmp_path: Path):
    res = run_agent_benchmarks(
        targets=["mock"],
        dataset_path="./eval/test_dataset.json",
        limit=2,
        max_iterations=1,
        use_ragas=False,
        output_dir=str(tmp_path),
    )
    assert res["summary"]["total_runs"] == 2
    assert len(res["runs"]) == 2
    assert res["runs"][0]["section_records"]
    assert res["runs"][0]["evaluation"]["citation_precision"] == 1.0
    assert Path(res["json_path"]).exists()
    md_path = Path(res["md_path"])
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "| Rubric |" in md_text
    assert "Context Recall" not in md_text
    assert "Entity Recall" not in md_text


def test_agent_benchmark_reference_free_flag_ignores_dataset_reference(tmp_path: Path):
    custom_ds = tmp_path / "with_refs.json"
    custom_ds.write_text(
        json.dumps([
            {
                "id": "custom-01",
                "topic": "BitNet b1.58 ternary quantization",
                "category": "ML",
                "expected_key_aspects": ["Ternary weights", "Memory efficiency", "Hardware"],
                "reference": "BitNet b1.58 quantizes weights to ternary values {-1, 0, 1}.",
            }
        ]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    res = run_agent_benchmarks(
        targets=["mock"],
        dataset_path=str(custom_ds),
        limit=1,
        max_iterations=1,
        use_ragas=False,
        reference_free=True,
        output_dir=str(out_dir),
    )
    ev = res["runs"][0]["evaluation"]
    assert ev["context_recall"] is None
    assert ev["context_entity_recall"] is None
    assert ev["factual_correctness"] is None
    md_text = Path(res["md_path"]).read_text(encoding="utf-8")
    assert "| Rubric |" in md_text
    assert "Context Recall" not in md_text


def test_agent_markdown_report_shows_reference_columns_when_present():
    runs = [
        {
            "topic_id": "t1",
            "topic": "BitNet b1.58",
            "target_label": "mock (mock:mock-deepsearch-3b)",
            "wall_clock_seconds": 1.2,
            "iterations": 1,
            "unique_citations": 2,
            "evaluation": {
                "judge_model": "mock-deterministic",
                "mode": "ragas",
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "context_precision": 0.8,
                "context_recall": 0.75,
                "context_entity_recall": 0.7,
                "factual_correctness": 0.8,
                "aspect_critique_score": 0.88,
                "citation_precision": 1.0,
                "outline_coverage": 1.0,
                "chunk_coverage": 0.5,
                "composite_score": 0.89,
                "section_averages": {
                    "section_faithfulness": 0.9,
                    "section_answer_relevancy": 0.85,
                    "section_context_precision": 0.8,
                },
            },
        }
    ]
    summary = aggregate_agent_results(runs)
    md_text = generate_agent_markdown_report(summary, runs)
    assert "| Context Recall |" in md_text
    assert "| Entity Recall |" in md_text
    assert "| Rubric |" in md_text
    assert "ContextRecall=0.750" in md_text
    assert "Rubric=0.880" in md_text


def test_session_record_backwards_compatibility_and_section_contexts(tmp_path: Path):
    # Ensure legacy session files without evidence_chunks / section_contexts still validate
    legacy_path = tmp_path / "legacy01.json"
    legacy_path.write_text(
        json.dumps({"session_id": "legacy01", "topic": "Legacy Topic", "final_report": "# Legacy"}),
        encoding="utf-8",
    )
    store = SessionStore(base_dir=tmp_path)
    loaded = store.get_session("legacy01")
    assert loaded is not None
    assert loaded.evidence_chunks == []
    assert loaded.section_contexts == {}

    # Ensure ResearchState accepts section_contexts
    state = ResearchState(
        research_topic="BitNet",
        section_contexts={"1. Intro": [{"chunk_id": "c1", "raw_content": "Text"}]},
    )
    assert "1. Intro" in state.section_contexts
    rec = SessionRecord(
        session_id="new01",
        topic="BitNet",
        evidence_chunks=[{"chunk_id": "c1"}],
        section_contexts=state.section_contexts,
    )
    store.save_session(rec)
    reloaded = store.get_session("new01")
    assert reloaded is not None
    assert reloaded.section_contexts["1. Intro"][0]["chunk_id"] == "c1"


def test_compute_composite_score_weights_and_renormalization():
    # Full 4 reference-free components: 0.40*0.9 + 0.25*0.8 + 0.20*0.7 + 0.15*1.0 = 0.85
    assert _compute_composite_score(0.9, 0.8, 0.7, 1.0) == 0.85
    # Missing answer_relevancy (e.g., --no-ragas / mock mode): renormalizes over 0.40 + 0.20 + 0.15 = 0.75
    expected_no_rel = round((0.9 * 0.40 + 0.7 * 0.20 + 1.0 * 0.15) / 0.75, 4)
    assert _compute_composite_score(0.9, None, 0.7, 1.0) == expected_no_rel
    assert _compute_composite_score(None, None, None, None) == 0.0


@pytest.mark.asyncio
async def test_composite_score_is_invariant_to_reference_and_outline_topics():
    evaluator = RagasEvaluator(force_mock=True)
    report = "BitNet uses ternary weights [^c1]."
    sources = [{"chunk_id": "c1", "raw_content": "BitNet uses ternary weights."}]

    matched = await evaluator.aevaluate_report(
        topic="BitNet",
        report=report,
        retrieved_contexts=["BitNet uses ternary weights."],
        ground_truth_sources=sources,
        expected_outline_topics=["BitNet"],
        reference="BitNet gold reference.",
        run_ragas=False,
    )
    unmatched = await evaluator.aevaluate_report(
        topic="BitNet",
        report=report,
        retrieved_contexts=["BitNet uses ternary weights."],
        ground_truth_sources=sources,
        expected_outline_topics=["Completely unrelated topic XYZ"],
        reference=None,
        run_ragas=False,
    )

    assert matched["outline_coverage"] == 1.0
    assert unmatched["outline_coverage"] == 0.0
    assert matched["answer_relevancy"] is None
    assert unmatched["answer_relevancy"] is None
    assert matched["composite_score"] == unmatched["composite_score"] == 1.0


def test_build_section_records_prioritizes_cited_chunks():
    sections = {
        "1. Architecture": "Claim from iter0 [^c1_long_id_1234] and iter1 [^c4].",
    }
    section_contexts = {
        "1. Architecture": [
            {"chunk_id": "c3", "raw_content": "Uncited iter1 chunk 3"},
            {"chunk_id": "c4", "raw_content": "Cited iter1 chunk 4"},
            {"chunk_id": "c2", "raw_content": "Uncited iter0 chunk 2"},
            {"chunk_id": "c1_long_id_1234", "raw_content": "Cited iter0 chunk 1"},
            {"chunk_id": "c4", "raw_content": "Cited iter1 chunk 4"},
        ]
    }

    records = _build_section_records(sections, section_contexts, fallback_chunks=[])
    assert len(records) == 1
    assert records[0]["contexts"] == [
        "Cited iter1 chunk 4",
        "Cited iter0 chunk 1",
        "Uncited iter1 chunk 3",
        "Uncited iter0 chunk 2",
    ]


@pytest.mark.asyncio
async def test_aevaluate_section_samples_retains_more_than_six_chunks():
    mock_llm = MagicMock()
    mock_embeddings = MagicMock()
    evaluator = RagasEvaluator(force_mock=False, embeddings=mock_embeddings, judge_llm=mock_llm)

    captured_contexts: list[list[str]] = []

    def _make_faith_cls():
        cls = MagicMock()
        inst = MagicMock()

        async def _ascore(user_input: str, response: str, retrieved_contexts: list[str]):
            captured_contexts.append(list(retrieved_contexts))
            return SimpleNamespace(value=1.0, reason=None)

        inst.ascore = _ascore
        cls.return_value = inst
        return cls

    def _make_simple_cls(val: float):
        cls = MagicMock()
        inst = MagicMock()
        inst.ascore = AsyncMock(return_value=SimpleNamespace(value=val, reason=None))
        cls.return_value = inst
        return cls

    eight_chunks = [f"Evidence chunk {i}" for i in range(8)]
    with (
        patch("eval.ragas_evaluator.Faithfulness", _make_faith_cls()),
        patch("eval.ragas_evaluator.AnswerRelevancy", _make_simple_cls(0.9)),
        patch("eval.ragas_evaluator.ContextPrecisionWithoutReference", _make_simple_cls(0.85)),
    ):
        result = await evaluator.aevaluate_section_samples(
            topic="BitNet",
            section_records=[
                {
                    "section_title": "1. Architecture",
                    "draft": "Revised draft citing multiple iterations [^c1] [^c7].",
                    "contexts": eight_chunks,
                }
            ],
        )

    assert len(captured_contexts) == 1
    assert len(captured_contexts[0]) == 8
    assert result["sections"][0]["chunk_count"] == 8
