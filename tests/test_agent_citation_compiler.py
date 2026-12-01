"""Unit tests for compiler node and Two-Pass Citation Resolution."""

from unittest.mock import MagicMock

from agent.nodes.compile import compiler_node
from agent.state import ResearchState


def test_compiler_two_pass_citations_normalization():
    state = ResearchState(
        research_topic="AVX-512 Power Comparison",
        outline=["1. Architecture", "2. Power Draw"],
        evidence_chunks=[
            {
                "chunk_id": "c8a1f29b",
                "source_url": "https://anandtech.com/ryzen7000",
                "page_title": "AnandTech Ryzen 7000 Review",
                "raw_content": "Ryzen 7950X consumes 230W under full AVX-512 workload.",
            },
            {
                "chunk_id": "b3e9a112",
                "source_url": "https://tomshardware.com/13900k",
                "page_title": "Tom's Hardware 13900K Review",
                "raw_content": "Core i9-13900K reaches 310W at peak package power.",
            },
        ],
        sections={
            "1. Architecture": "Ryzen uses dual 256-bit FADD pipes [^c8a1f29b].",
            "2. Power Draw": "Under full load, 7950X reaches 230W [^c8a1f29b] while 13900K pulls 310W [^b3e9a112].",
        },
    )

    mock_store = MagicMock()
    result = compiler_node(state, vector_store=mock_store)

    final_report = result["final_report"]
    citation_map = result["citation_map"]

    # 1. Verify sequential [1], [2] normalization
    assert "Ryzen uses dual 256-bit FADD pipes [1]." in final_report
    # Repeated citation [^c8a1f29b] gets same marker [1], new citation gets [2]
    assert "7950X reaches 230W [1] while 13900K pulls 310W [2]." in final_report

    # 2. Verify References section separates entries by blank lines for CommonMark rendering
    assert "## References\n\n" in final_report
    assert (
        "[1] **AnandTech Ryzen 7000 Review** - [https://anandtech.com/ryzen7000](https://anandtech.com/ryzen7000)\n\n"
        "[2] **Tom's Hardware 13900K Review** - [https://tomshardware.com/13900k](https://tomshardware.com/13900k)"
    ) in final_report

    # 3. Verify citation_map
    assert "1" in citation_map
    assert citation_map["1"]["title"] == "AnandTech Ryzen 7000 Review"
    assert citation_map["1"]["chunk_id"] == "c8a1f29b"
    assert "2" in citation_map

    # 4. Verify collection deletion was called
    mock_store.delete_session_collection.assert_called_once_with(state.session_id)


def test_compiler_orphan_citation_stripping():
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Section"],
        evidence_chunks=[
            {
                "chunk_id": "c8a1f29b",
                "source_url": "https://example.com/valid",
                "page_title": "Valid Source",
                "raw_content": "Valid chunk content.",
            }
        ],
        sections={
            "1. Section": "Real claim [^c8a1f29b] and fabricated claim [^hallucinated_chunk_xyz].",
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]

    # The real chunk is converted to [1]
    assert "[1]" in final_report
    # The hallucinated chunk is stripped cleanly without orphan space before punctuation
    assert "[^hallucinated_chunk_xyz]" not in final_report
    assert "fabricated claim." in final_report
    assert "fabricated claim ." not in final_report
    assert len(result["citation_map"]) == 1


def test_compiler_orphan_citation_whitespace_edge_cases():
    state = ResearchState(
        research_topic="Whitespace Cleanup",
        outline=["1. Edge Cases"],
        evidence_chunks=[
            {
                "chunk_id": "valid123",
                "source_url": "https://example.com/a",
                "page_title": "Source A",
                "raw_content": "Valid evidence.",
            }
        ],
        sections={
            "1. Edge Cases": (
                "[^fake_lead] Sentence starts cleanly.\n"
                "GPUs [^fake1] [^fake2].\n"
                "Valid before orphan [^valid123] [^fake3].\n"
                "Orphan before valid [^fake4] [^valid123].\n"
                "Comma case [^fake5], parenthetical (see [^fake6]), and inline [^fake7] word.\n"
                "  - [^fake8] Indented bullet preserved."
            )
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]

    assert "\nSentence starts cleanly.\n" in final_report
    assert "\nGPUs.\n" in final_report
    assert "\nValid before orphan [1].\n" in final_report
    assert "\nOrphan before valid [1].\n" in final_report
    assert "\nComma case, parenthetical (see), and inline word.\n" in final_report
    assert "\n  - Indented bullet preserved." in final_report


def test_compiler_deduplicates_references_by_source_url():
    state = ResearchState(
        research_topic="Deduplicated URLs",
        outline=["1. Findings"],
        evidence_chunks=[
            {
                "chunk_id": "47a0f453ae05",
                "source_url": "https://arxiv.org/html/2407.08608v2",
                "page_title": "FlashAttention-3",
                "raw_content": "First chunk from paper.",
            },
            {
                "chunk_id": "b68cf5c56abd",
                "source_url": "https://arxiv.org/html/2407.08608v2/#S4.F5",
                "page_title": "FlashAttention-3",
                "raw_content": "Second chunk from same paper.",
            },
            {
                "chunk_id": "a5f41c3428f2",
                "source_url": "https://openlm.ai/flashattention-3/",
                "page_title": "OpenLM Summary",
                "raw_content": "OpenLM summary content.",
            },
            {
                "chunk_id": "nourl_1",
                "source_url": "",
                "page_title": "Local Note 1",
                "raw_content": "First URL-less chunk.",
            },
            {
                "chunk_id": "nourl_2",
                "source_url": "",
                "page_title": "Local Note 2",
                "raw_content": "Second URL-less chunk.",
            },
        ],
        sections={
            "1. Findings": (
                "Speedup is 1.5-2.0x [^47a0f453ae05] [^b68cf5c56abd]. "
                "Summary agrees [^a5f41c3428f2]. "
                "Local notes [^nourl_1] and [^nourl_2]."
            )
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]
    citation_map = result["citation_map"]

    # Both ArXiv chunks collapse to [1] and adjacent [1] [1] collapses to [1]
    assert "Speedup is 1.5-2.0x [1]." in final_report
    assert "[1] [1]" not in final_report
    assert "Summary agrees [2]." in final_report
    assert "Local notes [3] and [4]." in final_report

    # References list has 1 entry for ArXiv URL, 1 for OpenLM, 2 for distinct URL-less chunks
    assert len(citation_map) == 4
    assert citation_map["1"]["chunk_id"] == "47a0f453ae05"
    assert citation_map["1"]["snippet"] == "First chunk from paper."
    assert final_report.count("https://arxiv.org/html/2407.08608v2)") == 1


def test_compiler_heading_guard_only_skips_h2():
    state = ResearchState(
        research_topic="Heading Guard",
        outline=["1. Subsections", "2. Hashtag", "3. Accidental H1", "4. Existing H2"],
        sections={
            "1. Subsections": "### 1.1 Subsection First\n\nBody text.",
            "2. Hashtag": "#1 ranked metric in tests.",
            "3. Accidental H1": "# 3. Accidental H1\n\nBody text.",
            "4. Existing H2": "## 4. Existing H2\n\nBody text.",
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]

    assert "## 1. Subsections\n\n### 1.1 Subsection First" in final_report
    assert "## 2. Hashtag\n\n#1 ranked metric in tests." in final_report
    assert "## 3. Accidental H1\n\n# 3. Accidental H1" in final_report
    assert final_report.count("## 4. Existing H2") == 1


def test_compiler_inline_latex_spacing():
    state = ResearchState(
        research_topic="Inline Math",
        outline=["1. Speedups"],
        sections={
            "1. Speedups": (
                "Yields 1.5-2.0$\\times$ speedup and up to 2.6$\\times$smaller error.\n"
                "Already spaced 1.5-2.0 $\\times$ and parenthesized ($x$) stay intact.\n"
                "Currency $5-$10 and display $$a+b$$ and code `1.5$\\times$` stay intact.\n\n"
                "```bash\necho 1.5$\\times$ $HOME\n```"
            )
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]

    assert "Yields 1.5-2.0 $\\times$ speedup and up to 2.6 $\\times$ smaller error." in final_report
    assert "Already spaced 1.5-2.0 $\\times$ and parenthesized ($x$) stay intact." in final_report
    assert "Currency $5-$10 and display $$a+b$$ and code `1.5$\\times$` stay intact." in final_report
    assert "echo 1.5$\\times$ $HOME" in final_report


def test_compiler_retain_collection():
    state = ResearchState(
        research_topic="Test Topic",
        outline=["1. Sec"],
        sections={"1. Sec": "Content"},
        retain_collection=True,
    )
    mock_store = MagicMock()
    compiler_node(state, vector_store=mock_store)
    # delete_session_collection must not be called when retain_collection is True
    mock_store.delete_session_collection.assert_not_called()


def test_compiler_deduplicates_references_by_url_and_normalizes_math_and_h3_headings():
    state = ResearchState(
        research_topic="FlashAttention-3 Analysis",
        outline=["1. Latency", "2. Throughput"],
        evidence_chunks=[
            {
                "chunk_id": "47a0f453ae05",
                "source_url": "https://arxiv.org/html/2407.08608v2",
                "page_title": "FlashAttention-3 Paper",
                "raw_content": "FlashAttention-3 is 1.5-2.0x faster.",
            },
            {
                "chunk_id": "b68cf5c56abd",
                "source_url": "https://arxiv.org/html/2407.08608v2/",
                "page_title": "FlashAttention-3 Paper",
                "raw_content": "FP8 numerical error is 2.6x smaller.",
            },
        ],
        sections={
            "1. Latency": "### 1.1 Streaming Latency\n\nSpeedup is 1.5-2.0$\\times$ over FA-2 [^47a0f453ae05] [^b68cf5c56abd].",
            "2. Throughput": "FP8 error is 2.6$\\times$ smaller [^b68cf5c56abd] across GPUs [^hallucinated123] .",
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]
    citation_map = result["citation_map"]

    # Multiple chunks from same URL collapse into single reference [1]
    assert len(citation_map) == 1
    assert final_report.count("https://arxiv.org/html/2407.08608v2)") == 1
    assert "[1] [1]" not in final_report
    assert "over FA-2 [1]." in final_report
    assert "2.6 $\\times$ smaller [1] across GPUs." in final_report

    # H2 section heading preserved even when draft begins with ###
    assert "## 1. Latency\n\n### 1.1 Streaming Latency" in final_report
    assert "1.5-2.0 $\\times$ over FA-2" in final_report


def test_compiler_strips_leaked_prompt_blocks_before_citation_resolution():
    state = ResearchState(
        research_topic="FlashAttention-3 Analysis",
        outline=["1. Latency"],
        evidence_chunks=[
            {
                "chunk_id": "47a0f453ae05",
                "source_url": "https://arxiv.org/html/2407.08608v2",
                "page_title": "FlashAttention-3 Paper",
                "raw_content": "FlashAttention-3 reaches 740 TFLOPs/s on H100.",
            },
            {
                "chunk_id": "b68cf5c56abd",
                "source_url": "https://openlm.ai/flashattention-3/",
                "page_title": "OpenLM Summary",
                "raw_content": "Unused chunk.",
            },
        ],
        sections={
            "1. Latency": (
                "FlashAttention-3 achieves 740 TFLOPs/s on H100 [^47a0f453ae05] [^c8a1f29b] .\n\n"
                "Newly Retrieved Evidence Passages:\n"
                "[Chunk b68cf5c56abd] Title: OpenLM Summary | Source: https://openlm.ai/flashattention-3/\n"
                "Unused chunk [^b68cf5c56abd].\n\n"
                "[Chunk c8a1f29b] Title: Hallucinated Example\n"
                "Leaked example block."
            )
        },
    )

    result = compiler_node(state, vector_store=None)
    final_report = result["final_report"]
    citation_map = result["citation_map"]

    assert "Newly Retrieved Evidence Passages" not in final_report
    assert "[Chunk b68cf5c56abd]" not in final_report
    assert "c8a1f29b" not in final_report
    assert "FlashAttention-3 achieves 740 TFLOPs/s on H100 [1]." in final_report
    assert list(citation_map.keys()) == ["1"]
    assert citation_map["1"]["chunk_id"] == "47a0f453ae05"
