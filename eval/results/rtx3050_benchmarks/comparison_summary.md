# RTX 3050 Benchmarks — 3-Model Comparison Summary

- **Query:** `RTX 3050 Benchmarks`
- **Settings:** `provider="ollama"`, `max_iterations=1`, `retain_collection=false`
- **Date:** 2026-11-26
- **UI Endpoint:** `http://127.0.0.1:8000/`

## Quantitative Comparison

| Metric | `deepsearch-3b:latest` | `qwen2.5:3b` | `qwen3.5:4b` |
| :--- | :---: | :---: | :---: |
| **Session ID** | `b031287a` | `41e57794` | `11eda43d` |
| **Wall-Clock Time** | `71.08s` | `126.79s` | `160.53s` |
| **Reflection Iterations** | `0` | `0` | `0` |
| **Outline Sections** | `4` | `6` | `4` |
| **Search Queries** | `3` | `3` | `3` |
| **Scraped URLs** | `5` | `4` | `5` |
| **Unique Citations** | `2` | `1` | `2` |
| **UI / Pipeline Errors** | None | None | None |
| **Saved Report** | [deepsearch-3b_latest.md](file:///home/elson/Files/DeepSearchLocal/eval/results/rtx3050_benchmarks/deepsearch-3b_latest.md) | [qwen2.5_3b.md](file:///home/elson/Files/DeepSearchLocal/eval/results/rtx3050_benchmarks/qwen2.5_3b.md) | [qwen3.5_4b.md](file:///home/elson/Files/DeepSearchLocal/eval/results/rtx3050_benchmarks/qwen3.5_4b.md) |

## Regression Verification Against `streaming_error_report.md`

| Issue from Report | `deepsearch-3b:latest` | `qwen2.5:3b` | `qwen3.5:4b` |
| :--- | :--- | :--- | :--- |
| **Duplicate `##` sections during streaming** | Pass (no duplicates) | Pass (no duplicates) | Pass (no duplicates) |
| **Prompt / XML / `[Chunk ...]` / `[^c8a1f29b]` leakage** | Pass (clean) | Pass in final report (model emitted raw `[Chunk ...]` during Section 3 live stream; backend sanitizer + `section_sync` stripped it) | Pass on XML/`[Chunk ...]`/`<think>`; minor note: Section 3 paraphrased/quoted `<evidence_coverage_warning>` text |
| **Orphan citation whitespace (` .`)** | Pass | Pass | Pass |
| **Web search relevance (no junk scraping)** | Pass (`evezone`, `gpu-unlock`, `windowsforum`, `reddit`, `techtimes`) | Pass (`nanoreview`, `nvidiareview`, `techpowerup`) | Pass (`dropandrender`, `evezone`, `howmanyfps`, `nanoreview`, `techpowerup`) |
| **Preserved `search_queries` & `scraped_urls`** | Pass (`3` queries, `5` URLs) | Pass (`3` queries, `4` URLs) | Pass (`3` queries, `5` URLs) |
| **Deduplicated `## References` URLs** | Pass (`2` unique URLs) | Pass (`1` unique URL) | Pass (`2` unique URLs) |

## Qualitative Notes

- **`deepsearch-3b:latest` (71.08s):** Fastest run by far and produced clean section structure and inline citations `[1]`/`[2]`. However, planner queries drifted toward Tensor Core/SOPU phrasing, and Section 2 hallucinated exact RTX 3050 specs (`480 Tensor Cores`, `1.75–2.0 GHz`, `1.28 TOPs`) under `[2]` (an article about a firmware cap tool).
- **`qwen2.5:3b` (126.79s):** Generated strong initial search queries (`nvidiareview`, `techpowerup`, `nanoreview`), but struggled with synthesis compliance: emitted raw `[Chunk ...]` blocks mid-stream (caught by `sanitize_synthesized_section`), left 4 of 6 sections without inline citations, and repeated `###` subheadings across Sections 1 and 5.
- **`qwen3.5:4b` (160.53s):** Slowest run, but demonstrated the strongest planner queries and anti-hallucination restraint—explicitly refusing to invent gaming FPS or hardware core counts when not in the retrieved chunks. Minor structural quirks included repeating outline titles as `###` subheadings inside Section 4, quoting the coverage-warning text in Section 3, and attributing one `130W` TGP note to `[1]` instead of `[2]`.
- **UI Rendering Minor Observation:** In the `## References` block, `compiler_node` joins reference lines with single `\n`, causing `[1]` and `[2]` to render on the same paragraph line in CommonMark (`ReportCanvas`) rather than separate lines/list items. *(Resolved subsequently in `agent/nodes/compile.py` via `"\n\n".join(bibliography_entries)`.)*
