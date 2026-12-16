# Chapter 05 — The Six Graph Nodes, Revision Loop & Two-Pass Citation Compiler

> **Progress:** `50% → 62%`  
> **Layer Role:** Implements the six concrete reasoning, retrieval, synthesis, auditing, and compilation steps invoked by `build_research_graph()`.  
> **Prerequisites:** [02_tools_and_mcp.md](./02_tools_and_mcp.md), [03_rag_engine.md](./03_rag_engine.md), [04_agent_core.md](./04_agent_core.md)  
> **Downstream Consumers:** [07_api_backend.md](./07_api_backend.md) (`run_agent_pipeline`), [10_evaluation_suite.md](./10_evaluation_suite.md) (`DeepSearchAgentHarness`)

---

## 1. Conceptual References

- **Node Specs & Two-Pass Citations Theory:** [agent/agent_jargon_explainer.md](../../agent/agent_jargon_explainer.md#L137-L280)

---

## 2. Ordered Reading Checklist

Read the nodes in exact execution order:

1. [agent/nodes/__init__.py](../../agent/nodes/__init__.py#L1-L17) — Node exports
2. [agent/nodes/planner.py](../../agent/nodes/planner.py#L1-L54) — Outline + initial queries
3. [agent/nodes/search.py](../../agent/nodes/search.py#L1-L218) — Query FIFO selection, round-robin ranking, scraping & relevance gate
4. [agent/nodes/ingest.py](../../agent/nodes/ingest.py#L1-L72) — Chunking + Qdrant indexing + `raw_documents` clearing
5. [agent/nodes/synth.py](../../agent/nodes/synth.py#L1-L419) — Per-section RAG, `c1..cN` alias mapping, rerank gating, leak sanitization, revision preservation
6. [agent/nodes/reflect.py](../../agent/nodes/reflect.py#L1-L199) — Batched gap audit, JSON retry, off-topic query filtering, iteration guardrail
7. [agent/nodes/compile.py](../../agent/nodes/compile.py#L1-L222) — Two-pass citations, URL dedup, inline LaTeX spacing, Qdrant teardown

---

## 3. Data Transformation Across Nodes

```mermaid
flowchart LR
    P["planner_node<br/>-> outline, search_queries"] --> S["search_scrape_node<br/>-> scraped_urls, raw_documents,<br/>executed_queries"]
    S --> I["ingestion_node<br/>-> evidence_chunks (append),<br/>raw_documents=[]"]
    I --> SY["synthesis_loop<br/>-> sections, section_contexts,<br/>sections_to_revise=[], evidence_chunks"]
    SY --> R["reflection_node<br/>-> iteration_count++, sections_to_revise,<br/>unresolved_gaps, search_queries"]
    R -- "Loop" --> S
    R -- "Done" --> C["compiler_node<br/>-> final_report, citation_map<br/>+ delete Qdrant collection"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [agent/nodes/planner.py](../../agent/nodes/planner.py) (54 lines)

Decomposes `state.research_topic` into a numbered section outline and initial search queries.

- **`planner_node(state, llm)`** ([planner.py](../../agent/nodes/planner.py#L15-L54))
  - Emits `{"node": "planner", "phase": "started", ...}` (`L23`), invokes `llm.agenerate(..., temperature=0.2, max_tokens=1000)` under `with stream_context("planner"):` (`L30-L31`), and extracts JSON via `StructuredOutputParser.extract_json` (`L32`).
  - **Strict Fail-Fast Validation (`L34-L43`):** Raises `ValueError` if output is not a `dict` or if either `outline` or `search_queries` is missing/empty—because an empty plan cannot seed downstream search or synthesis.

---

### 4.2 [agent/nodes/search.py](../../agent/nodes/search.py) (218 lines)

Selects pending queries, executes balanced web searches, and scrapes relevant novel pages.

- **`_select_unexecuted_queries(state, max_queries_per_step)`** ([search.py](../../agent/nodes/search.py#L32-L51))
  - Normalizes `state.executed_queries` (`strip().lower()`), iterates `state.search_queries` in **FIFO order**, deduplicates case-insensitively (`L38-L43`), and slices up to `max_queries_per_step` (default `5`).
  - **Fallback (`L48-L49`):** Only if `state.search_queries` itself is completely empty does it fall back to `[state.research_topic.strip()]`.

- **`_rank_candidates_round_robin(per_query_results, topic, already_scraped)`** ([search.py](../../agent/nodes/search.py#L54-L90))
  - Builds one relevance-sorted bucket per query while skipping URLs already in `already_scraped` or matching `is_junk_url` (`L63-L74`).
  - Interleaves buckets with `itertools.zip_longest(*query_buckets)` (`L78-L83`) so Query 1's top 4 hits do not crowd out Queries 2–5 before reaching `max_pages_to_scrape = 5`.
  - Prioritizes candidates with `score > 0.0` while preserving round-robin interleaving order (`L86-L90`).

- **`_is_scraped_content_relevant(markdown, topic, queries)`** ([search.py](../../agent/nodes/search.py#L93-L114))
  - Rejects pages shorter than 1,200 chars containing `_BOT_WALL_MARKERS` (`"verify you are human"`, `"captcha"`, etc. at `L99-L101`).
  - Short clean pages (`< 400` chars) pass without keyword pruning (`L103-L104`).
  - For longer pages, strips `GENERIC_SEARCH_TERMS` from `topic + queries` and verifies the first 4,000 chars of `markdown` overlap at least `2` terms (when `len(check_terms) >= 4`) or `1` term (`L106-L114`).

- **`search_scrape_node(state, max_queries_per_step=5, max_results_per_query=4, max_pages_to_scrape=5)`** ([search.py](../../agent/nodes/search.py#L117-L218))
  - Runs each pending query inside `with tool_span("web_search", ...):`, shielding individual query failures (`L150-L164`) and falling back to 2-arg `web_search(query, max_results)` on `TypeError` for compatibility with simple test mocks (`L159-L161`).
  - Scrapes ranked candidates via `fetch_page_markdown(url=url, max_length=50000, timeout=12.0)` inside `tool_span("fetch_page_markdown", ...)` until `len(raw_documents) >= max_pages_to_scrape` (`L182-L208`).
  - **Crucial State Invariant (`L193`, `L204`, `L207`):** Adds **every attempted URL**—even 403/errored, unreadable, or off-topic pages—to `newly_scraped_urls` so later cyclic iterations never retry broken URLs.

---

### 4.3 [agent/nodes/ingest.py](../../agent/nodes/ingest.py) (72 lines)

Chunks freshly scraped pages and indexes them into Qdrant on CPU.

- **`ingestion_node(state, vector_store, chunker=None)`** ([ingest.py](../../agent/nodes/ingest.py#L16-L72))
  - Always ensures `vector_store.create_session_collection(state.session_id)` (`L35`) even if `raw_documents` is empty.
  - Splits every doc with `RecursiveMarkdownChunker(max_tokens=512, overlap_tokens=64)` (`L44-L59`), calls `vector_store.add_documents(...)` (`L64`), serializes chunks to `evidence_chunks`, and returns `"raw_documents": []` (`L71`) so scraped full-text pages are freed from `ResearchState` immediately.

---

### 4.4 [agent/nodes/synth.py](../../agent/nodes/synth.py) (419 lines)

Drafts or revises each outline section sequentially using Top-4 reranked chunks, short `c1..cN` chunk aliases, and prompt-leak defenses.

- **Prompt-Leak Sanitization** ([synth.py](../../agent/nodes/synth.py#L44-L85))
  - Five compiled regex patterns (`_LEAKED_XML_BLOCK_PATTERN`, `_WRAPPER_TAG_PATTERN`, `_LEAKED_PROMPT_SECTION_PATTERN`, `_LEAKED_HEADER_LINE_PATTERN`, `_LEAKED_CHUNK_BLOCK_PATTERN`) strip any Markdown prompt headings (`### Evidence Passages`, `### Current Draft`, etc.), legacy XML wrappers, or raw `[Chunk ...]` echoes emitted by a 3B SLM, then remove trailing `---` separators and excess newlines (`L72-L85`), while leaving `[^...]` citation tags untouched so evaluation exposes hallucinations.

- **Uncovered Term Detection & Insufficient Evidence Fallback** ([synth.py](../../agent/nodes/synth.py#L88-L144))
  - `_find_uncovered_section_terms` (`L88-L134`): Extracts distinctive non-numeric terms from `topic + section_title` (excluding `_GENERIC_COVERAGE_TERMS` at `L27-L42`), checks which ones never appear in retrieved chunks, and caps warnings at `max_terms = 6`.
  - `_build_insufficient_evidence_note` (`L137-L144`): Deterministic placeholder text returned when no chunks clear `min_rerank_score`.

- **`synthesis_loop(...)`** ([synth.py](../../agent/nodes/synth.py#L147-L419))
  - **Target Section Selection (`L171-L184`):** On `iteration_count > 0` with `sections_to_revise`, matches outline titles by case-insensitive substring (`rev.lower() in s.lower() or s.lower() in rev.lower()`) so minor SLM title formatting differences still hit the right section! Otherwise processes all `state.outline` sections.
  - **Two-Stage Retrieval + Relevance Gate (`L213-L251`):**
    1. `retriever.retrieve(top_k=15)` inside `rag_retrieval_span`.
    2. `reranker.rerank(top_n=4)` inside `rerank_span`, dropping chunks where `reranker_score < min_rerank_score` (`0.15`, `L233-L237`). If reranking raises, falls back to un-reranked `candidates[:top_reranked]` (`L247-L249`).
  - **Zero-Evidence Short-Circuit (`L253-L283`):** Skips calling the LLM entirely if `evidence_chunk_dicts` is empty—preserving sanitized `state.sections[section_title]` during revision (`L254-L263`) or generating `_build_insufficient_evidence_note` on initial pass (`L270-L272`), then emitting a `section_sync` progress event (`L275-L282`).
  - **Live Evidence Preview (`L288-L305`):** Emits up to 4 chunk previews (`chunk_id`, `title`, `url`, 200-char `snippet`) via `emit_progress({"phase": "evidence", ...})` so the UI can populate citation cards before synthesis finishes.
  - **Short `c1..cN` Alias Mapping & Post-Sanitization Sync (`L320-L403`):** Calls `build_chunk_alias_map` (from `agent/prompts/synth_prompts.py`) to present short `[Chunk c1]:` / `[^c1]` aliases in Markdown-framed prompts instead of 12-char hex hashes (and remaps `current_draft` tags during revision), then calls `rewrite_chunk_aliases_in_text(clean_draft, alias_to_cid)` (`L380`) to restore canonical `[^<chunk_id>]` markers while preserving unknown tags verbatim. Uses `SYNTH_REVISION_SYSTEM_PROMPT` when `section_title in state.sections` (`L197`, `L326`) and `SYNTH_SYSTEM_PROMPT` otherwise. If `sanitize_synthesized_section` alters the streamed output (`L387`), emits `{"phase": "section_sync", "content": clean_draft, ...}` (`L394-L401`) so the frontend overwrites any leaked tokens already streamed!
  - **Return Contract (`L405-L419`):** Deduplicates `all_used_chunks` against `state.evidence_chunks`, merges `section_contexts` via `merge_section_contexts`, and clears `sections_to_revise: []`.

---

### 4.5 [agent/nodes/reflect.py](../../agent/nodes/reflect.py) (199 lines)

Audits drafted sections for evidence gaps and emits on-topic follow-up queries.

- **On-Topic Filter, Dedupe & JSON Retry Helpers** ([reflect.py](../../agent/nodes/reflect.py#L21-L83))
  - `_filter_on_topic_queries` (`L21-L41`): When the topic has `>= 3` distinctive terms, drops follow-up queries that have `>= 2` distinctive terms with zero overlap against `research_topic + outline` (`L37-L39`), stopping hallucinated topic drift in 3B reflection models.
  - `_append_unique_strings` (`L44-L50`): Appends items while deduplicating case-insensitively and preserving order.
  - `_generate_reflection_json` (`L53-L83`): Invokes `llm.agenerate(..., temperature=0.2, max_tokens=1500)` and retries once at `temperature=0.0, max_tokens=1500` with a compact-JSON reminder if `StructuredOutputParser.extract_json` fails.
- **`reflection_node(state, llm)`** ([reflect.py](../../agent/nodes/reflect.py#L86-L199))
  - **Max-Iteration Guardrail (`L105-L116`):** When `current_iter >= state.max_iterations`, skips the LLM call completely, returns `sections_to_revise: []`, preserves `unresolved_gaps`, and returns `search_queries: []`.
  - **Context-Aware Batching (`L118-L173`):** Calls `await llm.get_context_length()`, computes `max_batch_chars`, partitions `state.sections` via `partition_sections_for_reflection`, and runs `REFLECT_SYSTEM_PROMPT` (bounded to max 3 `unresolved_gaps` and 4 `follow_up_queries`) per batch via `_generate_reflection_json`. Individual batch JSON parse failures after retry log warnings and continue rather than aborting (`L167-L173`).
  - **Conditional Query Emission (`L194-L199`):** Increments `iteration_count` to `next_iter` and only appends `follow_up_queries` if `sections_to_revise` is non-empty (`L198`).

---

### 4.6 [agent/nodes/compile.py](../../agent/nodes/compile.py) (222 lines)

Resolves temporary chunk tags into unified sequential `[1]` references, formats math/headings, builds `citation_map`, and cleans up Qdrant.

- **Regexes, URL Normalization & Inline LaTeX Spacing** ([compile.py](../../agent/nodes/compile.py#L17-L63))
  - `CITATION_TAG_PATTERN` (`L17`): `r"\[\^([a-zA-Z0-9_-]+)\]"`.
  - `SECTION_H2_PREFIX_PATTERN` (`L19`): `r"^##(?!#)\s+"` — only avoids prepending `## {title}` when the draft already starts with an H2 (`##`), whereas H3 (`###`) headings still receive their parent `## {title}` header (`L155-L158`).
  - `ADJACENT_DUP_CITATION_PATTERN` (`L20`): Collapses repeated identical numbers like `[1][1]` or `[1] [1]` into `[1]`.
  - `_normalize_reference_url` (`L27-L41`): Lowercases scheme/host, strips trailing slash on `path`, strips `#fragment`, and preserves `query` so distinct chunks from the same webpage share one `[N]` citation number!
  - `normalize_inline_latex_spacing` (`L44-L63`): Splits out fenced/inline code blocks first (`_CODE_SEGMENT_PATTERN.split`, mutating even indices only at `L50`), then inserts missing spaces around inline `$...$` spans bordering alphanumeric/`%` characters while negative lookaheads/lookbehinds avoid `$$...$$`, `\$`, and currency like `$50`.

- **Two-Pass Citation Resolution & Cleanup (`compiler_node`)** ([compile.py](../../agent/nodes/compile.py#L66-L222))
  - **Step 1 (`L85-L92`):** Indexes every chunk in `state.evidence_chunks` by both full `chunk_id` and its 8-character prefix (`cid[:8]`) in case an SLM truncated a 12-char hash.
  - **Step 2 (`L100-L166`):** Iterates sections in `state.outline` order (appending any extra keys from `state.sections` afterward at `L139-L142`). For each section:
    1. Re-runs `sanitize_synthesized_section(draft)` (`L147`).
    2. Substitutes `[^tag]` via `normalize_match`: matched tags map to `dedup_key = f"url:{norm_url}"` (or `chunk:{canonical_id}`) and increment `citation_counter` sequentially (`[1]`, `[2]`, ...). **Unmatched tags are appended to `orphan_tags_detected` and returned verbatim (`L128-L129`)** so evaluation detects hallucinated citations!
    3. Collapses `[1][1]` -> `[1]`, normalizes inline LaTeX spacing, and enforces the `## {title}` heading.
  - **Step 3–4 (`L169-L203`):** Builds `## References` Markdown entries plus structured `citation_map[str(num)] = {number, title, url, chunk_id, snippet}` (`L187-L193`), then assembles `# {research_topic}\n\n{body}\n\n## References\n\n{refs}`.
  - **Step 5 (`L206-L211`):** Deletes the ephemeral Qdrant collection unless `state.retain_collection` is `True` (used by `eval/agent_harness.py` or debugging).

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 05 (The Six Graph Nodes & Two-Pass Citation Compiler)** in `DeepSearchLocal`. Walk me line-by-line through `agent/nodes/search.py`, `agent/nodes/synth.py`, `agent/nodes/reflect.py`, and `agent/nodes/compile.py`. Focus on: (1) why `search_scrape_node` records failed/rejected URLs in `scraped_urls` and interleaves candidates round-robin, (2) why `synthesis_loop` emits `section_sync` events and filters chunks below `0.15`, (3) how `compiler_node` handles 8-char truncated tags, URL deduplication, and unmatched orphan tags, and (4) why `retain_collection` exists. Quiz me on 3 subtle invariants afterwards.

### Self-Check Questions

1. **What happens in `search_scrape_node` if a scraped URL returns a 403 error, a CAPTCHA wall, or off-topic content?**
   <details>
   <summary>Answer</summary>
   It is skipped from <code>raw_documents</code>, the scraper keeps iterating <code>discovered_results</code> until <code>max_pages_to_scrape</code> readable pages are collected, and the failed/rejected URL is still added to <code>newly_scraped_urls</code> so later cyclic iterations do not re-attempt it.
   </details>

2. **Under what two conditions does `synthesis_loop` emit a `section_sync` progress event?**
   <details>
   <summary>Answer</summary>
   (1) When zero chunks pass the <code>min_rerank_score</code> (<code>0.15</code>) gate and a deterministic gap notice or sanitized prior draft replaces LLM generation (lines 272–279), and (2) when <code>sanitize_synthesized_section</code> strips leaked XML/prompt markers from the already-streamed draft (lines 371–385).
   </details>

3. **Why does `compiler_node` leave unmatched `[^tag]` markers in the compiled report instead of deleting them, and why does `chunk_lookup` also index `cid[:8]`?**
   <details>
   <summary>Answer</summary>
   Unmatched tags are preserved verbatim (lines 126–129) so automated citation evaluation exposes hallucinated or malformed citations instead of masking them. Indexing <code>cid[:8]</code> (lines 91–92) tolerates minor hash truncation of a real 12-char chunk ID by a 3B model.
   </details>
