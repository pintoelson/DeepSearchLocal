# Chapter 04 — LangGraph Cyclic State Machine, Multi-Provider LLM Client & Prompts

> **Progress:** `35% → 50%`  
> **Layer Role:** Defines the LangGraph Pregel topology (`StateGraph`), strongly-typed `ResearchState` channel reducers, unified streaming multi-provider `AgentLLM` abstraction, and XML-delimited prompt engineering tailored for 4,096-token 3B SLMs.  
> **Prerequisites:** [01_infra_and_config.md](./01_infra_and_config.md), [02_tools_and_mcp.md](./02_tools_and_mcp.md), [03_rag_engine.md](./03_rag_engine.md)  
> **Downstream Consumers:** [05_agent_nodes.md](./05_agent_nodes.md), [07_api_backend.md](./07_api_backend.md), [10_evaluation_suite.md](./10_evaluation_suite.md) (`DeepSearchAgentHarness`)

---

## 1. Conceptual References

- **Pregel Model & Context Budgeting Theory:** [agent/agent_jargon_explainer.md](../../agent/agent_jargon_explainer.md#L1-L135)

---

## 2. Ordered Reading Checklist

1. [agent/__init__.py](../../agent/__init__.py#L1-L14) — Package exports
2. [agent/state.py](../../agent/state.py#L1-L59) — `ResearchState` & channel reducers (`merge_url_sets`, `merge_section_contexts`)
3. [agent/graph.py](../../agent/graph.py#L1-L163) — `build_research_graph()` node wiring & `should_continue_research`
4. [agent/llm.py](../../agent/llm.py#L1-L573) — `contextvars` streaming hooks, `StructuredOutputParser`, `AgentLLM`, and test mocks
5. [agent/prompts/__init__.py](../../agent/prompts/__init__.py#L1-L30) — Prompt exports
6. [agent/prompts/planner_prompts.py](../../agent/prompts/planner_prompts.py#L1-L37) — Topic decomposition prompt
7. [agent/prompts/synth_prompts.py](../../agent/prompts/synth_prompts.py#L1-L150) — Grounded synthesis, coverage warnings, allowed tag whitelisting
8. [agent/prompts/reflect_prompts.py](../../agent/prompts/reflect_prompts.py#L1-L107) — Gap audit prompt & `partition_sections_for_reflection`

---

## 3. Graph Control Flow & Context Propagation

```mermaid
flowchart TD
    START((START)) --> Planner["planner<br/>_planner_step"]
    Planner --> Search["search_scrape<br/>_search_step"]
    Search --> Ingest["ingestion<br/>_ingest_step"]
    Ingest --> Synth["synthesis<br/>_synth_step"]
    Synth --> Reflect["reflection<br/>_reflect_step"]
    Reflect --> Cond{"should_continue_research()<br/>len(sections_to_revise) > 0<br/>AND iteration_count <= max_iterations"}
    Cond -- "True" --> Search
    Cond -- "False" --> Compile["compiler<br/>_compile_step"]
    Compile --> END((END))
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [agent/state.py](../../agent/state.py) (59 lines)

Defines the immutable-snapshot Pydantic state passed across LangGraph supersteps.

- **Named Channel Reducers** ([state.py](../../agent/state.py#L12-L35))
  - `merge_url_sets(existing, update)` (`L12-L14`): Unions `set[str]`. **Design Rationale ("Why"):** Using a named top-level function rather than `lambda a, b: a | b` avoids LangGraph `inspect.signature` / type-annotation resolution issues during `StateGraph(ResearchState)` compilation.
  - `merge_section_contexts(existing, update)` (`L17-L35`): Merges per-section Top-4 chunks across revision iterations. Notice `L27`: `[ *new_chunks, *merged.get(title, []) ]` places **newest-iteration chunks first** while keeping prior-iteration chunks deduplicated by `chunk_id` or `raw_content[:80]` (`L28-L33`) so retained citations from iteration 0 remain visible to post-hoc Ragas evaluation!
- **`ResearchState` Fields** ([state.py](../../agent/state.py#L38-L59))
  - Append reducers (`operator.add`): `search_queries` (`L44`), `executed_queries` (`L45`), `evidence_chunks` (`L47`).
  - Set/dict reducers: `scraped_urls` (`merge_url_sets`, `L46`), `section_contexts` (`merge_section_contexts`, `L48-L50`).
  - Overwrite channels (no `Annotated` reducer): `outline`, `raw_documents`, `sections`, `sections_to_revise`, `unresolved_gaps`, `iteration_count` (default `0`), `max_iterations` (default `2`), `final_report`, `citation_map`, `retain_collection` (default `False`).

---

### 4.2 [agent/graph.py](../../agent/graph.py) (163 lines)

Constructs and compiles the LangGraph cyclic `StateGraph`.

- **`build_research_graph(...)`** ([graph.py](../../agent/graph.py#L28-L163))
  - **Dependency Injection (`L28-L50`):** Accepts optional `llm`, `vector_store`, `retriever`, `reranker`, and `chunker` instances (defaulting to `AgentLLM()`, `EphemeralVectorStore()`, etc.), enabling both FastAPI production singletons and offline mock test doubles.
  - **Async Node Wrappers (`L55-L112`):** Every node is wrapped in `with langgraph_node_context(config):` so Arize Phoenix OpenTelemetry spans nest properly under the LangGraph node span. Five steps (`search_scrape`, `ingestion`, `synthesis`, `reflection`, `compiler`) emit `{"phase": "started"}` progress payloads directly in `graph.py`, while `planner_node` emits its own `started` progress internally.
  - **Conditional Routing (`should_continue_research`, `L129-L158`):**
    ```python
    has_revisions = len(state.sections_to_revise) > 0
    within_limits = state.iteration_count <= state.max_iterations
    ```
    **Invariants & Edge Cases:** When `max_iterations == 0`, `reflection_node` sees `0 >= 0` (`current_iter >= max_iterations`), skips the LLM audit, and clears `sections_to_revise = []`, so `has_revisions` is `False` and the graph routes straight to `compiler`. When `max_iterations == 1`, the first reflection increments `iteration_count` to `1`; `1 <= 1` passes once for a single revision cycle, then the second reflection sees `1 >= 1` and exits to `compiler`.

---

### 4.3 [agent/llm.py](../../agent/llm.py) (697 lines)

Provides async context propagation for SSE streaming, resilient JSON extraction, multi-provider HTTP transport, unified thinking-level control, and mock implementations.

- **Thinking Level Resolution** ([llm.py](../../agent/llm.py#L24-L82))
  - `_normalize_thinking_level(value)` (`L39-L50`) & `resolve_thinking_level(explicit, provider, model)` (`L53-L82`): Unifies thinking/reasoning control across providers via `THINKING_LEVEL` (`off|low|medium|high`, defaulting to `off`, or `low` for `gpt-oss*`), with legacy fallbacks to `OLLAMA_DISABLE_THINKING` and `OPENAI_REASONING_EFFORT`.

- **Async ContextVars for Out-of-Band Streaming** ([llm.py](../../agent/llm.py#L85-L149))
  - `StreamContext` (`L85-L92`): Frozen dataclass `(node, section, iteration, is_revision)` stored in `_stream_context_var` (`L95-L97`) and read via `get_stream_context()` (`L102-L104`).
  - `stream_context(...)` (`L108-L127`) & `progress_callback_context(...)` (`L131-L137`): `contextvars.ContextVar` scopes ensure tokens emitted inside `AgentLLM.agenerate` know which node/section/revision pass triggered them without polluting `BaseAgentLLM.agenerate` method signatures!
  - `emit_progress(payload)` (`L140-L149`) & `_invoke_token_callback(cb, token)` (`L172-L179`): Cleanly handle both sync and `async def` callbacks (or functions returning awaitables).

- **URL Normalization Helpers** ([llm.py](../../agent/llm.py#L152-L169))
  - `_resolve_openai_chat_url(base_url)` (`L152-L159`): Matches `r"/v\d+(beta)?(/|$)"` (`L157`) so Gemini's `/v1beta/openai` or RWTH-GPT's `/api/v1` receives `/chat/completions` directly without accidentally appending a duplicate `/v1`.
  - `_resolve_anthropic_messages_url(base_url)` (`L162-L169`): Ensures `/v1/messages` without double-appending `/v1` or `/messages`.

- **`StructuredOutputParser.extract_json(raw_text)`** ([llm.py](../../agent/llm.py#L182-L241))
  - Three-stage JSON recovery for small SLMs:
    1. Direct `json.loads(text)` (`L197-L200`).
    2. Regex extraction inside `` ```json ... ``` `` or `` ``` ... ``` `` fences (`L203-L209`); if fence body still fails `json.loads`, assigns `text = candidate` and falls through to stage 3.
    3. Outermost `{...}` or `[...]` slice (`L212-L239`)—choosing whichever delimiter opens earlier—plus trailing-comma cleanup via `re.sub(r",\s*([}\]])", r"\1", candidate)` (`L223`, `L235`).

- **`BaseAgentLLM` & `AgentLLM`** ([llm.py](../../agent/llm.py#L244-L645))
  - `BaseAgentLLM.generate` (`L260-L271`): Synchronous convenience wrapper using `asyncio.run(...)` (only safe outside an active asyncio event loop).
  - `AgentLLM.__init__` (`L282-L322`): Resolves `thinking_level` (`resolve_thinking_level`), timeouts (`OLLAMA_TIMEOUT` env default `120.0`s for `ollama`, `60.0`s otherwise), and default base URLs (`11434` for Ollama, `api.anthropic.com` for Anthropic, `api.openai.com/v1` otherwise).
  - **Context & Capability Probing (`L277-L397`):** `_fetch_ollama_show()` (`L350-L371`) queries Ollama `POST /api/show` (5s max timeout) and populates class-level `_context_length_cache` (`L278`, preferring explicit `num_ctx <N>` in `parameters` at `L324-L331` over `model_info["*.context_length"]` at `L333-L337`) and `_ollama_capabilities_cache` (`L279`, parsing `"capabilities"` via `_parse_ollama_capabilities` at `L343-L348`). `get_context_length()` (`L373-L383`) and `_supports_ollama_thinking()` (`L385-L397`) read from these caches.
  - **Provider Dispatch Inside `agenerate` (`L399-L645`):**
    - Wraps the entire call in `with llm_span(...) as span:` and calls `record_llm_result(...)` at `L638-L644` so Arize Phoenix gets prompt/completion/total token metrics across all providers.
    - **Ollama (`L423-L492`):** Reads cached `num_ctx`; if `cached_ctx > 4096`, passes `options.num_ctx = min(cached_ctx, 32768)` (`L436-L438`). Probes `_supports_ollama_thinking()` (falling back to `_KNOWN_THINKING_MODEL_PREFIXES` if unknown) and sets `payload["think"]` (`False` when `thinking_level == "off"`, level string for `gpt-oss*`, or `True` otherwise) (`L440-L449`), with a 1-time HTTP 400 retry without `"think"` (`L455-L458`). Uses `...get("content") or ""` (`L461`) to guard against `null` content, and parses NDJSON lines when streaming.
    - **Anthropic (`L494-L562`):** Extracts `role == "system"` messages into top-level `"system"` string (`L497-L511`), attaches `anthropic-version: 2023-06-01` and `x-api-key`, and handles SSE `message_start`, `message_delta`, and `content_block_delta` (`text_delta`) events.
    - **OpenAI-compatible (`L564-L636`):** Covers OpenAI, OpenRouter, vLLM, Gemini OpenAI endpoint, and RWTH-GPT; raises `max_tokens` to at least `3000` for `gpt-oss*` or when `thinking_level != "off"` (`L568-L571`), maps `thinking_level` to `reasoning_effort` (`L582-L586`), and strips/caches unsupported `reasoning_effort` on a 1-time HTTP 400 retry (`L595-L600`). Sets `stream_options: {"include_usage": True}` when streaming (`L587-L588`) and parses `data: ...` lines until `[DONE]`.

- **Test Doubles (`MockAgentLLM`, `StreamingMockAgentLLM`)** ([llm.py](../../agent/llm.py#L648-L697))
  - Record `call_history` and support dynamic `custom_handler(messages)`. `StreamingMockAgentLLM` splits the response by `" "` and emits word chunks through `token_callback`.

---

### 4.4 [agent/prompts/](../../agent/prompts/__init__.py)

Prompt engineering explicitly hardened against 3B SLM failure modes (citation hallucination, number drift, XML echoing, context overflow).

- **[planner_prompts.py](../../agent/prompts/planner_prompts.py) (37 lines):** Defines `PLANNER_SYSTEM_PROMPT` and `build_planner_user_prompt` (`L30-L37`) instructing the model to return strict JSON (`4–6` numbered `outline` items + `3–5` orthogonal `3–6` keyword `search_queries`) with no prose wrapper.
- **[synth_prompts.py](../../agent/prompts/synth_prompts.py) (150 lines):**
  - `SYNTH_SYSTEM_PROMPT` (`L7-L17`) & `SYNTH_REVISION_SYSTEM_PROMPT` (`L19-L28`): Forbid sequential citations (`[^1]`, `[1]`), forbid copying XML tag names as citations (`[^information_gaps]`, `[^evidence_coverage_warning]`), and demand explicit gap admission if evidence is absent.
  - `format_evidence_passages` (`L31-L56`): Formats each chunk as `[Chunk {cid}]: (Title: ... | Section: ... | Source: ...)\n{raw_content}`.
  - `format_coverage_warning` (`L59-L71`): Injects `<evidence_coverage_warning>` listing uncovered topic/section terms so the SLM does not fabricate numbers for missing entities.
  - `_format_allowed_citation_tags` (`L74-L77`), `build_synth_user_prompt` (`L80-L109`), & `build_synth_revision_user_prompt` (`L112-L150`): Print a deduplicated whitelist (`Allowed Citation Tags: [^abc123def456], ...`) inside `<instructions>` and format XML-delimited initial vs. revision synthesis user prompts.
- **[reflect_prompts.py](../../agent/prompts/reflect_prompts.py) (107 lines):**
  - `compute_reflect_batch_chars` (`L41-L53`): Non-Ollama gets `CLOUD_REFLECT_BATCH_CHARS = 40000`; Ollama subtracts `1500` overhead tokens from `context_length`, scales by `3.1` chars/token, and clamps to `[8000, 40000]`.
  - `partition_sections_for_reflection` (`L56-L80`) & `build_reflect_user_prompt` (`L83-L107`): Pack full-text sections into greedily sized batches without truncating section prose and assemble the batch gap-audit prompt.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 04 (LangGraph Core, `AgentLLM`, and Prompts)** in `DeepSearchLocal`. Read `agent/state.py`, `agent/graph.py`, `agent/llm.py`, and `agent/prompts/`. Walk me through: (1) how `ResearchState` reducers (`merge_url_sets`, `merge_section_contexts`) interact with `should_continue_research` and `max_iterations`, (2) how `contextvars` (`StreamContext`, `_progress_callback_var`) let `synthesis_loop` tag streamed tokens without changing `BaseAgentLLM.agenerate`, and (3) every provider branch in `AgentLLM.agenerate` (especially Ollama `/api/show` probing for `num_ctx` and `capabilities`, plus `THINKING_LEVEL` mapping). Quiz me on 3 edge cases afterwards.

### Self-Check Questions

1. **Why does `agent/state.py` define named functions (`merge_url_sets`, `merge_section_contexts`) instead of inline `lambda` expressions inside `Annotated[...]`?**
   <details>
   <summary>Answer</summary>
   Named functions have clean signatures and module metadata, preventing LangGraph's <code>inspect.signature</code> / schema compilation errors on lambda reducers.
   </details>

2. **When `max_iterations = 1`, how many times do `search_scrape`, `ingestion`, and `synthesis` run?**
   <details>
   <summary>Answer</summary>
   Twice (initial pass at <code>iteration_count=0</code>, plus 1 revision pass at <code>iteration_count=1</code>). After pass 0, <code>reflection_node</code> increments <code>iteration_count</code> to <code>1</code>; <code>should_continue_research</code> checks <code>1 <= 1</code> (True) and loops once; on the second reflection pass, <code>1 >= 1</code> skips the LLM audit and routes to <code>compiler</code>.
   </details>

3. **Why does `AgentLLM` probe Ollama `/api/show` for `"thinking"` capability before setting `"think": False`, and how does `compute_reflect_batch_chars` use `get_context_length()`?**
   <details>
   <summary>Answer</summary>
   Sending <code>"think": False</code> to non-thinking Ollama models can cause HTTP 400 errors, so <code>_supports_ollama_thinking()</code> caches <code>capabilities</code> from <code>/api/show</code> and only sends <code>think</code> for thinking-capable models (defaulting to <code>THINKING_LEVEL=off</code> so hidden chain-of-thought doesn't exhaust <code>num_predict</code> or corrupt JSON). Meanwhile, <code>get_context_length()</code> inspects Ollama's <code>/api/show</code> so <code>compute_reflect_batch_chars</code> scales reflection batch sizes safely between <code>8,000</code> and <code>40,000</code> chars.
   </details>
