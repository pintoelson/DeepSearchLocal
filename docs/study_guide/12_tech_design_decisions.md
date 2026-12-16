# Chapter 12 — Full-Stack Technology Design Decisions & Trade-Offs

> **Progress:** `Architecture & Tech Stack Defense` (Companion to [`00_INDEX.md`](./00_INDEX.md) and Chapters `01` → `11`)  
> **Layer Role:** Explains *why* every major technology in DeepSearch-Local was chosen over its realistic alternatives, grounded in the project's 6 GB VRAM ceiling, 4,096-token context window, local-first cost model, and security/isolation invariants.  
> **How to Read This File:** Read this either right after [`00_INDEX.md`](./00_INDEX.md) to understand the engineering bets before reading code, or after Chapter `11` to prepare for **architecture reviews and technical interviews**.

---

## 1. The Four Non-Negotiable System Constraints

Every technology choice in this repository traces back to four hard engineering constraints documented in [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L11-L14) and enforced across the codebase:

```mermaid
flowchart LR
    C1["1. 6,144 MiB VRAM Ceiling<br/>(RTX 3050 Laptop)"] --> D1["3B Q4_K_M SLM (~2.8-3.2 GB)<br/>CPU-only ONNX RAG<br/>QLoRA NF4 + paged_adamw_8bit"]
    C2["2. 4,096-Token KV-Cache Cap<br/>(num_ctx=4096)"] --> D2["Section-by-section synthesis<br/>Dynamic reflect batching<br/>XML prompts + think: False"]
    C3["3. Zero Recurring Cloud Cost<br/>(+ Cloud Escape Hatch)"] --> D3["Local Ollama + DDG + SQLite Phoenix<br/>Unified AgentLLM overrides<br/>Cloud judge only for Ragas/Synth"]
    C4["4. Ephemeral Isolation & Safety<br/>(Local Host Protection)"] --> D4["Per-session Qdrant collections<br/>DNS/Redirect SSRF validation<br/>Two-pass [^chunk_id] -> [1] compiler"]
```

1. **6 GB VRAM Segregation:** With 6,144 MiB total GPU memory shared with display/OS overhead, inference targets **~2.8–3.2 GB VRAM** and QLoRA training targets **~4.8–5.4 GB VRAM** ([`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L90-L91), [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L175)). Every embedding, BM25, and cross-encoder model is therefore pinned to **CPU ONNX Runtime** so GPU memory is never contested.
2. **4,096-Token Context Budget:** Small Language Models (1.5B–3B) lose instruction adherence and inflate KV-cache VRAM beyond 4K tokens. Prompts are modularized per section (`top_n=4` chunks), reflection is batched dynamically to fit `num_ctx`, and reasoning token overhead is suppressed where needed.
3. **Local-First with Optional Cloud Interop:** Default runtime runs completely locally (`Ollama` + `Qdrant` + `DuckDuckGo` + `Arize Phoenix` SQLite + JSON sessions), while [`AgentLLM`](../../agent/llm.py#L214-L250) and [`ResearchRequest`](../../api/routes/research.py#L46-L58) allow per-request overrides to OpenRouter, OpenAI, or Anthropic for A/B benchmarking or hybrid workflows.
4. **Defense-in-Depth & Ephemeral State:** Untrusted web URLs are validated against private/loopback/metadata CIDRs at DNS and redirect hops; scraped chunks live inside throwaway `session_{timestamp}_{session_id}` Qdrant collections deleted at compile time.

---

## 2. Plane 1 — Infrastructure, Packaging & Configuration

### 2.1 `uv` + PEP 735 `[dependency-groups]` + `hatchling`

- **Role & Anchors:** Manages deterministic virtualenvs, lockfile resolution ([`uv.lock`](../../uv.lock)), wheel packaging across 7 top-level packages (`agent`, `mcp_server`, `rag`, `api`, `finetuning`, `eval`, `telemetry`), and split dependency groups (`finetuning`, `eval`, `dev`) in [`pyproject.toml`](../../pyproject.toml#L1-L70).
- **Why Chosen:** Separating heavy CUDA training wheels (`torch`, `bitsandbytes`, `peft`, `trl`, `gguf`) and evaluation packages (`ragas`, `langchain-openai`) into `[dependency-groups]` ([`pyproject.toml`](../../pyproject.toml#L33-L55)) keeps core inference installs fast and lightweight, while `hatchling` builds all 7 modules cleanly without forcing a nested `src/` directory.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **`pip` + `requirements*.txt`** | Slow dependency resolution, no unified cross-platform lockfile, manual coordination across core/dev/eval/finetuning splits. |
| **Poetry** | Slower solver and historically non-standard `tool.poetry` table; PEP 735 `[dependency-groups]` in `uv` matches modern Python packaging standards directly. |
| **Conda / Mamba** | Heavy environment activation overhead and awkward mixing with PyPI-only LLM wheels (`fastembed`, `langgraph`, `arize-phoenix`, `ragas`). |

- **Repo Quirk & Guard:** Standard `pip install -e .[dev]` does not read PEP 735 `[dependency-groups]`; contributors must use `uv sync --group <name>` (or a PEP 735-aware installer). Also, `pyproject.toml` pins `asyncio_mode = "auto"` ([`pyproject.toml`](../../pyproject.toml#L68-L70)) so async tests run cleanly without boilerplate decorators.
- **Migration Trigger:** If distributing standalone pre-built Python binaries for non-developer end users without `uv` installed, package the backend via PyInstaller/Nuitka inside the Tauri bundle.

---

### 2.2 Pydantic v2 + `python-dotenv` & Docker Compose (Qdrant)

- **Role & Anchors:** Runtime configuration via [`.env.example`](../../.env.example#L1-L52) loaded by `load_dotenv()` in [`api/main.py`](../../api/main.py#L17) and [`eval/ragas_adapters.py`](../../eval/ragas_adapters.py#L19), typed state/API schemas via Pydantic v2 (`ResearchState`, `ResearchRequest`, `SessionRecord`), and single-service containerization in [`docker-compose.yml`](../../docker-compose.yml#L1-L17).
- **Why Chosen:** Docker Compose is scoped *only* to Qdrant (`qdrant/qdrant:v1.17.0`), rather than containerizing FastAPI, Ollama, or Phoenix. Keeping Python, Ollama, and Tauri native on the host preserves direct GPU/CUDA passthrough and zero-latency local file access (`data/sessions/`, `data/phoenix.db`), while isolating the C++/Rust vector engine in a reproducible container with persistent volume mapping (`./data/qdrant_storage:/qdrant/storage`).

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Containerize entire stack in Docker** | Adds GPU NVIDIA Container Toolkit friction on laptops, complicates Ollama model caching, and breaks Tauri's native `uvicorn` process supervision. |
| **Qdrant `:memory:` mode exclusively** | Blocks external inspection by `ServiceManager` ([`api/service_manager.py`](../../api/service_manager.py#L54-L60)), multi-process eval scripts, and cross-run debugging (`retain_collection=True`). |
| **Hydra / OmegaConf for all config** | Overkill for flat endpoint/key overrides; `.env` + Pydantic `BaseModel` validation is transparent and standard for Next.js + FastAPI stacks. |

- **Repo Quirk & Guard:** [`EphemeralVectorStore`](../../rag/vector_store.py#L50-L65) automatically falls back to `QdrantClient(location=":memory:")` if Docker Qdrant (`localhost:6333`) is unreachable, so unit tests and offline demos never crash. Note also in [`.env.example`](../../.env.example#L9) that `VLLM_BASE_URL` defaults to port `8000`, colliding with FastAPI's `API_PORT=8000` if both run locally without overriding one port.
- **Migration Trigger:** Move from `.env` + Docker Compose to Kubernetes/Helm + managed secrets only if deploying as a multi-tenant cloud service.

---

## 3. Plane 2 — Local Inference, Model Selection & LLM Abstraction

### 3.1 Ollama + `Q4_K_M` GGUF + `Modelfile`

- **Role & Anchors:** Primary local inference runtime serving the merged fine-tuned model (`deepsearch-3b:latest`) on `:11434`, configured by [`Modelfile`](../../Modelfile#L1-L27) (`num_ctx 4096`, `temperature 0.2`, ChatML stop tokens) and queried via [`AgentLLM`](../../agent/llm.py#L214-L360).
- **Why Chosen:** Built on `llama.cpp`, Ollama excels at **single-user consumer GPU execution**: it loads `Q4_K_M` GGUF quantized 3B weights plus a 4,096-token KV cache into **~2.8–3.2 GB VRAM** ([`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L175)), supports partial CPU layer offloading automatically if another desktop app claims VRAM, and exposes a single `Modelfile` contract bundling weights, ChatML Jinja template, stop tokens, and sampling defaults.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **vLLM** | Built for high-throughput multi-user continuous batching; pre-allocates huge paged KV-cache pools and targets server GPUs ($\ge 16$ GB VRAM, [`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L176)), leaving little headroom on a 6 GB laptop GPU. (Supported optionally via OpenAI-compatible mode.) |
| **Raw `llama.cpp` (`llama-server`)** | Requires manual binary compilation, model file path flags, and custom process/template management; Ollama wraps `llama.cpp` with `/api/tags`, `/api/show`, and zero-friction model registry UX. |
| **HuggingFace `transformers` (`pipeline`)** | No native GGUF `Q4_K_M` inference path, higher Python/PyTorch RAM/VRAM overhead, and noticeably slower token/s generation on consumer GPUs without `llama.cpp` CUDA kernels. |

- **Repo Quirks & Guards:**
  1. **Dynamic `num_ctx` Introspection:** [`AgentLLM.get_context_length()`](../../agent/llm.py#L252-L294) queries Ollama `/api/show` to parse `num_ctx` from `parameters` or `model_info.*.context_length` and caches it (clamped at `_MAX_OLLAMA_NUM_CTX = 32768`, [`agent/llm.py`](../../agent/llm.py#L217-L335)), feeding [`compute_reflect_batch_chars`](../../agent/nodes/reflect.py#L12) so reflection batches never silently truncate.
  2. **Thinking-Token Guard:** For `qwen3.5*` models, [`AgentLLM.agenerate()`](../../agent/llm.py#L336-L340) injects `"think": False` (controlled by `OLLAMA_DISABLE_THINKING`) so hidden chain-of-thought tokens do not exhaust `num_predict` or `4096` context budgets.
  3. **Explicit Stop Tokens:** Both [`Modelfile`](../../Modelfile#L23-L24) and per-request `options.stop` ([`agent/llm.py`](../../agent/llm.py#L330)) enforce `"<|im_end|>"` and `"<|endoftext|>"` to prevent ChatML turn-bleed.
- **Migration Trigger:** Switch default serving to **vLLM** or **SGLang** when deploying on dedicated $\ge 16\text{–}24$ GB server GPUs requiring parallel multi-agent fan-out (`future_works.md` Idea B).

---

### 3.2 `Qwen2.5-3B-Instruct` (3B SLM) vs. Larger/Cloud Models

- **Role & Anchors:** Default base model for QLoRA fine-tuning ([`finetuning/configs/qlora_3b_rtx3050.yaml`](../../finetuning/configs/qlora_3b_rtx3050.yaml#L7)) and local runtime inference (`deepsearch-3b:latest`).
- **Why Chosen:** A 3B model is the **sweet spot on 6 GB VRAM**: in `Q4_K_M`, weights take ~1.9–2.1 GB, leaving ~1 GB for a 4,096-token KV cache plus ~2.8 GB safety margin for display compositors and CUDA context, while still retaining strong instruction following, JSON schema compliance, and clean ChatML tokenization.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **7B / 8B models (e.g., Llama-3.1-8B / Qwen2.5-7B)** | `Q4_K_M` weights alone consume ~4.7–5.0 GB; adding a 4K KV cache pushes past 6 GB into PCIe CPU-layer offloading, collapsing tokens/sec and making QLoRA training impossible on 6 GB VRAM. |
| **1.5B models** | Fits even more easily, but degrades noticeably on multi-constraint citation rules (`[^chunk_id]`) and gap-reflection JSON accuracy. |
| **Cloud Frontier Models Only (GPT-4o / Claude / Gemini)** | Violates zero recurring cost, offline/local privacy, and the core engineering thesis of matching cloud structural/citation quality via specialization. |

- **Migration Trigger:** Upgrade base weights to 7B/8B `Q4_K_M` when targeting 12 GB+ GPUs, or route only `planner_node` / `reflection_node` to a frontier model while keeping synthesis local ([`future_works.md`](../../future_works.md#L18-L29)).

---

### 3.3 Custom `AgentLLM` (`httpx`) vs. LangChain `ChatOllama`

- **Role & Anchors:** Unified async client in [`agent/llm.py`](../../agent/llm.py#L214-L566) supporting `ollama`, OpenAI-compatible (`/v1/chat/completions`), Anthropic (`/v1/messages`), plus deterministic [`MockAgentLLM`](../../agent/llm.py#L517-L538) and [`StreamingMockAgentLLM`](../../agent/llm.py#L541-L566).
- **Why Chosen:** Direct `httpx.AsyncClient` requests give exact control over Ollama's `/api/chat` NDJSON stream, `/api/show` introspection, `think: False`, `ContextVar`-scoped [`StreamContext`](../../agent/llm.py#L24-L67) metadata (`node`, `section`, `iteration`, `is_revision`), and unified OpenInference span recording ([`llm_span`](../../agent/llm.py#L308-L313)) without fighting LangChain wrapper version churn.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **`langchain-ollama` (`ChatOllama`) + `langchain-openai`** | Harder to inject Ollama-specific fields (`think: False`, `/api/show` caching), adds heavier callback machinery for section-tagged token streaming, and couples provider routing to multiple LangChain partner packages. |
| **Official `ollama` Python SDK only** | Lock-in to Ollama protocol; cannot switch seamlessly to OpenRouter, OpenAI, Anthropic, or vLLM from the UI `ProviderModal`. |

- **Migration Trigger:** Introduce a `ModelRegistry` mapping per-node `BaseAgentLLM` instances (`planner_llm`, `synth_llm`, `reflect_llm`) when implementing hybrid tiered routing ([`future_works.md`](../../future_works.md#L76-L78)).

---

## 4. Plane 3 — Fine-Tuning, Distillation & Model Export

### 4.1 4-Bit NF4 QLoRA (`bitsandbytes` + `peft` + `trl`)

- **Role & Anchors:** Trains the 3B domain-specialized adapter inside 6 GB VRAM using [`finetuning/configs/qlora_3b_rtx3050.yaml`](../../finetuning/configs/qlora_3b_rtx3050.yaml#L1-L65) and [`finetuning/train_qlora.py`](../../finetuning/train_qlora.py#L1-L90).
- **Why Chosen:** Full FP16 fine-tuning of a 3B model requires ~6 GB for weights alone plus ~18+ GB for gradients and AdamW states. QLoRA compresses base weights to **~1.5 GB** via 4-bit NormalFloat (`nf4`) + double quantization (saving ~0.37 bits/param, [`qlora_3b_rtx3050.yaml`](../../finetuning/configs/qlora_3b_rtx3050.yaml#L14-L17)), computes in `bfloat16` with PyTorch native `sdpa` attention, uses `paged_adamw_8bit` to spill optimizer spikes to system RAM, and enables gradient checkpointing with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ([`train_qlora.py`](../../finetuning/train_qlora.py#L27)).

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Full Fine-Tuning (FP16/BF16)** | Exceeds 6 GB VRAM by >4x; requires multi-GPU or ≥24 GB cloud VRAM. |
| **Standard 16-bit LoRA** | Base model weights alone occupy ~6 GB in BF16, leaving zero VRAM for activations, LoRA adapters, or logits. |
| **`flash_attention_2` + `adamw_torch`** | `flash-attn` requires fragile CUDA C++ wheel compilation; `sdpa` uses PyTorch's built-in Flash/MemoryEfficient kernels cleanly, and `adamw_torch` lacks CPU paging on OOM spikes. |

- **Repo Quirks & Guards:**
  1. **Logits Buffer Budgeting:** [`qlora_3b_rtx3050.yaml`](../../finetuning/configs/qlora_3b_rtx3050.yaml#L53-L56) sets `max_seq_length: 1024` as the safe RTX 3050 training default (keeping the cross-entropy logits tensor for Qwen's large vocab under ~620 MB), paired with `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 4`.
  2. **All-7 Linear Projections:** LoRA targets all attention + MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `r=16`, `lora_alpha=32`) to maximize structured JSON and citation behavior adaptation.
  3. **Transformers 4.x/5.x Compatibility:** [`resolve_warmup_kwargs()`](../../finetuning/train_qlora.py#L74-L89) inspects `TrainingArguments.__init__` dynamically to map `warmup_ratio` vs `warmup_steps`.
- **Migration Trigger:** Move to `max_seq_length: 2048–4096` or DPO/GRPO preference tuning when training on ≥16 GB VRAM GPUs.

---

### 4.2 Frontier Distillation (`generate_synthetic_data.py`), `-100` Masking & CPU Merge → GGUF

- **Role & Anchors:** Generates synthetic ChatML trajectories via frontier cloud APIs across 4 agent tasks ([`deepsearch_local_prd.md`](../../deepsearch_local_prd.md#L92-L96)), masks non-assistant tokens with `-100` in [`finetuning/dataset.py`](../../finetuning/dataset.py#L1-L15), and merges LoRA weights into FP16 on **CPU** before converting to GGUF in [`finetuning/merge_and_export.py`](../../finetuning/merge_and_export.py#L1-L100).
- **Why Chosen:**
  - **Completion-only (`-100`) loss masking** prevents the 3B model from wasting capacity memorizing long `<evidence_passages>` system/user prompts, focusing 100% of gradient updates on JSON syntax, query planning, and `[^chunk_id]` grounded prose.
  - **CPU `bfloat16` merging** (`device="cpu"`, ~6 GB system RAM) avoids 6 GB GPU OOM during `W = W_0 + (alpha/r)(B @ A)`, and GGUF export (`Q4_K_M`) targets `llama.cpp`/Ollama directly without requiring GPU quantization passes like AWQ/GPTQ.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Manual trajectory annotation** | Prohibitive time cost to author 3,000–5,000 multi-turn tool/citation trajectories; synthetic frontier distillation costs ~$5–$15 once. |
| **Full-sequence SFT loss (no `-100` mask)** | Dilutes gradients across thousands of system prompt tokens and increases prompt-echo hallucinations. |
| **AWQ / GPTQ export** | Optimized for vLLM/ExLlama GPU serving rather than Ollama's `llama.cpp` GGUF ecosystem, and requires calibration datasets. |

- **Migration Trigger:** Add rejection sampling or online DPO/ORPO over failed Ragas/citation trajectories once an initial SFT checkpoint is established.

---

## 5. Plane 4 — Agentic Control Plane

### 5.1 LangGraph (`StateGraph` + Pydantic `ResearchState` Reducers)

- **Role & Anchors:** Orchestrates the 6-node cyclic research workflow (`planner` → `search_scrape` → `ingestion` → `synthesis` → `reflection` ↺ `compiler`) in [`agent/graph.py`](../../agent/graph.py#L28-L163) backed by typed state and custom reducers in [`agent/state.py`](../../agent/state.py#L12-L59).
- **Why Chosen:** Deep research is inherently **cyclic** (search → synthesize → reflect on gaps → search again). LangGraph models cycles natively with conditional edges (`should_continue_research`), enforces typed Pydantic state transitions, supports custom channel reducers (`operator.add`, [`merge_url_sets`](../../agent/state.py#L12-L14), [`merge_section_contexts`](../../agent/state.py#L17-L35)), and emits per-node state updates via `astream(..., stream_mode="updates")` for SSE UI progress—while automatically integrating with OpenInference LangChain instrumentation.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Plain Python `while` loop** | Ad-hoc state mutation, no built-in node-boundary streaming (`updates`), harder to evolve into parallel `Send` subgraphs or checkpointing later. |
| **CrewAI** | Roleplay-heavy multi-agent abstractions introduce verbose prompt overhead that burns 4,096-token SLM context and weakens deterministic control over exact RAG retrieval and loop bounds. |
| **AutoGen** | Conversation-centric turn-taking causes chat-history bloat and unpredictable termination with 3B models; hard to guarantee strict 6 GB sequential execution. |

- **Repo Quirks & Guards:**
  1. [`merge_url_sets`](../../agent/state.py#L12-L14) exists as a named function rather than an inline lambda because LangGraph inspects reducer signatures cleanly without `inspect.signature` edge-case issues.
  2. [`should_continue_research`](../../agent/graph.py#L129-L149) checks `state.sections_to_revise` AND `state.iteration_count <= state.max_iterations` (`0..5` bounded in [`ResearchRequest`](../../api/routes/research.py#L50)) so reflection loops always terminate deterministically.
- **Migration Trigger:** Introduce LangGraph `Send` map-reduce subgraphs and separate `OrchestratorState`/`SubResearchState` schemas when scaling to multi-worker/frontier setups ([`future_works.md`](../../future_works.md#L32-L40), [`future_works.md`](../../future_works.md#L80-L82)).

---

### 5.2 Section-by-Section Synthesis & Two-Pass Citation Compiler

- **Role & Anchors:** Sequential per-section RAG + generation in [`synthesis_loop`](../../agent/nodes/synth.py#L144-L230), strict `[Chunk <id>]:` XML prompting in [`agent/prompts/synth_prompts.py`](../../agent/prompts/synth_prompts.py#L7-L70), and deterministic two-pass resolution in [`compiler_node`](../../agent/nodes/compile.py#L66-L150).
- **Why Chosen:**
  - **Sequential Section Loop:** Drafting one outline section at a time with `top_n=4` chunks keeps every LLM call well inside 4,096 tokens and prevents concurrent Ollama KV-cache thrashing on 6 GB VRAM.
  - **Two-Pass Citations (`[^chunk_id]` → `[1]`):** 3B SLMs frequently miscount or hallucinate sequential reference numbers (`[1], [2], [3]`) across multi-section loops. By forcing the SLM to copy exact 12-char SHA-256 `[^chunk_id]` tags directly from `[Chunk <id>]:` headers and deferring sequential numbering + URL deduplication (`_normalize_reference_url`) to deterministic Python in `compiler_node`, **citation arithmetic hallucination is eliminated**.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Single-shot full-report generation** | Overflows 4,096-token context, blurs retrieval relevance across unrelated sections, and drops detail on long topics. |
| **Single-pass `[1], [2]` numbering by the LLM** | Small models lose global counter state across sections/revisions and silently renumber or invent URLs. |
| **Free-form ReAct tool-calling loop** | 3B SLMs spend excessive tokens formatting tool turns and often stall or loop; separating `planner` → `search_scrape` → `ingestion` → `synthesis` makes tool execution deterministic. |

- **Repo Quirk & Guard:** [`compiler_node`](../../agent/nodes/compile.py#L126-L129) intentionally **leaves unmatched `[^tag]` markers untouched** (while also indexing 8-char prefixes at [`L91-L92`](../../agent/nodes/compile.py#L91-L92)) rather than silently deleting them, so Ragas/deterministic evals expose citation hallucinations honestly.
- **Migration Trigger:** Parallelize independent sections using `asyncio` / `Send` only when backed by cloud APIs or multi-slot vLLM servers.

---

## 6. Plane 5 — Tool Layer & Security

### 6.1 Dual In-Process Python + Standalone MCP Server (`stdio` / `sse`)

- **Role & Anchors:** LangGraph calls [`web_search`](../../mcp_server/tools/search.py#L1-L60) and [`fetch_page_markdown`](../../mcp_server/tools/scraper.py#L1-L60) directly in-process, while [`mcp_server/server.py`](../../mcp_server/server.py#L12-L92) wraps the exact same functions in Anthropic's `MCPServer` over `stdio` (Claude Desktop/Cursor) or `sse` (`:8001`).
- **Why Chosen:** Calling tools in-process avoids JSON-RPC serialization and subprocess startup latency during tight agent loops, while the standalone MCP wrapper provides zero-duplication external interoperability.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **MCP subprocess for every internal tool call** | Unnecessary IPC/serialization overhead and failure surface for internal LangGraph nodes running in the same Python process. |
| **Custom REST microservice for search/scrape** | Extra daemon to manage and health-check; violates lightweight local UX. |

- **Migration Trigger:** Run tools over networked MCP/A2A only when isolating untrusted third-party tool plugins or scaling specialized domain agents ([`future_works.md`](../../future_works.md#L55-L61)).

---

### 6.2 DuckDuckGo (`ddgs`) + SearXNG/Tavily Fallback, Trafilatura + SSRF Guard

- **Role & Anchors:** Search resilience in [`mcp_server/tools/search.py`](../../mcp_server/tools/search.py#L1-L60), HTML-to-Markdown extraction via `trafilatura` with `BeautifulSoup4` fallback in [`mcp_server/tools/scraper.py`](../../mcp_server/tools/scraper.py#L1-L60), and pre-fetch/per-redirect IP verification in [`mcp_server/tools/ssrf.py`](../../mcp_server/tools/ssrf.py#L18-L150).
- **Why Chosen:**
  - **DuckDuckGo (`ddgs`)** gives zero-API-key, zero-cost web search out of the box; exponential backoff + optional **SearXNG / Tavily** fallback prevents DDG rate-limiting from stalling benchmarks.
  - **Trafilatura + BS4 (`httpx`)** extracts clean article Markdown in milliseconds using negligible RAM, stripping boilerplate tags (`script`, `nav`, `footer`, `aside`, `iframe`) and enforcing a 5 MB download cap (`MAX_DOWNLOAD_BYTES`, [`scraper.py`](../../mcp_server/tools/scraper.py#L26)).
  - **SSRF Guard (`validate_url_ssrf` + `safe_fetch_with_redirect_check`)** protects local co-located services (`Qdrant :6333`, `Ollama :11434`, `Phoenix :6006`, host loopback) if a malicious web page redirects to `127.0.0.1`, RFC 1918 private subnets, IPv4-mapped IPv6 (`::ffff:127.0.0.1`), or `169.254.0.0/16` metadata endpoints.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Paid-only Search APIs (Tavily / Serper)** | Breaks zero-recurring-cost local-first default; kept purely as an optional fallback in `.env`. |
| **Playwright / Puppeteer / Selenium** | Launches Chromium processes consuming hundreds of MBs to >1 GB RAM and seconds per page, slowing scraping and risking host RAM pressure alongside Qdrant + Ollama. |
| **Raw `httpx` without DNS/redirect SSRF check** | Exposes local Ollama/Qdrant/host services to 302-redirect SSRF attacks from untrusted search results. |

- **Migration Trigger:** Add an optional headless renderer (or arXiv/PDF tool) as a targeted fallback for JS-heavy SPAs or academic PDFs.

---

## 7. Plane 6 — CPU-Offloaded Dynamic Hybrid RAG

### 7.1 Qdrant (Ephemeral Collections + Server-Side RRF `k=60`)

- **Role & Anchors:** Manages per-session collections (`session_{timestamp}_{session_id}`) with named dense (`384d Cosine`) and sparse (`bm25` with `Modifier.IDF`) vectors in [`rag/vector_store.py`](../../rag/vector_store.py#L22-L120), executing server-side `Prefetch` + Reciprocal Rank Fusion (`rrf_k=60`) in [`rag/hybrid_retriever.py`](../../rag/hybrid_retriever.py#L16-L80).
- **Why Chosen:** DeepSearch-Local needs **both** semantic recall (dense embeddings) and exact lexical matching for identifiers/acronyms/model names like `Q4_K_M` or `bge-reranker-base` (sparse BM25). Qdrant stores both vector types in one collection, runs RRF fusion natively on the database server (avoiding custom Python BM25 index synchronization), and isolates each research run inside a disposable collection deleted by `compiler_node`.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Chroma** | Historically lacked native sparse vector + server-side RRF hybrid fusion in one engine, requiring manual Python `rank_bm25` alignment. |
| **FAISS** | Dense-only index library; no built-in payload filtering, no native sparse BM25 + RRF, and no HTTP/gRPC server for multi-process inspection. |
| **PostgreSQL + `pgvector`** | Heavier relational schema/extension setup just for throwaway 5-minute research collections that get dropped at compile time. |

- **Repo Quirk & Guard:** [`HybridRetriever.retrieve()`](../../rag/hybrid_retriever.py#L30-L80) supports `mode` = `"hybrid"`, `"dense_only"`, or `"sparse_only"` specifically so [`eval/run_retrieval_benchmark.py`](../../eval/run_retrieval_benchmark.py) can run apples-to-apples ablation studies on the exact same Qdrant collection.
- **Migration Trigger:** Retain long-lived named collections (instead of dropping in `compiler_node`) if adding a local persistent knowledge base / PDF library agent ([`future_works.md`](../../future_works.md#L60)).

---

### 7.2 FastEmbed ONNX (CPU) + `bge-small-en-v1.5` + `bge-reranker-base` + Recursive Markdown Chunking

- **Role & Anchors:** CPU-only ONNX Runtime inference for dense embeddings (`BAAI/bge-small-en-v1.5`, 384d) and sparse BM25 (`Qdrant/bm25`) in [`CPUEmbeddingPipeline`](../../rag/embeddings.py#L12-L80), CPU cross-encoder reranking (`BAAI/bge-reranker-base`, top-15 → top-4 with sigmoid normalization) in [`CrossEncoderReranker`](../../rag/reranker.py#L15-L80), and heading-aware splitting (`512` tokens, `64` overlap) in [`RecursiveMarkdownChunker`](../../rag/chunking.py#L11-L120).
- **Why Chosen:**
  - **FastEmbed (ONNX Runtime):** Executes quantized/optimized ONNX graphs strictly on CPU, eliminating PyTorch CUDA context overhead and protecting 100% of the 6 GB VRAM for the SLM.
  - **384d `bge-small` + `bge-reranker-base`:** `bge-small` keeps vector memory tiny and CPU embedding fast; the heavier cross-encoder only scores the **top-15** fused candidates down to **top-4**, giving high precision without quadratic CPU cost.
  - **Recursive Markdown Chunking (`512`/`64`) + Breadcrumbs:** Preserves `#`–`######` heading paths inside `embedding_text` (`[Context: ...]`) and generates deterministic SHA-based `chunk_id`s—avoiding the slow N-sentence embedding overhead of semantic chunking during live scraping.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **PyTorch `SentenceTransformer` on GPU** | Allocates CUDA memory + context alongside Ollama, risking OOM on 6 GB VRAM during synthesis. |
| **Cloud Embedding APIs (`text-embedding-3-small`)** | Adds network latency and per-token cost for every scraped web page; breaks offline/local execution. |
| **Semantic / Embedding-Based Chunking** | Requires embedding every sentence just to find split boundaries, multiplying CPU ingestion latency on multi-page scrapes. |

- **Repo Quirk & Guard:** Notice `sentence-transformers` remains in [`pyproject.toml`](../../pyproject.toml#L24) for compatibility/benchmarking, while live RAG uses `fastembed` exclusively. [`RecursiveMarkdownChunker.count_tokens()`](../../rag/chunking.py#L64-L72) also falls back cleanly to `len(text) // 4` if `AutoTokenizer` cannot load offline.
- **Migration Trigger:** Move embeddings/reranker to GPU only on ≥16 GB systems or dedicated retrieval workers.

---

## 8. Plane 7 — Observability & Evaluation

### 8.1 Embedded Arize Phoenix (SQLite) + OpenInference / OpenTelemetry

- **Role & Anchors:** Manages an in-process/embedded Phoenix UI & OTLP collector on `:6006` backed by local SQLite (`data/phoenix.db`) in [`TelemetryManager`](../../telemetry/manager.py#L55-L100), auto-instrumenting LangGraph via `openinference-instrumentation-langchain` plus custom spans for retrieval, reranking, embeddings, and `AgentLLM` calls.
- **Why Chosen:** Provides full LLM-native DAG traces, token throughput, latency breakdown, and embedding space views with **zero Docker containers, zero cloud accounts, ~150 MB RAM**, and **fail-open** behavior (`HAS_PHOENIX` guard and `_last_error` capture ensure telemetry failures never crash research runs).

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **LangSmith** | SaaS cloud lock-in; sends proprietary research prompts/documents off-machine and requires an API key. |
| **Langfuse (self-hosted)** | Requires extra Docker containers (Postgres, ClickHouse/Redis/Web), bloating laptop RAM beyond the 16 GB budget. |
| **Plain structured `logging` only** | Cannot visualize nested LangGraph iterations, token counts per node, or deep-link directly from the UI `TopBar` / Tauri window (`open_phoenix_window`). |

- **Migration Trigger:** Point `PHOENIX_SQL_DATABASE_URL` or OTLP exporter to an external Postgres-backed collector in multi-user production deployments.

---

### 8.2 Section-Level Ragas + Deterministic Metrics (`eval/`)

- **Role & Anchors:** Custom Ragas LLM judge adapter (`RWTH-GPT` → `Gemini` → `OpenRouter`) + CPU `FastEmbedRagasEmbeddings` in [`eval/ragas_adapters.py`](../../eval/ragas_adapters.py#L1-L60), section-level `Faithfulness` / `AnswerRelevancy` / `ContextPrecisionWithoutReference` + composite scoring in [`eval/ragas_evaluator.py`](../../eval/ragas_evaluator.py#L12-L90), and deterministic JSON/citation verification in [`eval/metrics.py`](../../eval/metrics.py#L15-L80).
- **Why Chosen:**
  - **Section-level Ragas** evaluates each drafted section against its actual `section_contexts` chunks (avoiding whole-report context truncation bias) and reuses the local CPU FastEmbed pipeline so evaluation adds **zero GPU VRAM**.
  - **Deterministic metrics** (`extract_json_payload`, `evaluate_tool_calling`, `citation_precision`, `unmatched_citations`) catch exact syntactic/grounding failures (like orphan `[^tag]` hallucinations) cheaply and deterministically even in `--no-ragas` offline CI runs.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **BLEU / ROUGE against reference essays** | Penalizes valid paraphrasing and fails to verify factual faithfulness against retrieved web sources. |
| **Unstructured "LLM-as-a-Judge" 1–5 score only** | Conflates fluency with grounding; a hallucinating model can still write fluent prose. |
| **Whole-report Ragas evaluation only** | 6-chunk truncation across multi-section reports penalizes valid citations used in later sections. |

- **Migration Trigger:** Add reference-backed `factual_correctness` or multi-agent A/B latency/cost benchmarking as planned in [`future_works.md`](../../future_works.md#L85-L90).

---

## 9. Plane 8 — API, Streaming, Web Workbench & Desktop Shell

### 9.1 FastAPI + `sse-starlette` + Atomic JSON `SessionStore`

- **Role & Anchors:** Async API orchestrator (`create_app()`, `/health`, non-blocking `ServiceManager` lifespan) in [`api/main.py`](../../api/main.py#L62-L160), multi-channel SSE (`token`, `agent_status`, `chunk_preview`, `citation_map`, `done`, `error`) via `EventSourceResponse` in [`api/routes/research.py`](../../api/routes/research.py#L424-L476), and filesystem persistence (`data/sessions/<id>.json`) in [`SessionStore`](../../api/session_store.py#L56-L132).
- **Why Chosen:**
  - **FastAPI + `asyncio`:** Shares the same async event loop with LangGraph (`astream`), `httpx`, and `sse-starlette`, allowing instant client-disconnect detection (`raw_request.is_disconnected()`) that cancels in-flight LLM generation (`pipeline_task.cancel()`).
  - **SSE over `POST` (`fetch` stream):** Research requests are unidirectional server-to-client token/status streams initiated with a structured JSON `ResearchRequest` body (including transient API keys); SSE works over plain HTTP without WebSocket state machines.
  - **Atomic `.json.tmp` → `.replace()` `SessionStore`:** Zero-migration, human-inspectable persistence protected by regex `SESSION_ID_PATTERN` path validation and a `threading.Lock`.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Django / Flask** | Sync-first heritage adds friction to async SSE + background `asyncio.Queue` cancellation (`Flask` WSGI cannot natively cancel async tasks cleanly on disconnect). |
| **WebSockets** | Bidirectional socket protocol is unnecessary overhead when the browser only sends one `POST` config payload and receives streamed events. |
| **PostgreSQL / SQLite for sessions** | Unnecessary schema migrations for self-contained dossier JSON files (`SessionRecord`). |

- **Migration Trigger:** Move `SessionStore` to SQLite/Postgres if adding multi-user auth, full-text search across thousands of sessions, or concurrent remote clients.

---

### 9.2 Next.js 14 (`output: "export"`) + Tailwind + `react-markdown`/`rehype-katex` + `rAF` Streaming

- **Role & Anchors:** Static-exportable React 18 workbench ([`web/package.json`](../../web/package.json#L12-L27), [`web/next.config.mjs`](../../web/next.config.mjs#L1-L10)), `requestAnimationFrame` token batching in [`streamResearchSession`](../../web/lib/sse-client.ts#L38-L101), and AST-level Markdown/LaTeX/citation rendering (`react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, custom `remarkCitations`).
- **Why Chosen:**
  - **`output: "export"`:** Produces pure static HTML/JS/CSS in `web/out/` that can be served directly by Tauri's embedded webview **or** mounted by FastAPI (`SERVE_STATIC_WEB=true`, [`api/main.py`](../../api/main.py#L147-L150)) with no Node.js runtime required in production.
  - **`rAF` Token Batching:** Accumulates burst SSE tokens per animation frame (`window.requestAnimationFrame`) so 40–80 tok/s local SLM streams never trigger 80 full Markdown AST re-parses per second.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Streamlit / Gradio** | Full-script reruns and rigid widget layouts make interactive `CitationPopover` previews, live section `replace` updates, and split inspector drawers clunky. |
| **Next.js SSR (`next start`)** | Requires bundling a Node.js server inside the Tauri desktop app. |
| **Plain Vite SPA** | Viable alternative, though Next.js 14 App Router + TypeScript + Tailwind already gives clean layout conventions and static export parity (`output: "export"`). |

- **Migration Trigger:** Remove `output: "export"` only if adding server-side Next.js API routes or SSR auth cookies (which would break serverless Tauri packaging).

---

### 9.3 Tauri v2 (Rust Desktop Shell)

- **Role & Anchors:** Optional native desktop wrapper ([`src-tauri/Cargo.toml`](../../src-tauri/Cargo.toml#L1-L20), [`src-tauri/src/lib.rs`](../../src-tauri/src/lib.rs#L40-L151)) that probes `:8000`, spawns `.venv/bin/uvicorn` (or `uv run uvicorn`) if closed, sends `SIGTERM` before `SIGKILL` on exit, and opens local-only Phoenix trace windows (`open_phoenix_window`).
- **Why Chosen:** Uses the OS's native webview instead of bundling Chromium + Node.js, keeping desktop wrapper memory overhead minimal so host RAM remains available for Qdrant, FastEmbed ONNX, and Ollama.

| Alternative | Why NOT Chosen |
| :--- | :--- |
| **Electron** | Ships an extra Chromium + Node.js runtime (~150–300+ MB idle RAM and ~100+ MB installer bloat), competing with local AI workloads on 16 GB laptops. |
| **Web browser only** | Works fine in dev, but lacks single-click desktop launch, automatic `uvicorn` sidecar teardown on window close, and native `tauri-plugin-dialog`/`fs` exports. |

- **Migration Trigger:** Freeze or bundle a standalone Python runtime sidecar if distributing `.deb`/`.AppImage`/`.exe` installers to users without a local `.venv`/`uv`.

---

## 10. Rapid-Fire Viva / Architecture Defense Drill

Use these questions to test your command of the stack before an architecture review or technical interview:

1. **Q: "Why Ollama instead of vLLM if vLLM is faster?"**  
   **A:** vLLM optimizes multi-user throughput by pre-allocating large continuous-batching KV pools and typically expects $\ge 16$ GB server VRAM (plus its default `:8000` port collides with FastAPI). On a single-user 6 GB RTX 3050, Ollama (`llama.cpp` + `Q4_K_M` GGUF) runs the 3B model + 4,096 KV cache in ~2.8–3.2 GB VRAM, degrades gracefully to partial CPU offload if needed, and exposes `/api/show` so `AgentLLM` dynamically sizes reflection batches.

2. **Q: "Why run embeddings and reranking on CPU instead of GPU?"**  
   **A:** Sharing 6 GB VRAM between a PyTorch CUDA context (`sentence-transformers`) and Ollama's GGUF KV cache causes OOM or forces Ollama to spill LLM layers onto PCIe/CPU—which hurts generation speed far more than running `bge-small-en-v1.5` (384d) and top-15 `bge-reranker-base` on CPU via FastEmbed ONNX Runtime.

3. **Q: "Why Qdrant instead of FAISS or Chroma?"**  
   **A:** DeepSearch-Local needs hybrid semantic + exact-keyword (`BM25`) search in a single query (`Prefetch` + server-side RRF `k=60`) plus ephemeral per-session collections (`session_{ts}_{id}`) inspectable over HTTP/gRPC by both FastAPI and external eval scripts. FAISS is dense-only in-process; Chroma lacks the same unified native sparse+RRF server model.

4. **Q: "Why two-pass citations (`[^chunk_id]` → `[1]`) instead of letting the LLM output `[1], [2]` directly?"**  
   **A:** 3B models at 4K context lose track of sequential reference numbering across multi-section loops and revision passes. Anchoring generation to verbatim 12-char SHA `[^chunk_id]` tags in `synth_prompts.py` and deterministically resolving/deduplicating URLs in `compiler_node` eliminates numbering drift—and leaving unmatched `[^tag]` markers intact makes citation hallucination trivially measurable.

5. **Q: "Why LangGraph instead of a simple `while` loop or CrewAI?"**  
   **A:** Research requires bounded cyclic control (`reflection` → `search_scrape` while `iteration_count <= max_iterations`), typed channel reducers (`merge_url_sets`, `merge_section_contexts`), node-level `astream` events for SSE UI progress, and automatic OpenInference tracing—without CrewAI's verbose roleplay prompt tax inside a 4,096-token budget.

6. **Q: "Why build a custom `AgentLLM` on `httpx` instead of `langchain-ollama`?"**  
   **A:** Direct `httpx` control lets us inspect Ollama `/api/show` for `num_ctx`, inject `think: False` for `qwen3.5` models, tag streamed tokens via `StreamContext` (`node`, `section`, `iteration`, `is_revision`), and support OpenRouter/OpenAI/Anthropic overrides through one minimal class (`566` lines) with `MockAgentLLM` test doubles.

7. **Q: "Why Trafilatura + `httpx` SSRF checks instead of Playwright?"**  
   **A:** Headless Chromium adds hundreds of MBs of RAM and high per-page latency, whereas `httpx` + `trafilatura` extracts clean Markdown in milliseconds. Crucially, `safe_fetch_with_redirect_check` validates DNS resolution on *every redirect hop* against loopback/private/cloud-metadata CIDRs (`127.0.0.0/8`, `169.254.0.0/16`, `::ffff:127.0.0.1`), protecting co-located Ollama/Qdrant/Phoenix ports from SSRF.

8. **Q: "Why SSE over WebSockets, Next.js `output: export`, and Tauri over Electron?"**  
   **A:** Research streaming is unidirectional after one `POST` payload, so `sse-starlette` + `fetch` `ReadableStream` gives clean `AbortSignal` disconnect cancellation without WebSocket state. Static `output: "export"` lets both FastAPI (`SERVE_STATIC_WEB`) and Tauri serve the UI with zero Node.js server, and Tauri uses the OS webview instead of Electron's ~200+ MB Chromium overhead.

---

## 11. AI Tutor Kit (Interview & Deep-Dive Prompt)

> "Let's walk through [`docs/study_guide/12_tech_design_decisions.md`](./12_tech_design_decisions.md) plane-by-plane. Grill me like a senior systems architect: pick one technology from each plane, challenge me with its strongest alternative from the 'Why NOT X?' table, and ask me to point to the exact file/guard in the codebase that enforces our constraint."
