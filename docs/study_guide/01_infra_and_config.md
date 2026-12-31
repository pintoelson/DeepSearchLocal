# Chapter 01 — Infrastructure, Packaging, Configuration & Model Contract

> **Progress:** `10% → 15%`  
> **Layer Role:** Defines Python dependency isolation, container infrastructure (Qdrant), environment contracts, and the local Ollama SLM serving envelope that constrains every downstream module.  
> **Prerequisites:** [00_INDEX.md](./00_INDEX.md) (for the big-picture request trace)  
> **Downstream Consumers:** Every Python package (`mcp_server`, `rag`, `agent`, `telemetry`, `api`, `finetuning`, `eval`) and the `web/` frontend.

---

## 1. Conceptual References

- **Primary Setup Reference:** [README.md](../../README.md#L81-L130)
- **Hardware & Serving Rationale:** [deepsearch_local_prd.md](../../deepsearch_local_prd.md#L1-L357)

---

## 2. Ordered Reading Checklist

Read these files in sequence to lock down the project boundaries before reading Python code:

1. [pyproject.toml](../../pyproject.toml#L1-L74) — Dependency splits, `[project.urls]`, build targets, linter & async pytest config
2. [docker-compose.yml](../../docker-compose.yml#L1-L17) — Qdrant container ports and persistent volume mapping
3. [.env.example](../../.env.example#L1-L52) — All runtime configuration keys and default endpoints
4. [Modelfile](../../Modelfile#L1-L27) — Qwen ChatML prompt template, `num_ctx 4096`, and stop tokens
5. [.gitignore](../../.gitignore#L1-L86) — Build artifacts, local SQLite/Qdrant data, and model checkpoint exclusions

---

## 3. Infrastructure Topology

```mermaid
flowchart LR
    ENV[".env / Process Env"] --> PY["Python Packages<br/>(pyproject.toml: 7 packages)"]
    ENV --> WEB["web/ Next.js<br/>(NEXT_PUBLIC_API_URL)"]
    COMPOSE["docker-compose.yml<br/>qdrant/qdrant:v1.17.0"] --> QDRANT["Qdrant Container<br/>HTTP :6333 | gRPC :6334"]
    QDRANT -. "Persists to" .-> VOL["./data/qdrant_storage"]
    MODEL["Modelfile<br/>(num_ctx=4096, temp=0.2)"] --> OLLAMA["Ollama Runtime<br/>:11434"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [pyproject.toml](../../pyproject.toml) (74 lines)

Defines the `deepsearch-local` package metadata, `uv` dependency groups, Hatchling wheel packaging, Ruff formatting rules, and Pytest async configuration.

- **Core Runtime Dependencies** ([pyproject.toml](../../pyproject.toml#L1-L32))
  - Requires `python >= 3.11` (`L6`).
  - Bundles the live execution stack cleanly into default `dependencies`: web API (`fastapi`, `uvicorn[standard]`, `sse-starlette`), agent orchestration (`langgraph`, `pydantic`, `pydantic-settings`), network/scraping (`httpx`, `mcp`, `ddgs`, `trafilatura`, `beautifulsoup4`), CPU-offloaded RAG (`qdrant-client>=1.17.0`, `rank-bm25`, `sentence-transformers`, `fastembed`), and LLMOps (`arize-phoenix`, `openinference-instrumentation-langchain`, `openai`, `python-dotenv`).
  - **Design Rationale ("Why"):** Keeping `fastembed` and `sentence-transformers` in core dependencies while isolating `torch`/`bitsandbytes`/`peft`/`trl` inside `[dependency-groups]` avoids forcing heavy CUDA training libraries onto lightweight inference or CI environments. Wait—note `sentence-transformers` pulls PyTorch at runtime if not CPU-pinned, while `fastembed` runs lightweight ONNX Runtime on CPU.

- **Optional Dependency Groups (`uv sync --group ...`)** ([pyproject.toml](../../pyproject.toml#L37-L59))
  - `finetuning` (`L34-L43`): `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`, `gguf`.
  - `eval` (`L44-L49`): `openai`, `ragas>=0.4.0`, `datasets`, `langchain-openai`.
  - `dev` (`L50-L55`): `pytest`, `pytest-asyncio`, `ruff`, `mypy`.
  - **Invariants & Edge Cases:** Uses PEP 735 `[dependency-groups]` (supported natively by `uv sync --group`), not `[project.optional-dependencies]`. Standard `pip install -e .[dev]` will not see `[dependency-groups]` unless using `uv` or a modern PEP 735 installer.

- **Build Targets, Linter & Pytest Settings** ([pyproject.toml](../../pyproject.toml#L61-L74))
  - `[tool.hatch.build.targets.wheel]` (`L61-L62`) explicitly lists `["agent", "mcp_server", "rag", "api", "finetuning", "eval", "telemetry"]` so all 7 top-level Python packages are importable in editable installs without a `src/` wrapper.
  - `[tool.ruff]` (`L64-L66`) enforces `line-length = 100` and `target-version = "py311"`.
  - `[tool.pytest.ini_options]` (`L68-L70`) sets `asyncio_mode = "auto"`, meaning `async def test_*` functions in `tests/` execute as coroutines automatically even without per-test `@pytest.mark.asyncio` decorators.

---

### 4.2 [docker-compose.yml](../../docker-compose.yml) (17 lines)

Spins up the local Qdrant vector database container used for per-session dynamic RAG collections.

- **Qdrant Service Configuration** ([docker-compose.yml](../../docker-compose.yml#L1-L17))
  - Pins `image: qdrant/qdrant:v1.17.0` (`L6`) with `container_name: deepsearch-qdrant` (`L7`) and `restart: unless-stopped` (`L8`).
  - Exposes both HTTP REST (`6333:6333`, `L10`) and gRPC (`6334:6334`, `L11`), matching `QDRANT__SERVICE__GRPC_PORT=6334` (`L15`).
  - Mounts `./data/qdrant_storage:/qdrant/storage` (`L13`) so persistent collections survive container restarts.
  - **Design Rationale ("Why"):** Even though DeepSearch-Local creates *ephemeral* per-session collections and deletes them in `compiler_node` (unless `retain_collection=True`), running Qdrant via Docker rather than pure `:memory:` Qdrant lets external evaluation scripts, `ServiceManager`, and multiple worker processes inspect collections via standard HTTP/gRPC ports.

---

### 4.3 [.env.example](../../.env.example) (52 lines)

Canonical inventory of runtime environment variables read across modules via `os.environ` / `os.getenv` and `python-dotenv`.

- **LLM Serving & Cloud Baselines** ([.env.example](../../.env.example#L5-L22))
  - `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, `VLLM_BASE_URL=http://localhost:8000/v1`, `MODEL_NAME=deepsearch-3b:latest` (with provider options listing `ollama`, `vllm`, `openai`, `openrouter`, `anthropic`, and `custom`).
  - `OPENROUTER_API_KEY`, `CLOUD_BASELINE_MODEL`, `RWTH_GPT_API_KEY`, `RWTH_GPT_BASE_URL` (plus commented optional `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`) power UI cloud overrides, synthetic dataset generation (`finetuning/`), and cloud evaluation judges (`eval/`).
  - **Invariants & Edge Cases:** Notice `VLLM_BASE_URL` defaults to port `8000` (`L9`), which collides with FastAPI's `API_PORT=8000` (`L45`) if both are run locally on the same machine without overriding one port!

- **RAG, MCP, Phoenix, API & Frontend Env Keys** ([.env.example](../../.env.example#L23-L52))
  - Qdrant & models (`L24-L28`): `QDRANT_HOST`, `QDRANT_PORT=6333`, `QDRANT_GRPC_PORT=6334`, `EMBEDDING_MODEL_NAME=BAAI/bge-small-en-v1.5`, `RERANKER_MODEL_NAME=BAAI/bge-reranker-base`.
  - MCP & search fallbacks (`L31-L34`): `MCP_SERVER_HOST=127.0.0.1`, `MCP_SERVER_PORT=8001` (for standalone SSE mode), plus commented optional `SEARXNG_BASE_URL` and `TAVILY_API_KEY` fallbacks.
  - Phoenix (`L37-L41`): `PHOENIX_ENABLED=true`, `PHOENIX_HOST=127.0.0.1`, `PHOENIX_PORT=6006`, `PHOENIX_PROJECT_NAME=deepsearch-local`, `PHOENIX_SQL_DATABASE_URL=sqlite:///data/phoenix.db`.
  - API & Web (`L44-L52`): `API_HOST=0.0.0.0`, `API_PORT=8000`, `CORS_ORIGINS=*`, `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`.

---

### 4.4 [Modelfile](../../Modelfile) (27 lines)

Blueprint passed to `ollama create` for packaging the merged fine-tuned Qwen2.5-3B model (`./models/deepsearch-slm-merged`).

- **Base Weights & ChatML Jinja Template** ([Modelfile](../../Modelfile#L4-L17))
  - `FROM ./models/deepsearch-slm-merged` (`L4`) references the HuggingFace-merged FP16 weights directory (overridden/generated dynamically by `finetuning/merge_and_export.py` when exporting GGUF vs HF).
  - `TEMPLATE` (`L7-L17`) explicitly renders Qwen's `<|im_start|>role\ncontent<|im_end|>` delimiters for both `.Messages` (chat mode) and `.Prompt` (completion mode).

- **Inference Parameters & System Prompt** ([Modelfile](../../Modelfile#L19-L27))
  - `PARAMETER num_ctx 4096` (`L20`): Caps KV-cache context at 4,096 tokens so a 3B Q4 model fits comfortably alongside desktop overhead inside **6 GB VRAM** on an RTX 3050.
  - `PARAMETER temperature 0.2` (`L21`), `PARAMETER top_p 0.95` (`L22`): Low temperature keeps structured JSON plans and `[^chunk_id]` citations deterministic.
  - `PARAMETER stop "<|im_end|>"` / `"<|endoftext|>"` (`L23-L24`): Prevents ChatML turn-bleed.
  - **Design Rationale ("Why"):** Remember `num_ctx 4096` here is not just an Ollama runtime knob—`agent/llm.py` actively inspects Ollama's `/api/show` Modelfile parameters to compute safe batching budgets in `agent/prompts/reflect_prompts.py`!

---

### 4.5 [.gitignore](../../.gitignore) (86 lines) & [data/.gitkeep](../../data/.gitkeep)

- **State & Artifact Isolation** ([.gitignore](../../.gitignore#L39-L58))
  - Ignores everything inside `data/` (`L40-L42`) except `!data/.gitkeep`, ensuring Qdrant vectors (`data/qdrant_storage/`), SQLite Phoenix databases (`*.sqlite`, `*.db`), research session JSONs, and model weights (`models/`, `*.gguf`, `*.safetensors`, `checkpoints/`) never enter git history.
  - Ignores `web/out/` (`L31`) and `src-tauri/target/` (`L77`) generated when building the Tauri desktop app.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 01 (Infra, Packaging, Configuration & Model Contract)** of `DeepSearchLocal`. Walk me through `pyproject.toml`, `docker-compose.yml`, `.env.example`, and `Modelfile` block by block. Focus on: (1) why dependencies are split between core `dependencies` and `[dependency-groups]`, (2) how the 6 GB VRAM budget dictates `Modelfile` (`num_ctx 4096`) and CPU-offloaded RAG choices, and (3) potential port conflicts or config gotchas in `.env.example`. After explaining, quiz me with 2 scenario questions.

### Self-Check Questions

1. **Why does `pyproject.toml` set `asyncio_mode = "auto"` under `[tool.pytest.ini_options]`, and why does it list 7 explicit packages under `[tool.hatch.build.targets.wheel]`?**
   <details>
   <summary>Answer</summary>
   <code>asyncio_mode = "auto"</code> runs async test coroutines automatically without requiring <code>@pytest.mark.asyncio</code> on every test function. Listing all 7 top-level directories under <code>packages</code> lets Hatchling install them directly from the repo root without needing a <code>src/</code> layout.
   </details>

2. **What happens if you run `vLLM` locally with the default `VLLM_BASE_URL` in `.env.example` alongside the FastAPI backend?**
   <details>
   <summary>Answer</summary>
   Both <code>VLLM_BASE_URL</code> (line 9) and <code>API_PORT</code> (line 45) default to port <code>8000</code>, causing a port collision unless one is changed.
   </details>

3. **Why does `Modelfile` pin `num_ctx 4096` and `temperature 0.2`, and what downstream agent component inspects that setting?**
   <details>
   <summary>Answer</summary>
   <code>num_ctx 4096</code> keeps the KV cache small enough for 6 GB VRAM on an RTX 3050, while <code>temperature 0.2</code> stabilizes JSON output and citation tags. Downstream, <code>agent/llm.py</code> inspects Ollama's Modelfile metadata via <code>/api/show</code> so reflection batching (<code>compute_reflect_batch_chars</code>) scales dynamically to the model's context budget.
   </details>
