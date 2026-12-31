# DeepSearch-Local

[![CI](https://github.com/pintoelson/DeepSearchLocal/actions/workflows/ci.yml/badge.svg)](https://github.com/pintoelson/DeepSearchLocal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Next.js 14](https://img.shields.io/badge/Next.js-14-black)
![Tauri v2](https://img.shields.io/badge/Tauri-v2-orange)

> **Autonomous Deep Research Agent Platform**  
> Local-first deep research running on consumer GPUs (NVIDIA RTX 3050 6 GB VRAM) with zero recurring cloud inference costs.

---

## Overview

**DeepSearch-Local** is an open-source, local-first autonomous deep research platform designed to rival commercial systems such as *Perplexity Pro Search* and *OpenAI Deep Research*.

It pairs a parameter-efficient fine-tuned (PEFT / QLoRA) **Small Language Model (SLM, 1.5B–3B parameters)** served via **Ollama** with a cyclic multi-step **LangGraph** agent, native in-process tools with standalone **Model Context Protocol (MCP)** interoperability, a CPU-offloaded **Qdrant Hybrid RAG** engine, embedded **Arize Phoenix** OpenTelemetry tracing, and a **Next.js** workbench dashboard (with an optional **Tauri** desktop shell).

---

## Screenshots

| Next.js Research Workbench | Arize Phoenix OpenTelemetry Trace |
| :---: | :---: |
| ![DeepSearch-Local Workbench](docs/assets/workbench.png) | ![Arize Phoenix Trace](docs/assets/phoenix-trace.png) |

---

## Key Results & Benchmarks

### 1. End-to-End Agent Evaluation (Ragas + Deterministic Citations)
Evaluated across technical research topics in [`eval/results/latest_agent_ragas.md`](eval/results/latest_agent_ragas.md) (4-model comparison, 6 GB VRAM local vs. 120B cloud baseline):

| Target Model | Section Faithfulness | Section Answer Relevancy | Section Context Precision | Citation Precision | Composite Score | Avg Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ollama:qwen2.5:3b`** (base) | 0.835 | 0.753 | 0.901 | 0.600 | 0.650 | 402.2 |
| **`ollama:deepsearch-3b:latest`** (QLoRA) | 0.844 | 0.749 | 0.924 | 0.808 | 0.761 | **296.2** |
| **`ollama:qwen3.5:4b`** (local) | **0.960** | 0.808 | 0.981 | 0.999 | 0.911 | 444.7 |
| **`gpt-oss-120b`** (cloud baseline) | 0.940 | **0.840** | **0.994** | **1.000** | **0.925** | 341.9 |

### 2. Hybrid Retrieval Benchmark
Evaluated in [`eval/results/latest_retrieval.md`](eval/results/latest_retrieval.md) across Conceptual, Lexical, Mixed, and Multi-Aspect queries:

| Retrieval Mode | MRR | Hit Rate@1 | Recall@5 | NDCG@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.9200 | 0.8833 | 0.9111 | 0.8982 | 6.76 ms |
| `sparse_only` (BM25) | 0.9750 | 0.9500 | 0.9403 | 0.9544 | **1.79 ms** |
| `hybrid_rrf` | 0.9611 | 0.9333 | 0.9486 | 0.9411 | 10.14 ms |
| `hybrid_rrf_reranked` (`bge-reranker-base` CPU) | **1.0000** | **1.0000** | **0.9611** | **0.9749** | 1443.85 ms |

---

## Documentation & Architecture Deep-Dives

| Document | Purpose |
| :--- | :--- |
| [00_INDEX.md](docs/study_guide/00_INDEX.md) | 0% → 100% line-anchored codebase walkthrough & sequence diagram |
| [12_tech_design_decisions.md](docs/study_guide/12_tech_design_decisions.md) | Full-stack technology trade-offs (why Ollama, Qdrant, LangGraph, FastEmbed, etc.) |
| [deepsearch_local_prd.md](deepsearch_local_prd.md) | Product Requirements Document & 6 GB VRAM budget constraints |
| [future_works.md](future_works.md) | Roadmap for multi-agent evolution |
| [examples/sample_report.md](examples/sample_report.md) | Sample end-to-end report generated locally with `deepsearch-3b:latest` |

---

## Architecture

```mermaid
flowchart TD
    User([User Prompt]) --> WebUI[Next.js Workbench / Tauri Shell]
    WebUI -->|SSE: token, agent_status, citation_map / REST| API[FastAPI Orchestrator]

    subgraph Agentic_Control_Plane [LangGraph Cyclic State Machine]
        PlannerNode[1. Planner Node] --> SearchNode[2. Search & Scrape Node]
        SearchNode --> IngestNode[3. Dynamic Ingestion Node]
        IngestNode --> SynthLoop[4. Section-by-Section Synthesis Loop]
        SynthLoop --> GapNode{5. Gap & Reflection Node}
        GapNode -- "Gaps Found (Targeted Sections)" --> SearchNode
        GapNode -- "Complete / Max Loops" --> CompilerNode[6. Report Compiler Node]
    end

    API --> Agentic_Control_Plane

    subgraph Tool_Plane [Tool Layer - Native & MCP]
        DDGTool[DuckDuckGo Search + SearXNG/Tavily Fallback]
        ScrapeTool[SSRF-Guarded Trafilatura Scraper]
    end
    SearchNode <-->|In-Process or MCP JSON-RPC| Tool_Plane

    subgraph RAG_Plane [Dynamic Hybrid RAG - CPU Offloaded]
        QdrantStore[(Qdrant: Ephemeral Dense + Sparse BM25 + RRF)]
        Reranker[Cross-Encoder Reranker: bge-reranker-base on CPU]
    end
    IngestNode -->|Embed via CPU bge-small-en-v1.5| QdrantStore
    SynthLoop <-->|Top-15 to Top-4| Reranker
    QdrantStore <--> Reranker

    subgraph Observability_Plane [LLMOps & Tracing]
        Phoenix[(Arize Phoenix Local SQLite - Port 6006)]
    end
    Agentic_Control_Plane -.->|OpenTelemetry / OpenInference| Phoenix
```

---

## Repository Structure

```text
deepsearch-local/
├── docker-compose.yml              # Optional Qdrant server container (for QDRANT_MODE=server)
├── pyproject.toml                  # Python dependencies & uv dependency groups
├── .env.example                    # Environment variable template
├── Modelfile                       # Ollama Modelfile for merged deepsearch-3b SLM
├── deepsearch_local_prd.md         # Product Requirements Document
├── future_works.md                 # Roadmap for multi-agent evolution
│
├── agent/                          # LangGraph cyclic state machine, nodes & prompts
├── api/                            # FastAPI backend, SSE streaming & session store
├── mcp_server/                     # Standalone MCP JSON-RPC server & search/scrape tools
├── rag/                            # CPU-offloaded Qdrant hybrid RAG & cross-encoder reranker
├── telemetry/                      # Embedded Arize Phoenix lifecycle & OpenInference spans
├── finetuning/                     # Synthetic trajectory generator, 4-bit QLoRA & GGUF export
├── eval/                           # Ragas & deterministic agent/retrieval benchmark suite
├── examples/                       # Sample end-to-end generated research reports
├── web/                            # Next.js 14 App Router workbench dashboard
├── src-tauri/                      # Optional Tauri v2 desktop application shell
└── tests/                          # Pytest unit & integration test suite
```

---

## Quickstart

### 1. Prerequisites
- Linux OS with NVIDIA GPU (e.g. RTX 3050 6 GB VRAM) and CUDA 12.x/13.x (or a cloud LLM API key)
- [uv](https://github.com/astral-sh/uv) (Python package manager)
- [Ollama](https://ollama.com/) (for local SLM inference)
- [Node.js](https://nodejs.org/) (v20+) & npm (for `web/`)
- *(Optional)* [Docker & Docker Compose](https://docs.docker.com/compose/) — only needed if switching `QDRANT_MODE=server` (Qdrant runs in-memory by default)

### 2. Environment Setup
```bash
cp .env.example .env
```
> Qdrant defaults to in-process memory (`QDRANT_MODE=memory`), so no Docker container is required. To use a standalone Qdrant server instead, set `QDRANT_MODE=server` in `.env` and run `docker compose up -d`.

> **No GPU / Quick Cloud Trial:** You can run the full platform on any laptop (macOS/Linux/Windows) without Ollama or CUDA by setting `LLM_PROVIDER=openrouter` (or `openai` / `anthropic`) and your API key in `.env`, or by selecting a cloud provider directly in the UI's Provider Modal.

### 3. Install Dependencies
```bash
# Core backend dependencies
uv sync

# Optional dependency groups
uv sync --group dev          # pytest, ruff, mypy
uv sync --group eval         # ragas, datasets, langchain-openai
uv sync --group finetuning   # PyTorch, transformers, peft, trl, bitsandbytes, gguf

# Frontend dependencies
cd web && npm install
```

---

## Running the Platform

```bash
# 1. Start the FastAPI backend (with embedded Arize Phoenix on http://127.0.0.1:6006)
uv run uvicorn api.main:app --reload --port 8000

# 2. Start the Next.js workbench UI (http://localhost:3000)
cd web && npm run dev

# Optional: Run the standalone MCP server for external clients (e.g., Claude Desktop / Cursor)
uv run python -m mcp_server.server

# Optional: Launch the Tauri desktop shell
cd src-tauri && cargo tauri dev
```

---

## Testing & Evaluation

### Automated Tests & Linting
```bash
# Python backend & agent test suite
uv run pytest -q

# Web utility & SSE client tests
cd web && npm test

# Web ESLint check
cd web && npm run lint
```

### Benchmark Suite (`eval/`)
```bash
# Single-turn capability benchmark (Query Decomposition, Tool Calling, Synthesis, Reflection)
uv run python -m eval.run_benchmark --mode tasks

# End-to-end LangGraph agent benchmark with Ragas + deterministic metrics (25-topic dataset)
uv run python -m eval.run_benchmark --mode agent
```

---

## License
This project is licensed under the [MIT License](LICENSE).
