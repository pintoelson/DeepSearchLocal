# DeepSearch-Local

> **Autonomous Deep Research Agent Platform**  
> Local-first deep research running on consumer GPUs (NVIDIA RTX 3050 6 GB VRAM) with zero recurring cloud inference costs.

---

## Overview

**DeepSearch-Local** is an open-source, local-first autonomous deep research platform designed to rival commercial systems such as *Perplexity Pro Search* and *OpenAI Deep Research*.

It pairs a parameter-efficient fine-tuned (PEFT / QLoRA) **Small Language Model (SLM, 1.5B–3B parameters)** served via **Ollama** with a cyclic multi-step **LangGraph** agent, native in-process tools with standalone **Model Context Protocol (MCP)** interoperability, a CPU-offloaded **Qdrant Hybrid RAG** engine, embedded **Arize Phoenix** OpenTelemetry tracing, and a **Next.js** workbench dashboard (with an optional **Tauri** desktop shell).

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
├── docker-compose.yml              # Qdrant vector database container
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
├── web/                            # Next.js 14 App Router workbench dashboard
├── src-tauri/                      # Optional Tauri v2 desktop application shell
└── tests/                          # Pytest unit & integration test suite
```

---

## Quickstart

### 1. Prerequisites
- Linux OS with NVIDIA GPU (e.g. RTX 3050 6 GB VRAM) and CUDA 12.x/13.x
- [uv](https://github.com/astral-sh/uv) (Python package manager)
- [Docker & Docker Compose](https://docs.docker.com/compose/) (for Qdrant)
- [Ollama](https://ollama.com/) (for local SLM inference)
- [Node.js](https://nodejs.org/) (v20+) & npm (for `web/`)

### 2. Environment Setup
```bash
cp .env.example .env
```

### 3. Start Local Infrastructure
```bash
docker compose up -d
```

### 4. Install Dependencies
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
MIT
