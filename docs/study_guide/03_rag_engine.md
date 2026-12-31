# Chapter 03 — Dynamic CPU-Offloaded Hybrid RAG & Cross-Encoder Reranking

> **Progress:** `25% → 35%`  
> **Layer Role:** Turns scraped web Markdown into isolated per-session Qdrant vector collections using CPU-only ONNX embeddings (`bge-small-en-v1.5` + `Qdrant/bm25`), server-side RRF hybrid fusion, and CPU cross-encoder reranking (`bge-reranker-base`).  
> **Prerequisites:** [01_infra_and_config.md](./01_infra_and_config.md), [02_tools_and_mcp.md](./02_tools_and_mcp.md)  
> **Downstream Consumers:** [05_agent_nodes.md](./05_agent_nodes.md) (`ingestion_node`, `synthesis_loop`, `compiler_node`), [07_api_backend.md](./07_api_backend.md) (`api/routes/research.py`), and [10_evaluation_suite.md](./10_evaluation_suite.md) (`run_retrieval_benchmark.py`, `FastEmbedRagasEmbeddings`).

---

## 1. Conceptual References

- **Theory, Math & Hardware Budget:** [rag/rag_jargon_explainer.md](../../rag/rag_jargon_explainer.md#L1-L375)

---

## 2. Ordered Reading Checklist

Read `rag/` from schemas and splitting up through indexing, retrieval, and reranking:

1. [rag/__init__.py](../../rag/__init__.py#L1-L18) — Package re-exports
2. [rag/models.py](../../rag/models.py#L1-L80) — `DocumentChunk` (deterministic SHA-256 `chunk_id`) & `ScoredChunk`
3. [rag/chunking.py](../../rag/chunking.py#L1-L253) — `RecursiveMarkdownChunker` heading-breadcrumb parser & splitter
4. [rag/embeddings.py](../../rag/embeddings.py#L1-L124) — `CPUEmbeddingPipeline` (FastEmbed dense + BM25 sparse)
5. [rag/vector_store.py](../../rag/vector_store.py#L1-L252) — `resolve_qdrant_mode` & `EphemeralVectorStore` per-session Qdrant lifecycle & telemetry
6. [rag/hybrid_retriever.py](../../rag/hybrid_retriever.py#L1-L153) — `HybridRetriever` (`hybrid`, `dense_only`, `sparse_only`)
7. [rag/reranker.py](../../rag/reranker.py#L1-L85) — `CrossEncoderReranker` sigmoid scoring & Top-4 narrowing

---

## 3. Architecture & Data Flow

```mermaid
flowchart TD
    MD["Scraped Markdown<br/>(from search_scrape_node)"] --> CHK["RecursiveMarkdownChunker<br/>_parse_markdown_sections() -> 512 tok / 64 overlap"]
    CHK --> DC["DocumentChunk.create()<br/>chunk_id = sha256[:12]<br/>embedding_text = [Context: h] + raw_content"]
    DC --> VS["EphemeralVectorStore.add_documents()"]

    subgraph CPU_ONNX ["CPU-Only ONNX Pipeline (Zero GPU VRAM)"]
        VS --> EMB_SPAN["telemetry.spans.embedding_span()"]
        EMB_SPAN --> DENSE["CPUEmbeddingPipeline.embed_chunks_dense()<br/>BAAI/bge-small-en-v1.5 (384d)"]
        VS --> SPARSE["CPUEmbeddingPipeline.embed_chunks_sparse()<br/>Qdrant/bm25"]
    end

    DENSE & SPARSE --> QDRANT[("Qdrant: session_{ts}_{session_id}<br/>point_id = uuid5(session_id:chunk_id)")]

    Q["Section Query"] --> RET["HybridRetriever.retrieve(top_k=15, prefetch=50)<br/>Qdrant Prefetch + Fusion.RRF"]
    QDRANT --> RET
    RET --> RR["CrossEncoderReranker.rerank(top_n=4)<br/>BAAI/bge-reranker-base + sigmoid"]
    RR --> TOP4["Top-4 ScoredChunks -> synthesis_loop"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [rag/models.py](../../rag/models.py) (80 lines)

Defines the data contract bridging scraping, vector storage, retrieval, and citation compilation.

- **`DocumentChunk`** ([models.py](../../rag/models.py#L11-L70))
  - Separates `raw_content` (`L22`, unmodified text quoted in citation popovers) from `embedding_text` (`L23-L25`, enriched with `[Context: {heading_path}]\n\n{raw_clean}` at `L51-L54`).
  - **Deterministic `chunk_id` (`L57-L58`):**
    ```python
    hash_seed = f"{source_url}|{chunk_index}|{raw_clean[:64]}"
    chunk_id = hashlib.sha256(hash_seed.encode("utf-8")).hexdigest()[:12]
    ```
    **Design Rationale ("Why"):** Including `source_url`, `chunk_index`, and the first 64 chars of `raw_clean` ensures identical scrapes reproduce the same 12-char hex citation tag `[^chunk_id]`, while duplicate short paragraphs at different offsets in the same page do not collide.
- **`ScoredChunk`** ([models.py](../../rag/models.py#L73-L80)): Wraps a `DocumentChunk` alongside `rrf_score` (from Qdrant) and optional `reranker_score` (normalized `[0, 1]` from cross-encoder).

---

### 4.2 [rag/chunking.py](../../rag/chunking.py) (253 lines)

Splits arbitrary web Markdown into bounded ~512-token chunks without stripping section context.

- **Configuration & Lazy Tokenizer** ([chunking.py](../../rag/chunking.py#L23-L73))
  - `DEFAULT_SEPARATORS` (`L23-L32`): `["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]`. Notice `"\n# "` is omitted because `_parse_markdown_sections` already divides on all `#`–`######` headings first.
  - `__init__` (`L34-L49`): Rejects `overlap_tokens >= max_tokens` (`L41-L44`) so sliding windows always advance cleanly.
  - `tokenizer` / `count_tokens` (`L51-L72`): Lazily loads `AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")` (`L56-L58`), falling back to `max(1, len(text) // 4)` if `transformers` or model files cannot load (`L59-L61`, `L72`).

- **Heading Stack & Section Splitting (`_parse_markdown_sections`)** ([chunking.py](../../rag/chunking.py#L128-L172))
  - Walks lines sequentially using `^(#{1,6})\s+(.+)$` (`L137`).
  - Maintains `heading_stack: list[tuple[int, str]]` (`L134`): whenever a heading of `level` arrives, all stack items with `level >= current_level` pop (`L154-L155`), building breadcrumbs like `"Ryzen 7000 > Power > AVX-512"`.
  - **Invariants & Edge Cases:** `L140` checks `line.strip()` against `heading_regex` without tracking fenced code blocks (` ``` `), so `# comments` inside scraped shell/Python snippets can trigger a breadcrumb split. Also, `L169-L170` (`if not sections and current_lines:`) is effectively a defensive fallback unreachable when trailing non-blank `current_lines` were already flushed at `L162-L166`.

- **Recursive Split & Overlap Merge** ([chunking.py](../../rag/chunking.py#L174-L253))
  - `_split_recursive` (`L187-L213`): Finds the highest-priority separator present in `text` (`L193-L200`) and splits recursively only on sub-blocks exceeding `max_tokens` (`L207`).
  - `_merge_splits` (`L215-L253`): Greedily accumulates splits up to `max_tokens`, joins with `" "` (`L226`, `L251`), and re-seeds the next chunk with trailing splits from the prior chunk fitting inside `overlap_tokens` (`L229-L238`).
  - **Subtle Detail:** Token limits (`max_tokens`) are measured against `clean_raw` (`L113`), *before* `DocumentChunk.create` prepends `[Context: heading_path]`, and `_merge_splits` joins segments with `" "` rather than restoring original newline separators.

---

### 4.3 [rag/embeddings.py](../../rag/embeddings.py) (124 lines)

Provides strictly CPU-bound ONNX Runtime vectorization via FastEmbed so GPU VRAM stays untouched.

- **`CPUEmbeddingPipeline`** ([embeddings.py](../../rag/embeddings.py#L12-L124))
  - Defaults (`L15-L17`): `BAAI/bge-small-en-v1.5` (384-dim dense) and `Qdrant/bm25` (sparse lexical).
  - Lazy properties `dense_model` (`L33-L41`) and `sparse_model` (`L44-L52`) defer ONNX model downloads/loading until first embedding call.
  - `embed_chunks_dense` (`L54-L67`) & `embed_chunks_sparse` (`L69-L97`): Process batches of 32 and convert NumPy arrays via `.tolist()`.
  - `embed_query_dense` (`L99-L107`) & `embed_query_sparse` (`L109-L124`): Call FastEmbed's asymmetric `query_embed(...)` rather than `embed(...)`, guarding empty/whitespace queries with zero vectors (`[0.0] * 384`) or empty sparse dicts (`{"indices": [], "values": []}`).

---

### 4.4 [rag/vector_store.py](../../rag/vector_store.py) (252 lines)

Manages per-session Qdrant collections, hybrid point payloads, telemetry, and automated cleanup.

- **Dual-Mode Connection (`QDRANT_MODE`)** ([vector_store.py](../../rag/vector_store.py#L22-L79))
  - `resolve_qdrant_mode()` (`L22-L29`) reads `QDRANT_MODE` and defaults to `"memory"` (accepting `"server"` / `"docker"` / `"remote"` for server mode).
  - `EphemeralVectorStore.__init__` (`L46-L79`) accepts `use_memory: bool | None = None`. When `None`, it resolves via `resolve_qdrant_mode() == "memory"`. In `"memory"` mode it initializes `QdrantClient(location=":memory:")`; in `"server"` mode it connects to `QDRANT_HOST`:`QDRANT_PORT` (`L65-L79`) and falls back to `:memory:` if unreachable.
- **Collection Naming & Schema** ([vector_store.py](../../rag/vector_store.py#L81-L126))
  - `create_session_collection` (`L89-L115`): Reuses an existing collection matching `session_{session_id}` or `*_{session_id}` (`L81-L87`), otherwise creates `session_{int(time.time())}_{session_id}` (`L100`) with:
    - Unnamed default dense vector: `size=384, distance=Distance.COSINE` (`L105-L108`).
    - Named sparse vector `"bm25"`: `modifier=models.Modifier.IDF` (`L109-L113`), enabling Qdrant server-side IDF weighting.
- **Batch Indexing & Telemetry (`add_documents`)** ([vector_store.py](../../rag/vector_store.py#L128-L210))
  - Auto-creates the session collection if absent (`L147-L149`).
  - Wraps `embed_chunks_dense(batch_texts)` inside `embedding_span(...)` and calls `record_embedding_batch(...)` (`L164-L169`) so Arize Phoenix captures vector metadata.
  - **Point ID Trick (`L177`):** Computes `str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{session_id}:{chunk.chunk_id}"))` because Qdrant rejects arbitrary 12-char hex strings as point IDs, while UUID5 preserves idempotent upserts across re-ingestion.
  - Upserts both `""` dense vector and `"bm25"` `models.SparseVector` alongside full `DocumentChunk` payload fields (`L180-L207`).
- **Lifecycle & Orphan Pruning** ([vector_store.py](../../rag/vector_store.py#L212-L252))
  - `cleanup_stale_collections(max_age_minutes=60)` (`L219-L242`) parses the Unix timestamp directly from `^session_(\d+)_(.+)$` (`L230`) to purge crashed/abandoned runs.
  - `@contextmanager session(session_id)` (`L244-L252`) guarantees teardown via `try ... finally`.

---

### 4.5 [rag/hybrid_retriever.py](../../rag/hybrid_retriever.py) (153 lines)

Executes server-side dense, sparse, or fused RRF retrieval inside Qdrant.

- **`HybridRetriever.retrieve`** ([hybrid_retriever.py](../../rag/hybrid_retriever.py#L19-L153))
  - Validates `rrf_k >= 1` upfront in `__init__` (`L19-L28`).
  - Supports `mode` in `{"hybrid", "dense_only", "sparse_only"}` (`L36`, `L60-L125`), allowing `eval/run_retrieval_benchmark.py` to run controlled ablations against the exact same production retriever.
  - **Empty Sparse Guard (`L71-L72`, `L96-L106`):** If BM25 produces zero non-empty token indices (e.g., stopword-only query), `sparse_only` returns `[]` and `hybrid` omits the sparse `Prefetch` sub-query instead of sending an invalid empty sparse vector to Qdrant.
  - **Hybrid RRF Fusion (`L84-L115`):** Sends two `models.Prefetch(..., limit=prefetch_limit)` queries (default 50 each) fused into `top_k=15` candidates using `models.RrfQuery(rrf=models.Rrf(k=self.rrf_k))` uniformly across both `:memory:` mode and Docker Qdrant (`v1.17+`).
  - Reconstructs `DocumentChunk` + `ScoredChunk(rrf_score=point.score)` (`L128-L161`).

---

### 4.6 [rag/reranker.py](../../rag/reranker.py) (85 lines)

Narrows coarse RRF candidates down to high-precision evidence chunks for the 4,096-token SLM.

- **`CrossEncoderReranker.rerank`** ([reranker.py](../../rag/reranker.py#L41-L85))
  - Lazily loads `BAAI/bge-reranker-base` via FastEmbed `TextCrossEncoder` on CPU (`L30-L39`).
  - Falls back to sorting by `rrf_score` if `query` is blank (`L60-L62`).
  - **Crucial Input Choice (`L65`):** Passes `c.chunk.embedding_text` (not `raw_content`) so the cross-encoder evaluates `[Context: heading_path]` alongside the passage body!
  - **Sigmoid Normalization (`L74-L79`):** Maps raw unbounded logits to `[0, 1]` via $1 / (1 + e^{-z})$ with an `OverflowError` clamp (`L76-L77`), mutating `candidate.reranker_score = prob` and returning `scored_candidates[:top_n]`.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 03 (Dynamic CPU-Offloaded Hybrid RAG)** of `DeepSearchLocal`. Walk through `rag/models.py`, `rag/chunking.py`, `rag/embeddings.py`, `rag/vector_store.py`, `rag/hybrid_retriever.py`, and `rag/reranker.py` in order. Explain: (1) why `DocumentChunk` separates `raw_content` from `embedding_text` and how `chunk_id` + Qdrant `point_id` are derived, (2) how `RecursiveMarkdownChunker` tracks heading breadcrumbs, and (3) how `HybridRetriever` and `CrossEncoderReranker` narrow 50+50 prefetched candidates down to Top-4 without touching GPU VRAM. Quiz me with 2 questions at the end.

### Self-Check Questions

1. **Why does `EphemeralVectorStore.add_documents` compute a `uuid.uuid5` from `session_id:chunk_id` instead of passing `chunk.chunk_id` directly as the Qdrant point ID?**
   <details>
   <summary>Answer</summary>
   <code>chunk.chunk_id</code> is a 12-character SHA-256 hex prefix (e.g., <code>c8a1f29b4e10</code>) designed to keep inline citation tags <code>[^c8a1f29b4e10]</code> compact for the 3B SLM. Qdrant point IDs require either integers or valid UUIDs, so <code>uuid.uuid5(NAMESPACE_DNS, f"{session_id}:{chunk.chunk_id}")</code> deterministically maps the short ID to a valid UUID while preserving idempotent upserts.
   </details>

2. **What happens inside `HybridRetriever.retrieve(..., mode="hybrid")` if `embed_query_sparse(query)` returns empty `indices`?**
   <details>
   <summary>Answer</summary>
   Lines 96–106 check <code>if sparse_query["indices"]:</code> before appending the BM25 <code>Prefetch</code> block, so hybrid search seamlessly degrades to dense-only prefetch rather than failing on an empty sparse vector.
   </details>

3. **Does `CrossEncoderReranker` score `raw_content` or `embedding_text`, and why does that matter?**
   <details>
   <summary>Answer</summary>
   Line 65 passes <code>c.chunk.embedding_text</code>, which includes the <code>[Context: heading_path]</code> breadcrumb prefix. This lets the cross-encoder resolve pronouns ("it", "this architecture") against the parent section heading during relevance scoring.
   </details>
