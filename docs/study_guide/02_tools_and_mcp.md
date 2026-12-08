# Chapter 02 — Safe Web Search, SSRF Protection, Scraping & MCP Server

> **Progress:** `15% → 25%`  
> **Layer Role:** Implements the agent's external sensory layer—resilient web search (`web_search`), SSRF-hardened HTML-to-Markdown scraping (`fetch_page_markdown`), and a standalone Model Context Protocol (`MCPServer`) wrapper for external AI clients.  
> **Prerequisites:** [01_infra_and_config.md](./01_infra_and_config.md)  
> **Downstream Consumers:** [05_agent_nodes.md](./05_agent_nodes.md) (`search_scrape_node` calls tools directly in-process) and external MCP clients (Claude Desktop, Cursor, Zed).

---

## 1. Conceptual References

- **Hands-On Guide & Latency Tradeoffs:** [mcp_server/README.md](../../mcp_server/README.md#L1-L280)
- **Networking & SSRF Theory:** [mcp_server/mcp_server_jargon_explainer.md](../../mcp_server/mcp_server_jargon_explainer.md#L1-L287)

---

## 2. Ordered Reading Checklist

Read the Tool Plane from data schemas and security boundary up to orchestration and MCP wrapping:

1. [mcp_server/__init__.py](../../mcp_server/__init__.py#L1-L1) & [mcp_server/tools/__init__.py](../../mcp_server/tools/__init__.py#L1-L16) — Public tool exports
2. [mcp_server/tools/models.py](../../mcp_server/tools/models.py#L1-L14) — `SearchResult` Pydantic model
3. [mcp_server/tools/ssrf.py](../../mcp_server/tools/ssrf.py#L1-L192) — IP/CIDR blocklists, DNS pre-resolution, manual redirect-hop guard
4. [mcp_server/tools/scraper.py](../../mcp_server/tools/scraper.py#L1-L144) — `fetch_page_markdown` (Trafilatura + BeautifulSoup fallback + byte/content guards)
5. [mcp_server/tools/search.py](../../mcp_server/tools/search.py#L1-L466) — Query sanitization, junk filtering, relevance scoring, DDG backoff + SearXNG/Tavily fallbacks
6. [mcp_server/server.py](../../mcp_server/server.py#L1-L92) — `MCPServer` JSON-RPC tool registration & CLI (`stdio` / `sse`)

---

## 3. Architecture & Control Flow

```mermaid
flowchart TD
    Agent["Agent (In-Process)"] -->|direct async call| WS["web_search()"]
    Agent -->|direct async call| FP["fetch_page_markdown()"]
    Ext["Claude Desktop / Cursor"] -->|JSON-RPC stdio/SSE| MCP["mcp_server/server.py"]
    MCP --> WS
    MCP --> FP

    subgraph Search_Pipeline ["search.py Cascade"]
        WS --> SAN["sanitize_search_query()"]
        SAN --> DDG["_search_duckduckgo_with_backoff()<br/>auto -> duckduckgo + exp backoff"]
        DDG --> FILT["filter_relevant_results()<br/>junk host + anchor term check"]
        FILT -- "0 relevant or error" --> SEARX["_search_searxng() (if SEARXNG_BASE_URL)"]
        SEARX -- "0 relevant or error" --> TAV["_search_tavily() (if TAVILY_API_KEY)"]
    end

    subgraph Scrape_Pipeline ["ssrf.py + scraper.py"]
        FP --> VAL["validate_url_ssrf()<br/>scheme + hostname + DNS + CIDR"]
        VAL --> RED["safe_fetch_with_redirect_check()<br/>follow_redirects=False, <= 5 hops"]
        RED --> TRAF["trafilatura.extract(markdown)"]
        TRAF -- "empty" --> BS4["_extract_with_beautifulsoup()"]
    end
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 [mcp_server/tools/models.py](../../mcp_server/tools/models.py) (14 lines) & Package Inits

- **`SearchResult`** ([models.py](../../mcp_server/tools/models.py#L6-L14)): Minimal Pydantic model with `title` (required), `url` (required), and `snippet` (`default=""`).
- **Public API Surface** ([tools/\_\_init\_\_.py](../../mcp_server/tools/__init__.py#L1-L16)): Re-exports `SearchResult`, `SSRFSecurityError`, `validate_url_ssrf`, `safe_fetch_with_redirect_check`, `fetch_page_markdown`, `web_search`, and `SearchBackendError` so callers do not couple to internal submodules.

---

### 4.2 [mcp_server/tools/ssrf.py](../../mcp_server/tools/ssrf.py) (192 lines)

Prevents an autonomous research agent from probing local services (Qdrant on `:6333`, Ollama on `:11434`, FastAPI on `:8000`, LAN routers, or cloud metadata `169.254.169.254`) directly or via HTTP redirects.

- **Constants & IP Blocklists** ([ssrf.py](../../mcp_server/tools/ssrf.py#L11-L48))
  - `SSRFSecurityError` (`L11-L14`): Dedicated exception raised on any safety violation.
  - `BLOCKED_NETWORKS` (`L18-L41`): Explicitly covers 14 IPv4 CIDRs (loopback `127.0.0.0/8`, RFC 1918 private ranges, link-local `169.254.0.0/16`, `0.0.0.0/8`, CGNAT `100.64.0.0/10`, documentation `TEST-NET-1/2/3`, multicast/reserved) and 6 IPv6 CIDRs (`::1/128`, `::/128`, ULA `fc00::/7`, link-local `fe80::/10`, multicast, documentation).
  - `BLOCKED_HOSTNAMES` (`L43-L48`): `localhost`, `localhost.localdomain`, `ip6-localhost`, `ip6-loopback`.

- **`_is_ip_blocked(ip)`** ([ssrf.py](../../mcp_server/tools/ssrf.py#L51-L67))
  - **Key trick (`L54-L55`):** If `ip` is an IPv6 address with `.ipv4_mapped` (e.g., `::ffff:127.0.0.1`), it unwraps to the inner IPv4 address *before* testing properties and `BLOCKED_NETWORKS`.
  - Checks Python `ipaddress` flags (`is_loopback`, `is_private`, `is_link_local`, `is_multicast`, `is_reserved`, `is_unspecified`) OR membership in `BLOCKED_NETWORKS`.

- **`validate_url_ssrf(url)`** ([ssrf.py](../../mcp_server/tools/ssrf.py#L70-L142))
  - **Step 1 (`L82-L92`):** Strips input, parses with `urlparse`, rejects anything other than `http` / `https` (blocking `file://`, `ftp://`, `gopher://`).
  - **Step 2 (`L94-L102`):** Requires a non-empty `parsed.hostname`; blocks `BLOCKED_HOSTNAMES` and any subdomain matching `*.localhost`.
  - **Step 3 (`L105-L116`):** Strips square brackets (`[...]`) and attempts `ipaddress.ip_address(...)`. If it is a raw IP literal, immediately validates via `_is_ip_blocked` and returns without touching DNS.
  - **Step 4–5 (`L118-L142`):** Calls `socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)` and iterates over **every** returned `A`/`AAAA` sockaddr record—if *any* resolved IP is blocked (e.g., dual-stack hostname returning one public IP and one private IP), the entire URL is rejected.
  - **Invariants & Edge Cases:** Because `validate_url_ssrf` calls `socket.getaddrinfo` separately prior to `httpx.AsyncClient.get`, a determined attacker with a 0-TTL DNS server could theoretically swap IPs between `getaddrinfo` and `httpx`'s own socket connect (classic TOCTOU DNS rebinding window unless transport-level IP pinning is used). Additionally, `socket.getaddrinfo` is synchronous blocking I/O inside callers unless run on fast local caches.

- **`safe_fetch_with_redirect_check(client, url, max_redirects=5, **kwargs)`** ([ssrf.py](../../mcp_server/tools/ssrf.py#L145-L192))
  - **Design Rationale ("Why"):** Standard `httpx` auto-redirects bypass URL pre-validation (`http://public.site -> 302 Location: http://127.0.0.1:6333`). Here, every hop runs `validate_url_ssrf(current_url)` (`L170`), sends `client.get(..., follow_redirects=False)` (`L173`), resolves relative `Location` headers via `urljoin(current_url, location)` (`L182`), and enforces `max_redirects = 5` (`L184-L190`).
  - **Subtle Edge Case (`L177-L179`):** If a `3xx` response omits a `location` header altogether, the function returns that response directly rather than looping or throwing.

---

### 4.3 [mcp_server/tools/scraper.py](../../mcp_server/tools/scraper.py) (144 lines)

Downloads approved web pages and extracts token-efficient Markdown for downstream RAG chunking.

- **Headers & Safety Limits** ([scraper.py](../../mcp_server/tools/scraper.py#L13-L35))
  - `DEFAULT_BROWSER_HEADERS` (`L13-L23`): Desktop Chrome User-Agent and `Accept-Encoding: gzip, deflate` (avoids requiring optional `brotli` decoders).
  - `MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024` (`L26`): 5 MB cap to stop zip-bombs / multi-hundred-MB downloads.
  - `ALLOWED_CONTENT_TYPES` (`L29-L35`): Accepts HTML, plain text, XHTML, and XML; skips PDFs/binaries.

- **`_extract_with_beautifulsoup(html_content)`** ([scraper.py](../../mcp_server/tools/scraper.py#L38-L65))
  - Fallback invoked when Trafilatura returns empty output.
  - Decomposes 11 boilerplate/non-text tags (`script`, `style`, `nav`, `header`, `footer`, `aside`, `form`, `noscript`, `svg`, `button`, `iframe` at `L43-L58`), extracts newline-joined text (`L61`), and collapses 3+ blank lines (`L64`).

- **`fetch_page_markdown(url, max_length=100_000, timeout=15.0, headers=None)`** ([scraper.py](../../mcp_server/tools/scraper.py#L68-L144))
  - Pre-validates `url` (`L90`), opens an `httpx.AsyncClient(verify=True)` with `connect=10.0` (`L95-L99`), fetches via `safe_fetch_with_redirect_check(..., max_redirects=5)` (`L100-L104`), and checks `response.raise_for_status()` (`L106`).
  - **Design Rationale ("Why") — Soft Error Strings vs. Exceptions (`L109-L118`, `L136-L137`):** Unsupported content types, >5 MB pages, and unextractable empty pages return human-readable marker strings (`"[Error: Unsupported content type ...]"`, `"[No readable content ...]"`), whereas SSRF violations and HTTP status/network failures **raise** (`SSRFSecurityError`, `httpx.HTTPError`). Wait—notice `response.content` is already downloaded into memory by `client.get` before `len(response.content) > MAX_DOWNLOAD_BYTES` runs at `L114` (it is not streamed incrementally).
  - **Primary Extraction (`L123-L130`):** Calls `trafilatura.extract(..., output_format="markdown", include_links=True, include_images=False, include_tables=True, no_fallback=False)` to preserve tables and hyperlinks while discarding images.
  - **Truncation (`L140-L142`):** Clips output cleanly to `max_length` inclusive of the `... [Content truncated at ...]` suffix.

---

### 4.4 [mcp_server/tools/search.py](../../mcp_server/tools/search.py) (466 lines)

Executes web searches that resist both search-engine throttling and noisy LLM-generated queries.

- **Stopwords, Generic Terms & Junk Filters** ([search.py](../../mcp_server/tools/search.py#L18-L97))
  - `_SEARCH_STOPWORDS` (`L18-L23`): Drops filler words (`"compare"`, `"overview"`, `"versus"`, `"vs"`, etc.).
  - `GENERIC_SEARCH_TERMS` (`L25-L34`): Words like `"benchmark"`, `"gpu"`, `"memory"`, `"performance"`, `"system"` that commonly cause false-positive lexical matches on irrelevant articles.
  - `_JUNK_HOST_EXACT`, `_JUNK_DOMAIN_PREFIXES`, `_JUNK_PATH_MARKERS` (`L36-L91`): Blocks search portals (`bing.com`, `google.*`, `copilot.com`), video sites (`youtube.com`, `tiktok.com`), e-commerce/maps/store-finders (`lidl.`, `aldi.`, `amazon.`, `yelp.`), and `/search?` endpoints.

- **Query Sanitization & Relevance Filtering** ([search.py](../../mcp_server/tools/search.py#L100-L221))
  - `sanitize_search_query(query, max_words=7, max_chars=90)` (`L100-L119`): Removes `etc.`, brackets/quotes, converts slash-grouped variants like `4090/4095` into spaces (using negative lookbehinds `(?<!:)(?<!/)` at `L110` so `https://` URLs aren't mangled), and enforces concise 7-word / 90-char search-engine-friendly lengths.
  - `is_junk_url(url)` (`L122-L149`): Validates `http`/`https` scheme + non-empty netloc, checks exact/prefix/path blocklists, and drops root landing URLs carrying Bing `msockid` tracking parameters (`L146-L147`).
  - `extract_relevance_terms(text)` (`L152-L166`): Extracts alphanumeric tokens `len >= 2` not in stopwords, **plus** joined hyphenated compounds (`"flashattention-3"` -> `"flashattention3"` at `L162-L165`).
  - `score_result_relevance` (`L169-L180`) & `filter_relevant_results(results, query, min_overlap=1, required_query=None)` (`L183-L221`):
    - **Crucial Design Decision (`L191-L193`, `L205-L206`):** Computes `distinctive_req = req_terms - GENERIC_SEARCH_TERMS`. If distinctive terms exist (e.g., `"ryzen"` or `"avx512"`), a result **must** match at least one distinctive anchor term (`anchor_overlap >= 1`)—matching only `"gpu"` or `"memory"` is rejected!
    - Sorts survivors by `(score, -idx)` descending (`L220`), preserving original search-engine rank on score ties.

- **Backoff & Multi-Backend Waterfall (`DDG -> SearXNG -> Tavily`)** ([search.py](../../mcp_server/tools/search.py#L224-L466))
  - `_sync_ddg_search` (`L224-L258`): Tries `DDGS().text(..., backend="auto")` first, then `"duckduckgo"` if empty/failing (`L232`).
  - `_search_duckduckgo_with_backoff` (`L261-L294`):
    - Wraps blocking `DDGS` in `asyncio.to_thread(...)` (`L273-L276`). Notice the deliberate `if region == "wt-wt"` two-arg call (`L273-L274`) so unit-test stubs expecting `(query, max_results)` do not break!
    - Retries only on **exceptions** with `base_backoff_sec * (2 ** attempt) + random.uniform(0.1, 0.5)` (`L285`); an un-excepted empty list returns `[]` immediately (`L280`).
  - `_search_searxng` (`L297-L325`) & `_search_tavily` (`L328-L356`): HTTP JSON adapters via `httpx.AsyncClient(timeout=10.0)`.
  - `web_search` (`L359-L466`):
    - Tries DDG -> `SEARXNG_BASE_URL` -> `TAVILY_API_KEY`.
    - **Important Edge Case (`L408-L414`, `L457-L466`):** If DDG succeeds with 5 raw results, but **0** pass `filter_relevant_results`, `web_search` treats that as an empty result and still cascades to SearXNG/Tavily. However, if all configured backends succeed without raising exceptions and return `[]` (`any_backend_succeeded and not errors` at `L457`), it returns `[]` cleanly rather than throwing `SearchBackendError` (which only triggers when `errors` is non-empty and nothing succeeded at `L460-L464`).

---

### 4.5 [mcp_server/server.py](../../mcp_server/server.py) (92 lines)

Exposes the exact in-process tools as a standalone Anthropic Model Context Protocol server.

- **`create_mcp_server()`** ([server.py](../../mcp_server/server.py#L12-L53))
  - Instantiates `MCPServer(name="deepsearch-tools", version="0.1.0", ...)` (`L14-L18`) from `mcp.server.mcpserver`.
  - Registers `@server.tool(name="web_search")` (`L20-L35`), calling `await web_search(...)` and serializing `SearchResult` models via `[r.model_dump() for r in results]`.
  - Registers `@server.tool(name="fetch_page_markdown")` (`L37-L51`), forwarding `url` and `max_length` (default `100000`).
  - **Design Rationale ("Why"):** Keeping `mcp_server/tools/` pure Python async functions lets `agent/nodes/search.py` invoke them with 0 ms IPC overhead while `server.py` remains a thin JSON-RPC adapter.

- **`main()` CLI** ([server.py](../../mcp_server/server.py#L56-L92))
  - Parses `--transport` (`stdio` default or `sse`, overridable via `MCP_TRANSPORT`), `--host` (`127.0.0.1` / `MCP_SERVER_HOST`), and `--port` (`8001` / `MCP_SERVER_PORT`), then runs `server.run(...)`.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 02 (Safe Web Search, SSRF Protection, Scraping & MCP Server)** in `DeepSearchLocal`. Read `mcp_server/tools/ssrf.py`, `mcp_server/tools/scraper.py`, `mcp_server/tools/search.py`, and `mcp_server/server.py`. Walk me through: (1) every step of `validate_url_ssrf` and `safe_fetch_with_redirect_check` including the IPv4-mapped IPv6 bypass defense and any residual DNS-rebinding nuance, (2) why `fetch_page_markdown` returns error strings for unsupported content types instead of raising exceptions, and (3) how `filter_relevant_results` separates `GENERIC_SEARCH_TERMS` from anchor terms. Then quiz me on edge cases.

### Self-Check Questions

1. **How does `ssrf.py` defeat an attack using `http://[::ffff:127.0.0.1]/` or a `302` redirect from a public domain to `http://127.0.0.1:6333`?**
   <details>
   <summary>Answer</summary>
   <code>_is_ip_blocked</code> detects <code>isinstance(ip, IPv6Address) and ip.ipv4_mapped</code> and unwraps <code>ip = ip.ipv4_mapped</code> before checking private ranges. For redirects, <code>safe_fetch_with_redirect_check</code> sets <code>follow_redirects=False</code> and re-runs <code>validate_url_ssrf</code> on every resolved <code>Location</code> hop up to <code>max_redirects=5</code>.
   </details>

2. **In `search.py`, what is the difference between a backend returning results that fail `filter_relevant_results` versus raising an exception?**
   <details>
   <summary>Answer</summary>
   Both trigger fallback checking to SearXNG/Tavily if configured. However, if all checked backends finish without raising exceptions and return 0 relevant items, <code>web_search</code> returns <code>[]</code> (<code>any_backend_succeeded and not errors</code>), whereas <code>SearchBackendError</code> is only raised when at least one backend threw an exception and none yielded relevant results.
   </details>

3. **Why does `sanitize_search_query` use negative lookbehinds `(?<!:)(?<!/)` when splitting slashes into spaces?**
   <details>
   <summary>Answer</summary>
   So hardware/model combos like <code>4090/4095</code> expand into <code>4090 4095</code> for search engines while <code>http://</code> or <code>https://</code> protocols inside URLs are left intact.
   </details>

4. **Why does `agent/nodes/search.py` NOT talk to `mcp_server/server.py` over `stdio` or `sse`?**
   <details>
   <summary>Answer</summary>
   To eliminate JSON-RPC serialization and pipe/socket latency across dozens of search/scrape calls per research loop; <code>mcp_server/server.py</code> exists purely so external MCP clients (Claude Desktop, Cursor) can reuse the exact same validated Python tools.
   </details>
