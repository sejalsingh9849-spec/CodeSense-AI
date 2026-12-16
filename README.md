# CodeSense AI — Local Semantic & Structural Code Search Engine

Ask natural-language questions about **any GitHub repository or local codebase** (*"where are signed session cookies serialized?"*, *"how are URL routes registered?"*) and retrieve the exact functions, methods, and classes with **clickable GitHub `file:line` links**.

Runs **100% locally on CPU** — **zero API keys**, zero cloud dependencies, and no source code ever leaves your machine.

---

## Architecture

```mermaid
flowchart LR
    A["GitHub URL or Local Path"] --> B["Repo Ingestion\n(ZIP Stream + Noise Filter)"]
    B --> C["Tree-sitter AST Chunker\n(Functions / Classes / Methods)"]
    C --> D1["Dense Index\nFastEmbed bge-small + ChromaDB"]
    C --> D2["Lexical Index\nCode-Aware Tokenization + BM25"]
    Q["Developer Query"] --> D1
    Q --> D2
    D1 --> E["Reciprocal Rank Fusion (RRF)\n+ Optional Cross-Encoder Rerank"]
    D2 --> E
    E --> F["Ranked Code Symbols\n(file:Lstart-Lend)"]
    F -. "Optional (if Ollama installed)" .-> G["Streamed Cited Explanation\n(SSE)"]
```

### Key Engineering Decisions

1. **Keyless Repository Ingestion ([`codesense/ingest.py`](codesense/ingest.py)):** Fetches public repositories via single-request `codeload.github.com` ZIP archives (bypassing GitHub REST API's 60 req/hr unauthenticated rate limit), enforces zip-slip path traversal protection, caches on disk, and filters non-source noise (`venv`, `node_modules`, `__pycache__`, binaries).
2. **Context-Enriched Tree-sitter AST Chunking ([`codesense/chunker.py`](codesense/chunker.py)):** Parses concrete syntax trees via `tree-sitter-python` instead of arbitrary character windows. Preserves decorators (`@app.route`), splits oversized classes (`>120` lines) into qualified `Class.method` chunks, and prepends structural headers (`file_path`, symbol kind, qualified name, docstring) prior to embedding.
3. **Hybrid Search with Reciprocal Rank Fusion ([`codesense/search.py`](codesense/search.py)):**
   - **Semantic Retriever:** Local ONNX embeddings (`BAAI/bge-small-en-v1.5` via `FastEmbed`) persisted in `ChromaDB` with SHA-1 content fingerprinting (skips re-embedding unchanged repos) and length-bucketed batching.
   - **Lexical Retriever:** Custom code-aware `BM25Okapi` tokenizer that splits `camelCase`, `PascalCase`, `snake_case`, and acronyms (`verifyJWTToken` -> `verifi`, `jwt`, `token`) with Snowball stemming.
   - **Rank Fusion & Source Prioritization:** Merges dense and lexical rankings via parameter-free Reciprocal Rank Fusion ($\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}(d)}$), prioritizes production source files over tests/docs unless queried explicitly, and supports opt-in local cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
4. **Graceful Local RAG Streaming ([`codesense/answer.py`](codesense/answer.py)):** Retrieval works standalone without any LLM. When local [Ollama](https://ollama.com) is running, `/api/ask` streams grounded explanations with inline `[1]` citations over Server-Sent Events (SSE).
5. **FastAPI + Zero-Dependency Dark UI ([`codesense/api.py`](codesense/api.py), [`codesense/static/index.html`](codesense/static/index.html)):** Background indexing jobs with live progress polling, sub-50ms search endpoint, SSE streaming endpoint, and clickable GitHub line-range deep links.

---

## Retrieval Benchmark (`pallets/flask`, 83 files, 25 developer queries)

Reproduce locally anytime with `python -m codesense.benchmark`:

| Pipeline | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Symbol Integrity | Median Latency (`p50`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive 600-char + Dense *(tutorial RAG baseline)* | 1,134 | 40.0% | 60.0% | 76.0% | 0.520 | 0.0% | 27.5 ms |
| Tree-sitter AST + BM25 *(keyword only)* | 789 | 60.0% | 88.0% | 96.0% | 0.756 | 100.0% | 4.6 ms |
| Tree-sitter AST + Dense *(vector only)* | 789 | 64.0% | 80.0% | 88.0% | 0.733 | 100.0% | 26.8 ms |
| **CodeSense Hybrid (Tree-sitter AST + RRF)** | **789** | **76.0%** | **96.0%** | **100.0%** | **0.857** | **100.0%** | **32.7 ms** |

**Highlights:**
- **+36 percentage points Recall@1** (`40.0% -> 76.0%`), **100% Recall@5**, and **+65% relative MRR@5 improvement** (`0.520 -> 0.857`) over fixed-character dense RAG.
- **30% fewer indexed chunks** (`789` vs `1,134`) while maintaining **100% symbol integrity** (never returning fractured functions).
- **~33 ms median query latency** running 100% offline on a dual-core laptop CPU.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Application
```bash
python -m codesense
```
Open **http://127.0.0.1:8000** in your browser, paste any public GitHub URL (e.g. `https://github.com/pallets/flask`) or local folder path, click **Index repo**, and search in plain English.

### 3. CLI Usage
```bash
# Hybrid code search from terminal
python -m codesense.search https://github.com/pallets/flask \
  "where is session cookie handled" \
  "how are URL routes registered"

# Re-run the 25-query evaluation benchmark
python -m codesense.benchmark

# Run automated unit & API integration tests
pytest -v
```

### 4. Optional: Enable Local AI Explanations (Zero API Keys)
Install [Ollama](https://ollama.com) and pull a lightweight local coder model:
```bash
ollama pull qwen2.5-coder:1.5b
```
The UI automatically detects Ollama and unlocks the **Explain with local AI** checkbox.

### 5. Run with Docker
```bash
docker build -t codesense-ai .
docker run -p 8000:8000 codesense-ai
```

---

## Project Structure

```text
codesense-ai/
├── codesense/
│   ├── __init__.py
│   ├── __main__.py        # CLI server launcher (`python -m codesense`)
│   ├── ingest.py          # Phase 1: GitHub ZIP downloader, zip-slip guard & file filter
│   ├── chunker.py         # Phase 2: Tree-sitter AST parser & context-enriched chunker
│   ├── search.py          # Phase 3: FastEmbed + ChromaDB + code-aware BM25 + RRF
│   ├── answer.py          # Phase 4: Optional local Ollama SSE answer streamer
│   ├── api.py             # Phase 5: FastAPI REST & SSE backend
│   ├── benchmark.py       # Phase 6: 25-query retrieval evaluation benchmark
│   └── static/
│       └── index.html     # Dark-mode developer search UI
├── tests/
│   └── test_codesense.py  # Pytest unit & end-to-end API tests
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```
