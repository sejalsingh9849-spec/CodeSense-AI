# CodeSense AI — Polyglot Semantic & AST Code Search Engine

Ask natural-language questions about **any GitHub repository or local codebase across 25+ programming languages** (*"where are signed session cookies serialized?"*, *"DELETE route to remove a listing by id"*) and retrieve the exact functions, classes, methods, types, and HTTP routes with **clickable GitHub `file:line` links**.

Runs **100% locally on CPU** — **zero API keys**, zero cloud dependencies, and no source code ever leaves your machine.

---

## Supported Languages

- **Full Tree-sitter AST Symbol Extraction (18 languages):** Python, JavaScript (ES6 + CommonJS + Express routes), TypeScript, TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, Swift, Scala, Dart, Lua, Bash.
- **Structure-Aware & Line-Window Indexing:** Markdown (`.md`/`.mdx` heading sections), HTML / EJS / Handlebars / Jinja templates, CSS / SCSS, SQL, GraphQL, Protobuf, Prisma, Terraform (`.tf`), JSON, YAML, TOML, XML, Dockerfile, Makefile.

---

## Architecture

```mermaid
flowchart LR
    A["GitHub URL or Local Path"] --> B["Polyglot Repo Ingestion\n(ZIP Stream + Lockfile/Minified Filter)"]
    B --> C["Multi-Language Tree-sitter Chunker\n(Functions / Classes / Methods / Routes / Sections)"]
    C --> D1["Dense Index\nFastEmbed bge-small + ChromaDB"]
    C --> D2["Lexical Index\nCode-Aware Tokenization + BM25"]
    Q["Developer Query\n(+ Optional Language Filter)"] --> D1
    Q --> D2
    D1 --> E["Reciprocal Rank Fusion (RRF)\n+ Polyglot Test/Doc Prioritization"]
    D2 --> E
    E --> F["Ranked Code Symbols\n(file:Lstart-Lend)"]
    F -. "Optional (if Ollama installed)" .-> G["Streamed Cited Explanation\n(SSE)"]
```

### Key Engineering Decisions

1. **Keyless Polyglot Ingestion ([`codesense/ingest.py`](codesense/ingest.py)):** Fetches public repositories via single-request `codeload.github.com` ZIP archives, enforces zip-slip path traversal protection, skips ecosystem build/dependency folders (`node_modules`, `venv`, `target`, `.next`, `vendor`, `.gradle`), and filters out lockfiles (`package-lock.json`, `yarn.lock`, `Cargo.lock`, `poetry.lock`) and minified bundles (`*.min.js`, single-line bundles).
2. **Multi-Language Tree-sitter AST Chunker ([`codesense/chunker.py`](codesense/chunker.py)):**
   - Maps language-specific Tree-sitter node types across 18 grammars via `tree-sitter-language-pack`.
   - Extracts functions, methods, classes, interfaces/types, CommonJS `module.exports`, TypeScript class arrow-function fields, and Express/router HTTP endpoints (`GET /listings`, `DELETE /listings/:id`).
   - Preserves decorators/attributes (`@app.route`, `#[inline]`), Python docstrings, Javadoc/JSDoc (`/** ... */`), and Rust `///` doc comments.
   - Splits Markdown docs by `#` headings and emits contiguous module blocks with **100% exact source line numbers**.
3. **Hybrid Search with Language Filtering ([`codesense/search.py`](codesense/search.py)):**
   - **Semantic Retriever:** Local ONNX embeddings (`BAAI/bge-small-en-v1.5`) stored in `ChromaDB` with SHA-1 content + language fingerprinting and length-bucketed batching.
   - **Lexical Retriever:** Code-aware `BM25Okapi` tokenizer splitting `camelCase`, `PascalCase`, `snake_case`, and acronyms with Snowball stemming.
   - **Rank Fusion:** Parameter-free Reciprocal Rank Fusion ($\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}(d)}$), language-agnostic test/spec/doc deprioritization (`test_*.py`, `*.spec.ts`, `*_test.go`, `*Test.java`), one-click language filtering, and opt-in cross-encoder reranking.
4. **FastAPI + Interactive Polyglot Web UI ([`codesense/api.py`](codesense/api.py), [`codesense/static/index.html`](codesense/static/index.html)):** Asynchronous background indexing with progress bar, interactive **per-language filter pills**, one-click code copy, clickable GitHub line-range links, and optional local Ollama SSE explanations ([`codesense/answer.py`](codesense/answer.py)).

---

## Retrieval Benchmarks

### 1. Python + Polyglot Repo (`pallets/flask`, 127 files, 25 queries)
Reproduce with `python -m codesense.benchmark`:

| Pipeline | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Symbol Integrity | Median Latency (`p50`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive 600-char + Dense *(tutorial RAG baseline)* | 1,227 | 40.0% | 60.0% | 76.0% | 0.520 | 0.0% | 12.3 ms |
| Tree-sitter AST + BM25 *(keyword only)* | 880 | 56.0% | 88.0% | 96.0% | 0.736 | 100.0% | 1.8 ms |
| Tree-sitter AST + Dense *(vector only)* | 880 | 64.0% | 84.0% | 84.0% | 0.740 | 100.0% | 13.4 ms |
| **CodeSense Hybrid (Tree-sitter AST + RRF)** | **880** | **68.0%** | **100.0%** | **100.0%** | **0.827** | **100.0%** | **15.3 ms** |

### 2. JavaScript / Express / EJS Repo (`StayScape`, 18 files, 10 queries)
Reproduce with `python -m codesense.benchmark --stayscape`:

| Pipeline | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Symbol Integrity | Median Latency (`p50`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive 600-char + Dense *(tutorial RAG baseline)* | 71 | 70.0% | 70.0% | 90.0% | 0.745 | 77.8% | 11.9 ms |
| Tree-sitter AST + BM25 *(keyword only)* | 52 | 70.0% | 100.0% | 100.0% | 0.817 | 100.0% | 0.2 ms |
| Tree-sitter AST + Dense *(vector only)* | 52 | 80.0% | 100.0% | 100.0% | 0.883 | 100.0% | 12.7 ms |
| **CodeSense Hybrid (Tree-sitter AST + RRF)** | **52** | **80.0%** | **100.0%** | **100.0%** | **0.900** | **100.0%** | **14.0 ms** |

---

## Quick Start

```bash
pip install -r requirements.txt

# Launch Web UI at http://127.0.0.1:8000
python -m codesense

# Run 38 unit & integration tests
pytest -v

# Run Python and JavaScript retrieval benchmarks
python -m codesense.benchmark
python -m codesense.benchmark --stayscape
```
