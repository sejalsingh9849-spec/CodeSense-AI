"""Phase 6: Retrieval Evaluation Benchmark.

Compares 4 retrieval pipelines on 25 developer queries against pallets/flask:
  1. Naive Fixed-Size Chunking (600 chars, no AST metadata) + Dense Vectors
  2. Tree-sitter AST Chunking + BM25 Keyword-Only
  3. Tree-sitter AST Chunking + Dense Vectors Only (bge-small)
  4. CodeSense AI: Tree-sitter AST + Hybrid (Dense + BM25 + RRF)

Metrics:
  - Recall@1, Recall@3, Recall@5
  - MRR@5 (Mean Reciprocal Rank)
  - Symbol Integrity: % of top hits containing the complete, uncut function/class
  - Median query latency (ms)

Run:  python -m codesense.benchmark
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass

from codesense.chunker import CodeChunk, chunk_repo
from codesense.ingest import SourceFile, load_repo
from codesense.search import (
    CANDIDATES,
    RRF_K,
    SECONDARY_PENALTY,
    CodeIndex,
    _is_secondary,
    get_embedder,
)


@dataclass(frozen=True)
class EvalCase:
    query: str
    file: str
    symbol: str   # qualified ASTchunk name in `file`, e.g. "render_template" or "Flask.url_for"


BENCHMARK_REPO = "https://github.com/pallets/flask"
STAYSCAPE_BENCHMARK_REPO = (
    "https://github.com/sejalsingh9849-spec/StayScape"
)

# Separate JavaScript/Express benchmark on StayScape (functions, classes,
# CommonJS exports, Mongoose schemas, and individual Express HTTP routes).
STAYSCAPE_BENCHMARK: list[EvalCase] = [
    EvalCase(
        "connect to MongoDB database using MONGO_URI",
        "app.js",
        "main",
    ),
    EvalCase(
        "seed and initialize the database with sample listing data",
        "init/index.js",
        "initDB",
    ),
    EvalCase(
        "custom ExpressError class with HTTP statusCode and message",
        "utils/ExpressError.js",
        "ExpressError",
    ),
    EvalCase(
        "Mongoose listing schema with title description image price location country",
        "models/listing.js",
        "<module>",
    ),
    EvalCase(
        "wrap async Express route handlers and forward rejected promises to next",
        "utils/wrapAsync.js",
        "wrapAsync",
    ),
    EvalCase(
        "GET route to fetch all listings and render listings index page",
        "app.js",
        "GET /listings",
    ),
    EvalCase(
        "POST route to validate and save a newly created listing",
        "app.js",
        "POST /listings",
    ),
    EvalCase(
        "PUT route to update an existing listing by id in MongoDB",
        "app.js",
        "PUT /listings/:id",
    ),
    EvalCase(
        "DELETE route to remove a listing by id using findByIdAndDelete",
        "app.js",
        "DELETE /listings/:id",
    ),
    EvalCase(
        "Express error handling middleware rendering error.ejs with statusCode",
        "app.js",
        "app.use",
    ),
]

# 25 realistic developer queries (15 natural-language conceptual + 10 structural/mixed)
FLASK_BENCHMARK: list[EvalCase] = [
    EvalCase("how are HTML templates rendered with context variables", "src/flask/templating.py", "render_template"),
    EvalCase("where are signed session cookies serialized with itsdangerous", "src/flask/sessions.py", "SecureCookieSessionInterface"),
    EvalCase("convert a view function return tuple into a Response object", "src/flask/app.py", "Flask.make_response"),
    EvalCase("store one-time notification messages across redirects", "src/flask/helpers.py", "flash"),
    EvalCase("serve a file safely from a directory without path traversal", "src/flask/helpers.py", "send_from_directory"),
    EvalCase("keep request context active while iterating a streaming generator", "src/flask/helpers.py", "stream_with_context"),
    EvalCase("load configuration settings from a file path in an environment variable", "src/flask/config.py", "Config.from_envvar"),
    EvalCase("dispatch an incoming HTTP request to its matched view function", "src/flask/app.py", "Flask.dispatch_request"),
    EvalCase("decorator to register a custom handler for HTTP error codes", "src/flask/sansio/scaffold.py", "Scaffold.errorhandler"),
    EvalCase("class-based view dispatching HTTP GET and POST to class methods", "src/flask/views.py", "MethodView"),
    EvalCase("modify session data inside a test client context manager", "src/flask/testing.py", "FlaskClient.session_transaction"),
    EvalCase("build a URL path for a named endpoint and keyword arguments", "src/flask/app.py", "Flask.url_for"),
    EvalCase("run teardown callbacks when the application context pops", "src/flask/app.py", "Flask.do_teardown_appcontext"),
    EvalCase("raise an HTTP status error code immediately to abort a request", "src/flask/helpers.py", "abort"),
    EvalCase("serialize arguments into a JSON HTTP Response with application/json", "src/flask/json/__init__.py", "jsonify"),
    EvalCase("register a URL route rule and endpoint on an app or blueprint", "src/flask/sansio/scaffold.py", "Scaffold.add_url_rule"),
    EvalCase("handle uncaught HTTPException and route to registered error handler", "src/flask/app.py", "Flask.handle_http_exception"),
    EvalCase("load FLASK_ prefixed environment variables into app config", "src/flask/config.py", "Config.from_prefixed_env"),
    EvalCase("load Jinja templates across the app and registered blueprints", "src/flask/templating.py", "DispatchingJinjaLoader"),
    EvalCase("compact tagged JSON serializer for UUID, datetime, and Markup", "src/flask/json/tag.py", "TaggedJSONSerializer"),
    EvalCase("CLI command that prints all registered URL routes and methods", "src/flask/cli.py", "routes_command"),
    EvalCase("check whether a request context is currently active", "src/flask/ctx.py", "has_request_context"),
    EvalCase("read .env and .flaskenv environment files for the flask CLI", "src/flask/cli.py", "load_dotenv"),
    EvalCase("mount and register a Blueprint onto the Flask application", "src/flask/sansio/app.py", "App.register_blueprint"),
    EvalCase("main WSGI application callable pushing request context", "src/flask/app.py", "Flask.wsgi_app"),
]


def naive_chunk_repo(files: list[SourceFile], size: int = 600, overlap: int = 60) -> list[CodeChunk]:
    """Baseline fixed-character chunker (typical tutorial RAG without Tree-sitter)."""
    chunks: list[CodeChunk] = []
    for f in files:
        text = f.content
        if not text.strip():
            continue
        step = max(1, size - overlap)
        for idx, start in enumerate(range(0, len(text), step)):
            piece = text[start:start + size]
            if not piece.strip():
                continue
            start_line = text.count("\n", 0, start) + 1
            end_line = start_line + piece.count("\n")
            chunks.append(
                CodeChunk(
                    id=f"{f.path}::naive_{idx}",
                    file_path=f.path,
                    kind="fragment",
                    name=f"chunk_{idx}",
                    signature="",
                    docstring="",
                    start_line=start_line,
                    end_line=end_line,
                    code=piece,
                )
            )
            if start + size >= len(text):
                break
    return chunks


class _RawCodeChunk(CodeChunk):
    """Naive baseline embeds raw code slice without Tree-sitter AST metadata headers."""

    def embedding_text(self) -> str:
        return self.code


def _to_raw_chunks(chunks: list[CodeChunk]) -> list[CodeChunk]:
    return [_RawCodeChunk(**c.__dict__) for c in chunks]


def _dense_only(index: CodeIndex, query: str, k: int = 5) -> list[CodeChunk]:
    ids = index._dense(query, k)
    return [index.by_id[cid] for cid in ids]


def _bm25_only(index: CodeIndex, query: str, k: int = 5) -> list[CodeChunk]:
    ids = index._sparse(query, CANDIDATES)
    scored = {cid: 1.0 / (RRF_K + rank) for rank, cid in enumerate(ids, 1)}
    for cid in scored:
        if _is_secondary(index.by_id[cid].file_path):
            scored[cid] *= SECONDARY_PENALTY
    ranked = sorted(scored, key=scored.get, reverse=True)[:k]
    return [index.by_id[cid] for cid in ranked]


def _hybrid(index: CodeIndex, query: str, k: int = 5) -> list[CodeChunk]:
    return [r.chunk for r in index.search(query, k=k, rerank=False)]


def _overlaps(chunk: CodeChunk, gt: CodeChunk) -> bool:
    if chunk.file_path != gt.file_path:
        return False
    overlap_start = max(chunk.start_line, gt.start_line)
    overlap_end = min(chunk.end_line, gt.end_line)
    return overlap_end >= overlap_start


def _is_complete(chunk: CodeChunk, gt: CodeChunk) -> bool:
    return (
        chunk.file_path == gt.file_path
        and chunk.start_line <= gt.start_line
        and chunk.end_line >= gt.end_line
    )


def evaluate_mode(name: str, search_fn, cases: list[tuple[EvalCase, CodeChunk]]) -> dict:
    r1 = r3 = r5 = 0
    mrr = 0.0
    complete_hits = 0
    total_hits = 0
    latencies_ms: list[float] = []

    for case, gt in cases:
        t0 = time.perf_counter()
        preds = search_fn(case.query, 5)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        hit_rank = None
        for rank, ch in enumerate(preds, 1):
            if _overlaps(ch, gt):
                hit_rank = rank
                total_hits += 1
                if _is_complete(ch, gt):
                    complete_hits += 1
                break

        if hit_rank is not None:
            if hit_rank <= 1:
                r1 += 1
            if hit_rank <= 3:
                r3 += 1
            if hit_rank <= 5:
                r5 += 1
            mrr += 1.0 / hit_rank

    n = len(cases)
    return {
        "name": name,
        "recall@1": round(100 * r1 / n, 1),
        "recall@3": round(100 * r3 / n, 1),
        "recall@5": round(100 * r5 / n, 1),
        "mrr@5": round(mrr / n, 3),
        "integrity": round(100 * complete_hits / max(1, total_hits), 1),
        "p50_ms": round(statistics.median(latencies_ms), 1),
    }


def _resolve_eval_cases(
    chunks: list[CodeChunk], cases: list[EvalCase]
) -> list[tuple[EvalCase, CodeChunk]]:
    by_key: dict[tuple[str, str], CodeChunk] = {}
    for c in chunks:
        key = (c.file_path, c.name)
        prev = by_key.get(key)
        if prev is None or (c.end_line - c.start_line) > (prev.end_line - prev.start_line):
            by_key[key] = c

    resolved: list[tuple[EvalCase, CodeChunk]] = []
    for case in cases:
        gt = by_key.get((case.file, case.symbol))
        if gt is None:
            raise KeyError(
                f"Ground truth symbol not found: {case.file}::{case.symbol}"
            )
        resolved.append((case, gt))
    return resolved


def _validate_stayscape(repo, chunks: list[CodeChunk]) -> tuple[list[str], list[CodeChunk], list[CodeChunk]]:
    js_files = [f.path for f in repo.files if f.language == "javascript"]
    if not js_files:
        raise AssertionError("StayScape: no .js files were collected")
    if any(f.language == "python" for f in repo.files):
        raise AssertionError("StayScape: benchmark should not require Python files")

    if not any(c.name == "main" and c.file_path == "app.js" for c in chunks):
        raise AssertionError("StayScape: JavaScript function `main` was not extracted")
    if not any(c.name == "ExpressError" and c.kind == "class" for c in chunks):
        raise AssertionError("StayScape: JavaScript class `ExpressError` was not extracted")

    route_chunks = [
        c for c in chunks
        if c.file_path == "app.js"
        and "app.get(" in c.code
        and "/listings" in c.code
    ]
    if not route_chunks:
        raise AssertionError("StayScape: Express routes were not indexed")

    model_chunks = [
        c for c in chunks
        if c.file_path == "models/listing.js"
        and "mongoose.model" in c.code
        and "Schema" in c.code
    ]
    if not model_chunks:
        raise AssertionError("StayScape: Mongoose model was not indexed")

    return js_files, route_chunks, model_chunks


def run_stayscape_benchmark() -> list[dict]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    repo = load_repo(STAYSCAPE_BENCHMARK_REPO)
    ast_chunks = chunk_repo(repo.files)
    js_files, route_chunks, model_chunks = _validate_stayscape(repo, ast_chunks)
    resolved = _resolve_eval_cases(ast_chunks, STAYSCAPE_BENCHMARK)

    print(
        f"\nBenchmarking on {repo.name} ({len(repo.files)} files, "
        f"{len(js_files)} JS files, {len(resolved)} queries)"
    )
    print(
        f"Express route chunks: {len(route_chunks)} | "
        f"Mongoose model chunks: {len(model_chunks)}"
    )
    get_embedder()

    ast_index = CodeIndex(repo.name, ast_chunks, namespace="repo")
    naive_chunks = _to_raw_chunks(
        naive_chunk_repo(repo.files, size=600, overlap=60)
    )
    print(f"AST chunks: {len(ast_chunks)} | Naive 600-char chunks: {len(naive_chunks)}")
    naive_index = CodeIndex(
        repo.name, naive_chunks, namespace="stayscape_naive600"
    )

    modes = [
        ("Naive 600-char + Dense", lambda q, k: _dense_only(naive_index, q, k)),
        ("Tree-sitter AST + BM25", lambda q, k: _bm25_only(ast_index, q, k)),
        ("Tree-sitter AST + Dense", lambda q, k: _dense_only(ast_index, q, k)),
        ("CodeSense Hybrid (AST+RRF)", lambda q, k: _hybrid(ast_index, q, k)),
    ]
    rows = [evaluate_mode(name, fn, resolved) for name, fn in modes]

    print("\n" + "-" * 86)
    print(f"{'Pipeline':<28} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR@5':>8} {'Integrity':>11} {'p50 ms':>9}")
    print("-" * 86)
    for r in rows:
        print(
            f"{r['name']:<28} "
            f"{r['recall@1']:>6.1f}% "
            f"{r['recall@3']:>6.1f}% "
            f"{r['recall@5']:>6.1f}% "
            f"{r['mrr@5']:>8.3f} "
            f"{r['integrity']:>10.1f}% "
            f"{r['p50_ms']:>8.1f}"
        )
    print("-" * 86 + "\n")

    # Confirm hybrid search returns a chunk overlapping the expected file/range.
    for case, gt in resolved:
        preds = _hybrid(ast_index, case.query, 5)
        if not any(_overlaps(ch, gt) for ch in preds):
            raise AssertionError(
                f"StayScape search did not return {case.file}::{case.symbol} "
                f"(expected lines {gt.start_line}-{gt.end_line}) for query: {case.query}"
            )

    return rows


def run_benchmark() -> list[dict]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    repo = load_repo(BENCHMARK_REPO)
    ast_chunks = chunk_repo(repo.files)

    # Resolve ground-truth AST spans (pick longest definition when overloaded/@overload)
    by_key: dict[tuple[str, str], CodeChunk] = {}
    for c in ast_chunks:
        key = (c.file_path, c.name)
        prev = by_key.get(key)
        if prev is None or (c.end_line - c.start_line) > (prev.end_line - prev.start_line):
            by_key[key] = c

    resolved: list[tuple[EvalCase, CodeChunk]] = []
    for case in FLASK_BENCHMARK:
        gt = by_key.get((case.file, case.symbol))
        if gt is None:
            raise KeyError(f"Ground truth symbol not found: {case.file}::{case.symbol}")
        resolved.append((case, gt))

    print(f"\nBenchmarking on {repo.name} ({len(repo.files)} files, {len(resolved)} queries)")
    get_embedder()  # warm model before timing

    ast_index = CodeIndex(repo.name, ast_chunks, namespace="repo")
    naive_chunks = _to_raw_chunks(naive_chunk_repo(repo.files, size=600, overlap=60))
    print(f"AST chunks: {len(ast_chunks)} | Naive 600-char chunks: {len(naive_chunks)}")
    naive_index = CodeIndex(repo.name, naive_chunks, namespace="naive600")

    modes = [
        ("Naive 600-char + Dense", lambda q, k: _dense_only(naive_index, q, k)),
        ("Tree-sitter AST + BM25", lambda q, k: _bm25_only(ast_index, q, k)),
        ("Tree-sitter AST + Dense", lambda q, k: _dense_only(ast_index, q, k)),
        ("CodeSense Hybrid (AST+RRF)", lambda q, k: _hybrid(ast_index, q, k)),
    ]

    rows = [evaluate_mode(name, fn, resolved) for name, fn in modes]

    print("\n" + "-" * 86)
    print(f"{'Pipeline':<28} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR@5':>8} {'Integrity':>11} {'p50 ms':>9}")
    print("-" * 86)
    for r in rows:
        print(
            f"{r['name']:<28} "
            f"{r['recall@1']:>6.1f}% "
            f"{r['recall@3']:>6.1f}% "
            f"{r['recall@5']:>6.1f}% "
            f"{r['mrr@5']:>8.3f} "
            f"{r['integrity']:>10.1f}% "
            f"{r['p50_ms']:>8.1f}"
        )
    print("-" * 86 + "\n")
    return rows


if __name__ == "__main__":
    import sys

    if "--stayscape" in sys.argv:
        run_stayscape_benchmark()
    else:
        run_benchmark()
