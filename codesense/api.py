"""Phase 5: FastAPI backend.

Endpoints
  GET  /                       web UI
  GET  /api/health             server + Ollama status
  POST /api/index              start indexing a repo (runs in background)
  GET  /api/index/status       poll indexing progress
  POST /api/search             hybrid code search -> ranked chunks with file:line
  POST /api/ask                Server-Sent Events: results first, then streamed local-LLM answer

Run:  uvicorn codesense.api:app --port 8000
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from codesense.answer import OLLAMA_MODEL, ollama_status, stream_answer
from codesense.ingest import parse_github_url
from codesense.search import CodeIndex, SearchResult, build_index

app = FastAPI(title="CodeSense AI", version="1.0",
              description="Local semantic code search for any GitHub repo. No API keys.")

STATIC = Path(__file__).parent / "static"


# ---------- in-memory job registry ----------

class Job:
    def __init__(self, source: str):
        self.source = source
        self.state: Literal["queued", "indexing", "ready", "error"] = "queued"
        self.message = "Queued"
        self.done = 0
        self.total = 0
        self.index: CodeIndex | None = None
        self.started = time.time()
        self.seconds = 0.0


_jobs: dict[str, Job] = {}
_lock = threading.Lock()        # protects _jobs
_index_lock = threading.Lock()  # one embedding job at a time (CPU/RAM friendly)


def repo_key(source: str) -> str:
    gh = parse_github_url(source)
    if gh:
        owner, repo, ref = gh
        return f"github:{owner}/{repo}@{ref}".lower()
    return "local:" + str(Path(source).expanduser().resolve()).lower()


def _run_job(job: Job):
    def progress(done: int, total: int):
        job.done, job.total = done, total
        job.message = f"Embedding code chunks {done}/{total}"

    with _index_lock:
        try:
            job.state, job.message = "indexing", "Downloading and parsing repo"
            job.index = build_index(job.source, progress=progress)
            job.total = job.done = len(job.index.chunks)
            n_langs = len(job.index.language_counts())
            job.state = "ready"
            job.message = ("Loaded from cache" if job.index.was_cached else "Indexed") + \
                          f": {len(job.index.chunks)} chunks across {n_langs} language{'s' if n_langs != 1 else ''}"
        except Exception as e:  # surface any failure (bad URL, private repo, network)
            job.state, job.message = "error", str(e)
        finally:
            job.seconds = round(time.time() - job.started, 1)


def _get_ready_index(source: str) -> CodeIndex:
    job = _jobs.get(repo_key(source))
    if job is None:
        raise HTTPException(404, "Repo not indexed yet. POST /api/index first.")
    if job.state != "ready":
        raise HTTPException(409, f"Repo not ready: {job.state} ({job.message})")
    return job.index


def _blob_url(source: str, path: str, start: int, end: int) -> str | None:
    gh = parse_github_url(source)
    if not gh:
        return None
    owner, repo, ref = gh
    return f"https://github.com/{owner}/{repo}/blob/{ref}/{path}#L{start}-L{end}"


def _serialize(source: str, results: list[SearchResult]) -> list[dict]:
    out = []
    for r in results:
        c = r.chunk
        out.append({
            "file_path": c.file_path, "start_line": c.start_line, "end_line": c.end_line,
            "kind": c.kind, "name": c.name, "signature": c.signature,
            "docstring": c.docstring[:300], "code": c.code,
            "language": c.language,
            "score": round(r.score, 5), "dense_rank": r.dense_rank, "bm25_rank": r.bm25_rank,
            "url": _blob_url(source, c.file_path, c.start_line, c.end_line),
        })
    return out


# ---------- request models ----------

class IndexRequest(BaseModel):
    source: str = Field(..., description="GitHub URL or local folder path",
                        examples=["https://github.com/pallets/flask"])


class SearchRequest(BaseModel):
    source: str
    query: str = Field(..., min_length=2, max_length=500)
    k: int = Field(5, ge=1, le=20)
    rerank: bool = False
    language: str | None = Field(None, description="Optional language filter, e.g. 'python' or 'javascript'")


# ---------- routes ----------

@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "ollama": ollama_status(), "ollama_model": OLLAMA_MODEL}


@app.post("/api/index")
def start_index(req: IndexRequest):
    key = repo_key(req.source)
    with _lock:
        job = _jobs.get(key)
        if job is None or job.state == "error":
            job = Job(req.source.strip())
            _jobs[key] = job
            threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return {"repo": key, "state": job.state, "message": job.message}


@app.get("/api/index/status")
def index_status(source: str):
    job = _jobs.get(repo_key(source))
    if job is None:
        raise HTTPException(404, "Unknown repo. POST /api/index first.")
    langs = job.index.language_counts() if (job.state == "ready" and job.index) else {}
    return {"state": job.state, "message": job.message, "done": job.done,
            "total": job.total, "seconds": job.seconds, "languages": langs}


@app.post("/api/search")
def search(req: SearchRequest):
    index = _get_ready_index(req.source)
    t = time.perf_counter()
    results = index.search(req.query, k=req.k, rerank=req.rerank, language=req.language)
    return {"query": req.query, "language": req.language,
            "latency_ms": round((time.perf_counter() - t) * 1000, 1),
            "results": _serialize(req.source, results)}


@app.post("/api/ask")
def ask(req: SearchRequest):
    """SSE stream. Events: results -> token* -> done | error."""
    index = _get_ready_index(req.source)

    def events():
        t = time.perf_counter()
        results = index.search(req.query, k=req.k, rerank=req.rerank, language=req.language)
        payload = {"latency_ms": round((time.perf_counter() - t) * 1000, 1),
                   "results": _serialize(req.source, results)}
        yield f"event: results\ndata: {json.dumps(payload)}\n\n"
        try:
            for piece in stream_answer(req.query, results):
                yield f"event: token\ndata: {json.dumps(piece)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except Exception as e:  # Ollama missing -> client keeps search results
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})
