"""Phase 3: Multi-language Hybrid Search Engine.

Two retrievers, fused into one ranking:
  1. Dense (meaning):   FastEmbed bge-small embeddings stored in ChromaDB.
                        Finds "where is login handled?" even if the code says `authenticate`.
  2. Sparse (keywords): BM25 over code-aware tokens.
                        Finds exact identifiers like `verifyJWTToken` or `add_url_rule`.
  3. Fusion:            Reciprocal Rank Fusion (RRF) merges both rankings, with
                        polyglot test/doc prioritization and optional language filtering.
  4. Rerank (optional): local cross-encoder re-scores the top candidates.

Everything runs locally on CPU. No API keys.
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from fastembed import TextEmbedding
from py_rust_stemmers import SnowballStemmer
from rank_bm25 import BM25Okapi

from codesense.chunker import CodeChunk, chunk_repo
from codesense.ingest import load_repo

INDEX_DIR = Path.home() / ".codesense" / "index"
MODEL_DIR = Path.home() / ".codesense" / "models"   # permanent (default is Temp, which Windows cleans)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RRF_K = 60                # standard constant from the original RRF paper
CANDIDATES = 30           # how many results each retriever contributes
SECONDARY_PENALTY = 0.6   # score multiplier for tests/examples across all languages
DOC_CONFIG_PENALTY = 0.65 # score multiplier for markdown/json/yaml unless asked
MAX_EMBED_CHARS = 2400    # bge-small max window is 512 tokens (~2k chars)

_SECONDARY_DIRS = {
    "tests", "test", "__tests__", "__mocks__", "spec", "specs",
    "examples", "example", "docs", "doc", "benchmarks", "fixtures", "e2e",
}

_TEST_FILE_RE = re.compile(
    r"(^test_.*|.*_test\.[a-z0-9]+$|.*_spec\.[a-z0-9]+$|"
    r".*\.(test|spec)\.[a-z0-9]+$|.*tests?\.(java|kt|cs|scala|swift)$|^conftest\.py$)",
    re.IGNORECASE,
)

_DOC_CONFIG_LANGS = {"markdown", "json", "yaml", "toml", "xml"}


def _is_secondary(path: str) -> bool:
    """Detect test, spec, mock, example, or doc paths across Python, JS/TS, Go, Java, Rust, Ruby, C#."""
    parts = path.lower().split("/")
    name = parts[-1]
    if any(p in _SECONDARY_DIRS for p in parts[:-1]):
        return True
    return bool(_TEST_FILE_RE.match(name))


_embedder: TextEmbedding | None = None
_reranker = None


def get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:  # load once, reuse (model load is the slow part)
        _log("Loading embedding model...")
        _embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_DIR))
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _log("Loading reranker model...")
        _reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODEL_DIR))
    return _reranker


def _log(msg: str) -> None:
    print(f"[codesense] {msg}", flush=True)


# ---------- BM25 tokenizer (code-aware) ----------

_STOPWORDS = {
    "the", "a", "an", "is", "are", "where", "what", "how", "does", "do", "in",
    "of", "to", "for", "and", "or", "this", "that", "it", "be", "on", "with",
    "self", "def", "return", "import", "from", "none", "true", "false", "class",
}
_stemmer = SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    """Split code the way developers read it, then stem:
    `verifyJWTToken` / `verify_jwt_token` -> ['verifi', 'jwt', 'token'];
    'registered' and 'register' both become 'regist'."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", text)
    tokens: list[str] = []
    for w in words:
        # split camelCase / PascalCase / acronyms
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+", w)
        for p in parts or [w]:
            p = p.lower()
            if len(p) > 1 and p not in _STOPWORDS:
                tokens.append(_stemmer.stem_word(p))
    return tokens


# ---------- Index ----------

@dataclass
class SearchResult:
    chunk: CodeChunk
    score: float
    dense_rank: int | None   # position in the meaning-based list (1 = best)
    bm25_rank: int | None    # position in the keyword list


class CodeIndex:
    def __init__(self, repo_name: str, chunks: list[CodeChunk],
                 progress=None, namespace: str = "repo",
                 repo_id: str | None = None):
        """progress: optional callback(done, total) while embedding.
        namespace: separates indexes built with different chunking (used by the benchmark).
        repo_id: canonical key so local folders with identical basenames don't collide."""
        if not chunks:
            raise ValueError(
                "No indexable code chunks found in this repository. "
                "Check whether the repository contains supported source files."
            )
        self.repo_name = repo_name
        self.repo_id = repo_id or repo_name
        self.chunks = chunks
        self._progress = progress
        self._make_ids_unique()
        self.by_id = {c.id: c for c in chunks}

        # Sparse index: rebuilt in memory each time (takes milliseconds).
        self.bm25 = BM25Okapi([tokenize(c.embedding_text()) for c in chunks])

        # Dense index: persisted in ChromaDB, rebuilt only if the code changed.
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(INDEX_DIR))
        coll_name = namespace + "_" + hashlib.sha1(self.repo_id.encode()).hexdigest()[:16]
        fingerprint = self._fingerprint()
        try:
            coll = client.get_collection(coll_name)
            # Reuse only if same code AND fully built (a killed run leaves a partial index).
            if coll.metadata.get("fingerprint") != fingerprint or coll.count() != len(chunks):
                client.delete_collection(coll_name)
                coll = None
        except Exception:
            coll = None
        if coll is None:
            coll = client.create_collection(
                coll_name,
                metadata={"hnsw:space": "cosine", "fingerprint": fingerprint, "repo": repo_name},
            )
            self._embed_and_store(coll)
            self.was_cached = False
        else:
            self.was_cached = True
        self.collection = coll

    def language_counts(self) -> dict[str, int]:
        """Return chunk counts per language, sorted most-frequent first."""
        counts = Counter(c.language for c in self.chunks)
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def _make_ids_unique(self):
        seen: dict[str, int] = {}
        for c in self.chunks:
            if c.id in seen:
                c.id = f"{c.id}@L{c.start_line}"
            seen[c.id] = 1

    def _fingerprint(self) -> str:
        """Hash of all chunk code: if the repo didn't change, skip re-embedding."""
        h = hashlib.sha1(EMBED_MODEL.encode())
        for c in self.chunks:
            h.update(c.id.encode())
            h.update(c.language.encode())
            h.update(c.code.encode())
        return h.hexdigest()

    def _embed_and_store(self, coll):
        texts = [c.embedding_text()[:MAX_EMBED_CHARS] for c in self.chunks]
        embedder = get_embedder()
        # Sort by length so each batch has similar-sized texts: a batch is padded
        # to its longest member, so one huge class would slow down the whole batch.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_vecs = []
        for n, v in enumerate(embedder.passage_embed([texts[i] for i in order], batch_size=8), 1):
            sorted_vecs.append(v)
            if self._progress:
                self._progress(n, len(texts))
            if n % 100 == 0 or n == len(texts):
                _log(f"Embedded {n}/{len(texts)} chunks")
        vectors = [None] * len(texts)
        for pos, i in enumerate(order):
            vectors[i] = sorted_vecs[pos]  # put back in original chunk order
        batch = 1000
        for i in range(0, len(self.chunks), batch):
            part = self.chunks[i:i + batch]
            coll.add(
                ids=[c.id for c in part],
                embeddings=[v.tolist() for v in vectors[i:i + batch]],
                metadatas=[
                    {
                        "file_path": c.file_path,
                        "kind": c.kind,
                        "language": c.language,
                        "name": c.name,
                    }
                    for c in part
                ],
            )

    # ---------- retrieval ----------

    def _dense(self, query: str, n: int, language: str | None = None) -> list[str]:
        if language:
            pool_size = sum(1 for c in self.chunks if c.language == language)
            if pool_size == 0:
                return []
            qvec = next(iter(get_embedder().query_embed([query])))
            res = self.collection.query(
                query_embeddings=[qvec.tolist()],
                n_results=min(n, pool_size),
                where={"language": language},
            )
            return res["ids"][0]

        qvec = next(iter(get_embedder().query_embed([query])))
        res = self.collection.query(query_embeddings=[qvec.tolist()],
                                    n_results=min(n, len(self.chunks)))
        return res["ids"][0]

    def _sparse(self, query: str, n: int, language: str | None = None) -> list[str]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        indices = [
            i for i in range(len(scores))
            if scores[i] > 0 and (language is None or self.chunks[i].language == language)
        ]
        top = sorted(indices, key=lambda i: scores[i], reverse=True)[:n]
        return [self.chunks[i].id for i in top]

    def search(
        self,
        query: str,
        k: int = 5,
        rerank: bool = False,
        language: str | None = None,
    ) -> list[SearchResult]:
        """Hybrid search with optional language filter and cross-encoder reranking."""
        lang_filter = language.strip().lower() if language else None
        dense_ids = self._dense(query, CANDIDATES, language=lang_filter)
        sparse_ids = self._sparse(query, CANDIDATES, language=lang_filter)

        # Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) across lists.
        fused: dict[str, float] = {}
        for ids in (dense_ids, sparse_ids):
            for rank, cid in enumerate(ids, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        q_lower = query.lower()
        wants_tests = bool(re.search(r"\b(tests?|specs?|mocks?|examples?|docs?)\b", q_lower))
        wants_docs = bool(re.search(
            r"\b(readme|docs?|markdown|config|package\.json|yaml|yml|toml|json|setup|install)\b",
            q_lower,
        ))
        for cid in fused:
            ch = self.by_id[cid]
            if not wants_tests and _is_secondary(ch.file_path):
                fused[cid] *= SECONDARY_PENALTY
            elif not wants_docs and lang_filter is None and ch.language in _DOC_CONFIG_LANGS:
                fused[cid] *= DOC_CONFIG_PENALTY

        ranked = sorted(fused, key=fused.get, reverse=True)

        d_rank = {cid: i for i, cid in enumerate(dense_ids, 1)}
        s_rank = {cid: i for i, cid in enumerate(sparse_ids, 1)}

        if rerank and ranked:
            pool = ranked[:10]
            docs = [self.by_id[cid].embedding_text()[:1000] for cid in pool]
            scores = list(get_reranker().rerank(query, docs))
            order = sorted(range(len(pool)), key=lambda i: scores[i], reverse=True)
            return [SearchResult(self.by_id[pool[i]], float(scores[i]),
                                 d_rank.get(pool[i]), s_rank.get(pool[i]))
                    for i in order[:k]]

        return [SearchResult(self.by_id[cid], fused[cid], d_rank.get(cid), s_rank.get(cid))
                for cid in ranked[:k]]


def build_index(source: str, progress=None) -> CodeIndex:
    _log(f"Loading repo: {source}")
    repo = load_repo(source)
    _log(f"{len(repo.files)} source files found, chunking...")
    chunks = chunk_repo(repo.files)
    if not chunks:
        raise ValueError(
            "No indexable code chunks found in this repository. "
            "Check whether the repository contains supported source files."
        )
    _log(f"{len(chunks)} chunks across {len({c.language for c in chunks})} languages, building index...")
    return CodeIndex(repo.name, chunks, progress=progress, repo_id=repo.repo_id)


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if a != "--rerank"]
    use_rerank = "--rerank" in sys.argv
    if len(args) < 2:
        print('Usage: python -m codesense.search <github-url-or-folder> "your question" [--rerank]')
        sys.exit(1)

    t0 = time.perf_counter()
    index = build_index(args[0])
    t1 = time.perf_counter()
    status = "loaded from cache" if index.was_cached else "built"
    print(f"Index {status}: {len(index.chunks)} chunks in {t1 - t0:.1f}s")
    print(f"Languages: {index.language_counts()}\n")

    get_embedder()  # load model before timing queries
    if use_rerank:
        get_reranker()

    for query in args[1:]:
        t2 = time.perf_counter()
        results = index.search(query, rerank=use_rerank)
        ms = (time.perf_counter() - t2) * 1000
        print(f'Q: "{query}"  ({ms:.0f} ms)')
        for i, r in enumerate(results, 1):
            c = r.chunk
            print(f"  {i}. {c.file_path}:L{c.start_line}-L{c.end_line}  "
                  f"[{c.language}:{c.kind}] {c.name}  (dense #{r.dense_rank}, bm25 #{r.bm25_rank})")
        print()
