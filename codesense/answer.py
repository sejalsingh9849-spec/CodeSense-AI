"""Phase 4: Optional local answers via Ollama.

Search is the core product and never needs an LLM. If the user has Ollama
installed (free, runs locally), we also generate a short explanation grounded
ONLY in the retrieved code, with [n] citations to file:line ranges.
If Ollama isn't running, everything still works: search-only mode.

No API keys, no cloud calls: Ollama listens on localhost.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Iterator

from codesense.search import SearchResult

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
MAX_CODE_CHARS = 1500   # per source, keeps the prompt small for small local models

SYSTEM_PROMPT = (
    "You are a code search assistant. Answer the question using ONLY the numbered "
    "code sources provided. Cite sources inline like [1] or [2]. Be concise: 2-5 sentences. "
    "If the sources don't answer the question, say so instead of guessing."
)


def ollama_status(model: str = OLLAMA_MODEL) -> dict:
    """Returns {'available': bool, 'model_installed': bool, 'models': [...]}."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as r:
            models = [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return {"available": False, "model_installed": False, "models": []}
    installed = any(m == model or m.startswith(model + ":") or m.split(":")[0] == model
                    for m in models)
    return {"available": True, "model_installed": installed, "models": models}


_HASH_COMMENT_LANGS = {"python", "ruby", "bash", "yaml", "toml", "dockerfile", "make", "perl", "r", "elixir"}


def _truncation_marker(language: str) -> str:
    lang = (language or "").lower()
    if lang in {"html", "xml", "markdown"}:
        return "\n<!-- ... (truncated) -->"
    if lang in {"css", "scss"}:
        return "\n/* ... (truncated) */"
    if lang in {"sql", "lua", "haskell"}:
        return "\n-- ... (truncated)"
    if lang in _HASH_COMMENT_LANGS:
        return "\n# ... (truncated)"
    return "\n// ... (truncated)"


def build_prompt(query: str, results: list[SearchResult]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        c = r.chunk
        code = c.code if len(c.code) <= MAX_CODE_CHARS else c.code[:MAX_CODE_CHARS] + _truncation_marker(c.language)
        parts.append(
            f"[{i}] {c.file_path}:L{c.start_line}-L{c.end_line} "
            f"({c.language} {c.kind} {c.name})\n"
            f"```{c.language}\n{code}\n```"
        )
    return "Sources:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {query}"


def stream_answer(query: str, results: list[SearchResult],
                  model: str = OLLAMA_MODEL) -> Iterator[str]:
    """Yields answer text pieces as the local model generates them.
    Raises RuntimeError if Ollama/model isn't available (caller falls back)."""
    status = ollama_status(model)
    if not status["available"]:
        raise RuntimeError("Ollama is not running. Install from https://ollama.com "
                           "or use search-only mode.")
    if not status["model_installed"]:
        raise RuntimeError(f"Model '{model}' not installed. Run: ollama pull {model}")

    body = json.dumps({
        "model": model,
        "stream": True,
        "options": {"temperature": 0.1, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, results)},
        ],
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:  # Ollama streams one JSON object per line
            if not line.strip():
                continue
            msg = json.loads(line)
            piece = msg.get("message", {}).get("content", "")
            if piece:
                yield piece
            if msg.get("done"):
                break


if __name__ == "__main__":
    import sys
    from codesense.search import build_index

    if len(sys.argv) < 3:
        print('Usage: python -m codesense.answer <github-url-or-folder> "your question"')
        sys.exit(1)
    index = build_index(sys.argv[1])
    results = index.search(sys.argv[2])
    print("\nTop matches:")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] {r.chunk.file_path}:L{r.chunk.start_line}-L{r.chunk.end_line}  {r.chunk.name}")
    print()
    try:
        for piece in stream_answer(sys.argv[2], results):
            print(piece, end="", flush=True)
        print()
    except RuntimeError as e:
        print(f"(No AI answer: {e})\nShowing search results only, which is the core feature.")
