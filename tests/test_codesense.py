"""Automated unit & API integration tests for CodeSense AI."""
from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from codesense.api import app
from codesense.chunker import MAX_CHUNK_LINES, chunk_file
from codesense.ingest import SourceFile, collect_files, parse_github_url
from codesense.search import tokenize


def test_parse_github_url():
    assert parse_github_url("https://github.com/pallets/flask") == ("pallets", "flask", "HEAD")
    assert parse_github_url("https://github.com/tiangolo/fastapi.git") == ("tiangolo", "fastapi", "HEAD")
    assert parse_github_url("github.com/pallets/flask/tree/main/") == ("pallets", "flask", "main")
    assert parse_github_url("C:/Users/me/project") is None


def test_tree_sitter_chunker_extracts_symbols_and_lines():
    code = '''import jwt

@app.post("/login")
def authenticate_user(username: str, password: str) -> str:
    """Verify credentials and issue a signed JWT token."""
    return jwt.encode({"sub": username}, "secret")

class SmallService:
    """Compact class kept whole."""
    def ping(self):
        return "pong"
'''
    chunks = chunk_file(SourceFile(path="auth/service.py", content=code))
    by_name = {c.name: c for c in chunks}

    assert "authenticate_user" in by_name
    fn = by_name["authenticate_user"]
    assert fn.kind == "function"
    assert fn.start_line == 3  # includes @app.post decorator
    assert "JWT token" in fn.docstring
    assert "@app.post" in fn.code
    assert fn.imports == ["import jwt"]

    assert "SmallService" in by_name
    assert by_name["SmallService"].kind == "class"


def test_large_class_splits_into_qualified_methods():
    methods = "\n".join(
        f"    def method_{i}(self):\n        return {i}\n"
        for i in range(MAX_CHUNK_LINES // 2 + 10)
    )
    code = f"class HugeController:\n{methods}"
    chunks = chunk_file(SourceFile(path="controller.py", content=code))
    assert all(c.kind == "method" for c in chunks)
    assert chunks[0].name == "HugeController.method_0"


def test_code_aware_tokenizer():
    tokens = tokenize("verifyJWTToken registered add_url_rule")
    assert "jwt" in tokens
    assert "token" in tokens
    # 'registered' and 'register' stem to the same root
    assert tokenize("registered") == tokenize("register")


def test_end_to_end_api_search_and_sse(tmp_path: Path):
    # Create a mini local repository to test indexing, hybrid search, and SSE
    (tmp_path / "auth.py").write_text(
        '''def verify_jwt_token(token: str) -> dict:
    """Decode and validate bearer JWT access token expiration."""
    if not token:
        raise ValueError("Missing token")
    return {"user_id": 42}
''',
        encoding="utf-8",
    )
    (tmp_path / "db.py").write_text(
        '''def connect_postgres(dsn: str):
    """Create a PostgreSQL connection pool."""
    return {"dsn": dsn}
''',
        encoding="utf-8",
    )
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "ignored.py").write_text("def should_skip(): pass", encoding="utf-8")

    collected = collect_files(tmp_path)
    assert [f.path for f in collected] == ["auth.py", "db.py"]

    client = TestClient(app)

    # 1. Health endpoint
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. UI root serves HTML
    ui = client.get("/")
    assert ui.status_code == 200
    assert "CodeSense" in ui.text

    # 3. Index local repo
    source = str(tmp_path)
    res = client.post("/api/index", json={"source": source})
    assert res.status_code == 200

    for _ in range(60):
        st = client.get("/api/index/status", params={"source": source}).json()
        if st["state"] == "ready":
            break
        assert st["state"] != "error", st["message"]
        time.sleep(0.2)
    assert st["state"] == "ready"

    # 4. Hybrid search finds auth.py for natural-language question
    sr = client.post(
        "/api/search",
        json={"source": source, "query": "where are bearer access tokens validated?", "k": 2},
    )
    assert sr.status_code == 200
    results = sr.json()["results"]
    assert len(results) >= 1
    assert results[0]["file_path"] == "auth.py"
    assert results[0]["name"] == "verify_jwt_token"

    # 5. SSE /api/ask always delivers search results first even without Ollama
    ask = client.post(
        "/api/ask",
        json={"source": source, "query": "how does database connection work?", "k": 2},
    )
    assert ask.status_code == 200
    assert "event: results" in ask.text
    assert "connect_postgres" in ask.text
