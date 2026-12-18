"""Automated unit & API integration tests for CodeSense AI."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codesense.api import app
from codesense.chunker import (
    FALLBACK_CHUNK_LINES,
    FALLBACK_OVERLAP_LINES,
    MAX_CHUNK_LINES,
    _fallback_chunk_file,
    chunk_file,
    chunk_repo,
)
from codesense.ingest import SourceFile, collect_files, parse_github_url
from codesense.search import CodeIndex, build_index, tokenize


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


def test_large_js_class_splits_into_qualified_methods():
    methods = "\n".join(f"  m{i}() {{}}" for i in range(MAX_CHUNK_LINES + 5))
    code = f"class Big {{\n{methods}\n}}\n"
    chunks = chunk_file(SourceFile(path="big.js", content=code, language="javascript"))
    assert all(c.kind == "method" for c in chunks)
    assert chunks[0].name == "Big.m0"


@pytest.mark.parametrize(
    ("path", "language", "code", "expected"),
    [
        (
            "service.py",
            "python",
            "import os\n\ndef f():\n    pass\n\nclass C:\n    def m(self):\n        pass\n",
            {"f": "function", "C": "class"},
        ),
        (
            "app.js",
            "javascript",
            'import x from "x";\nfunction f() {}\nclass C { m() {} }\nconst g = () => 1;\n',
            {"f": "function", "C": "class", "g": "function"},
        ),
        (
            "app.ts",
            "typescript",
            'export function f(): void {}\nexport class C { m(): void {} }\ninterface I { n(): void; }\n',
            {"f": "function", "C": "class", "I": "type"},
        ),
        (
            "App.tsx",
            "tsx",
            "export function App() { return <div/>; }\nconst B = () => <span/>;\n",
            {"App": "function", "B": "function"},
        ),
        (
            "C.java",
            "java",
            "package p;\nimport java.util.List;\npublic class C {\n  public C() {}\n  public int m(int x) { return x; }\n}\n",
            {"C": "class"},
        ),
        (
            "main.go",
            "go",
            'package main\nimport "fmt"\nfunc F() {}\ntype T struct { X int }\nfunc (t T) M() {}\n',
            {"F": "function", "T": "class", "T.M": "method"},
        ),
        (
            "lib.rs",
            "rust",
            "use std::fmt;\nstruct S { x: i32 }\nimpl S { fn m(&self) {} }\nfn f() {}\n",
            {"S": "class", "S.m": "method", "f": "function"},
        ),
        (
            "a.c",
            "c",
            "#include <stdio.h>\nstruct S { int x; };\nint f(int x) { return x; }\n",
            {"S": "class", "f": "function"},
        ),
        (
            "a.cpp",
            "cpp",
            "#include <iostream>\nnamespace N { class C { public: void m(); }; }\nint f() { return 0; }\n",
            {"N.C": "class", "f": "function"},
        ),
        (
            "C.cs",
            "c_sharp",
            "using System;\nnamespace N {\n  public class C {\n    public void M() {}\n  }\n}\n",
            {"N.C": "class"},
        ),
        (
            "a.rb",
            "ruby",
            'require "x"\nmodule M\n  def f; end\nend\ndef top; end\n',
            {"M": "class", "top": "function"},
        ),
        (
            "a.php",
            "php",
            "<?php\nuse A\\B;\nclass C { public function m() {} }\nfunction f() {}\n",
            {"C": "class", "f": "function"},
        ),
        (
            "A.kt",
            "kotlin",
            "import a.b\nclass C { fun m() {} }\nfun f() {}\n",
            {"C": "class", "f": "function"},
        ),
        (
            "A.swift",
            "swift",
            "import Foundation\nclass C { func m() {} }\nfunc f() {}\n",
            {"C": "class", "f": "function"},
        ),
        (
            "A.scala",
            "scala",
            "import a.b\nclass C { def m(): Unit = {} }\nobject O { def f(): Unit = {} }\n",
            {"C": "class", "O": "class"},
        ),
        (
            "a.dart",
            "dart",
            'import "dart:io";\nclass C { void m() {} }\nvoid f() {}\n',
            {"C": "class", "f": "function"},
        ),
        (
            "a.lua",
            "lua",
            'local x = require("x")\nfunction f() end\n',
            {"f": "function"},
        ),
    ],
)
def test_multilanguage_symbols(path, language, code, expected):
    chunks = chunk_file(SourceFile(path=path, content=code, language=language))
    by_name = {c.name: c for c in chunks}
    for name, kind in expected.items():
        assert name in by_name, f"{name} not found in {sorted(by_name)}"
        chunk = by_name[name]
        assert chunk.kind == kind
        assert chunk.language == language
        assert chunk.file_path == path
        assert chunk.start_line >= 1
        assert chunk.end_line >= chunk.start_line


def test_fallback_chunking_without_grammar():
    long_code = "\n".join(f"line {i}" for i in range(200))
    chunks = chunk_file(
        SourceFile(path="notes.unknown", content=long_code, language="text")
    )
    assert len(chunks) == 3
    assert all(c.kind == "fragment" for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == FALLBACK_CHUNK_LINES
    assert chunks[1].start_line == FALLBACK_CHUNK_LINES - FALLBACK_OVERLAP_LINES + 1
    assert chunks[-1].end_line == 200
    assert chunks[0].file_path == "notes.unknown"
    assert chunks[0].language == "text"

    single = chunk_file(
        SourceFile(path="notes.unknown", content="one\ntwo\nthree\n")
    )
    assert len(single) == 1
    assert single[0].kind == "fragment"
    assert single[0].name == "fragment_0"
    assert single[0].language == "text"


def test_collect_javascript_files(tmp_path: Path):
    (tmp_path / "app.js").write_text(
        "function startServer() { return true; }",
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        '{"name": "test-project"}',
        encoding="utf-8",
    )
    files = collect_files(tmp_path)
    by_path = {f.path: f for f in files}
    assert "app.js" in by_path
    assert by_path["app.js"].language == "javascript"


def test_collect_typescript_files(tmp_path: Path):
    (tmp_path / "app.ts").write_text(
        "function greet(name: string): string { return name; }",
        encoding="utf-8",
    )
    files = collect_files(tmp_path)
    assert len(files) == 1
    assert files[0].language == "typescript"


def test_fallback_chunking():
    source = SourceFile(
        path="example.unknown",
        content="\n".join(f"line {i}" for i in range(200)),
        language="unknown",
    )
    chunks = _fallback_chunk_file(source)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[0].language == "unknown"


def test_javascript_chunking():
    source = SourceFile(
        path="app.js",
        language="javascript",
        content="""function loginUser(username) {
    return username;
}
class AuthService {
    logout() {
        return true;
    }
}
""",
    )
    chunks = chunk_file(source)
    assert len(chunks) > 0
    assert all(c.language == "javascript" for c in chunks)
    by_name = {c.name: c for c in chunks}
    assert by_name["loginUser"].kind == "function"
    assert by_name["AuthService"].kind == "class"


def test_empty_repository_fails_cleanly(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("not source code\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No indexable code chunks"):
        build_index(str(tmp_path))
    with pytest.raises(ValueError, match="No indexable code chunks"):
        CodeIndex("empty", [])


def test_build_prompt_uses_chunk_language():
    from codesense.answer import build_prompt
    from codesense.chunker import CodeChunk
    from codesense.search import SearchResult

    chunk = CodeChunk(
        id="app.js::loginUser",
        file_path="app.js",
        kind="function",
        name="loginUser",
        signature="function loginUser(username) {",
        docstring="",
        start_line=1,
        end_line=3,
        code="function loginUser(username) {\n    return username;\n}",
        language="javascript",
    )
    result = SearchResult(chunk=chunk, score=1.0, dense_rank=1, bm25_rank=1)
    prompt = build_prompt("where is login?", [result])
    assert "```javascript" in prompt
    assert "```python" not in prompt


def test_javascript_module_keeps_routes_and_models():
    source = SourceFile(
        path="app.js",
        language="javascript",
        content=(
            'const app = express();\n'
            'const Listing = mongoose.model("Listing", listingSchema);\n'
            'app.get("/listings", (req, res) => { res.send("ok"); });\n'
        ),
    )
    chunks = chunk_file(source)
    assert any("app.get(" in c.code and "/listings" in c.code for c in chunks)
    assert any("mongoose.model" in c.code for c in chunks)


def test_fingerprint_includes_language():
    from codesense.chunker import CodeChunk

    index = object.__new__(CodeIndex)
    base = dict(
        id="app::f",
        file_path="app",
        kind="function",
        name="f",
        signature="",
        docstring="",
        start_line=1,
        end_line=2,
        code="function f() {}",
    )
    index.chunks = [CodeChunk(language="javascript", **base)]
    js_fp = index._fingerprint()
    index.chunks = [CodeChunk(language="python", **base)]
    py_fp = index._fingerprint()
    assert js_fp != py_fp


def test_chunk_repo_processes_every_file():
    files = [
        SourceFile(path="a.py", content="def a():\n    pass\n"),
        SourceFile(path="b.unknown", content="x\ny\n"),
    ]
    chunks = chunk_repo(files)
    assert {c.file_path for c in chunks} == {"a.py", "b.unknown"}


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
    assert results[0]["language"] == "python"

    # 5. SSE /api/ask always delivers search results first even without Ollama
    ask = client.post(
        "/api/ask",
        json={"source": source, "query": "how does database connection work?", "k": 2},
    )
    assert ask.status_code == 200
    assert "event: results" in ask.text
    assert "connect_postgres" in ask.text
