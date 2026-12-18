"""Phase 1: Repo ingestion.

Takes whatever the user gives (a GitHub URL or a local folder path),
gets the source code onto disk, and returns only the files worth indexing.
No API keys: GitHub repos are fetched as a ZIP from codeload.github.com.
"""
from __future__ import annotations

import io
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

CACHE_DIR = Path.home() / ".codesense" / "repos"

# Folders that never contain code worth searching.
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", "venv", ".venv", "env",
    "build", "dist", ".tox", ".mypy_cache", ".pytest_cache", "site-packages",
}
LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cs": "c_sharp",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".rb": "ruby",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "bash",
    ".sql": "sql",
    ".vue": "vue",
    ".svelte": "svelte",
    ".dart": "dart",
    ".lua": "lua",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".pl": "perl",
    ".r": "r",
    ".R": "r",
    ".jl": "julia",
    ".toml": "toml",
    ".xml": "xml",
    ".md": "markdown",
    ".mdx": "markdown",
}

SPECIAL_FILENAMES = {
    "Dockerfile": "dockerfile",
    "Makefile": "make",
    "Jenkinsfile": "groovy",
    ".gitignore": "gitignore",
    ".dockerignore": "gitignore",
}

MAX_FILE_BYTES = 1_000_000.
MAX_FILE_BYTES = 1_000_000      # Skip huge generated files.

GITHUB_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?(?:/tree/(?P<ref>[^/]+))?/?$"
)


@dataclass
class SourceFile:
    path: str      # path relative to repo root, e.g. "fastapi/security/oauth2.py"
    content: str
    language: str = "text"


@dataclass
class Repo:
    name: str      # e.g. "fastapi/fastapi" or folder name
    root: Path
    files: list[SourceFile]


def parse_github_url(url: str) -> tuple[str, str, str] | None:
    """Return (owner, repo, ref) or None if it's not a GitHub URL."""
    m = GITHUB_RE.match(url.strip())
    if not m:
        return None
    return m["owner"], m["repo"], m["ref"] or "HEAD"


def download_github_repo(owner: str, repo: str, ref: str = "HEAD", refresh: bool = False) -> Path:
    """Download a public repo as a ZIP (no key needed) and cache it on disk."""
    target = CACHE_DIR / f"{owner}__{repo}__{ref}"
    if target.exists() and not refresh:
        return target  # cached: no re-download
    if target.exists():
        shutil.rmtree(target)

    url = f"https://codeload.github.com/{owner}/{repo}/zip/{ref}"
    req = urllib.request.Request(url, headers={"User-Agent": "codesense-ai"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError(f"Repo not found or private: {owner}/{repo}") from e
        raise

    target.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.infolist():
            # ZIP has one top folder like "repo-main/"; strip it.
            parts = Path(member.filename).parts[1:]
            if not parts or member.is_dir():
                continue
            dest = target.joinpath(*parts)
            if not dest.resolve().is_relative_to(target.resolve()):
                continue  # guard against zip-slip path traversal
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
    return target


def collect_files(root: Path) -> list[SourceFile]:
    """Collect supported text/source files from any repository."""
    files: list[SourceFile] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        rel = p.relative_to(root)

        if any(part.lower() in SKIP_DIRS for part in rel.parts):
            continue

        language = (
            SPECIAL_FILENAMES.get(p.name)
            or LANGUAGE_EXTENSIONS.get(p.suffix.lower())
        )

        if language is None:
            continue

        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue

            content = p.read_text(encoding="utf-8")

        except (UnicodeDecodeError, OSError):
            continue

        if not content.strip():
            continue

        files.append(
            SourceFile(
                path=rel.as_posix(),
                content=content,
                language=language,
            )
        )

    return sorted(files, key=lambda f: f.path)


def load_repo(source: str, refresh: bool = False) -> Repo:
    """Entry point: accepts a GitHub URL or a local folder path."""
    gh = parse_github_url(source)
    if gh:
        owner, repo, ref = gh
        root = download_github_repo(owner, repo, ref, refresh)
        name = f"{owner}/{repo}"
    else:
        root = Path(source).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Not a GitHub URL or existing folder: {source}")
        name = root.name
    return Repo(name=name, root=root, files=collect_files(root))


if __name__ == "__main__":
    import sys, time
    t = time.perf_counter()
    r = load_repo(sys.argv[1])
    print(f"{r.name}: {len(r.files)} files in {time.perf_counter() - t:.1f}s")
    for f in r.files[:10]:
        print("  ", f.path)
