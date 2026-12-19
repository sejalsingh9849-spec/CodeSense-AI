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

# All lowercase so `part.lower() in SKIP_DIRS` matches across every ecosystem.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules", "bower_components",
    "venv", ".venv", "env", "virtualenv", "site-packages",
    "build", "dist", "out", "target", "bin", "obj",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".next", ".nuxt", ".svelte-kit", ".turbo", ".parcel-cache", ".angular",
    "coverage", ".nyc_output", "htmlcov",
    "vendor", "pods", "cmakefiles", ".gradle", ".dart_tool",
    ".idea", ".vscode", ".codesense",
}

# Lockfiles & VCS ignore lists create massive noise chunks without code value.
SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "bun.lock",
    "cargo.lock", "poetry.lock", "pipfile.lock", "uv.lock",
    "composer.lock", "gemfile.lock", "go.sum", "podfile.lock", "pubspec.lock",
    ".gitignore", ".dockerignore", ".eslintignore", ".prettierignore",
}

SKIP_SUFFIXES = (
    ".min.js", ".min.css", ".bundle.js", ".chunk.js",
    ".map", ".lock", ".snap", ".svg",
)

LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hxx": "cpp",
    ".hh": "cpp",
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
    ".ejs": "html",
    ".hbs": "html",
    ".njk": "html",
    ".jinja": "html",
    ".jinja2": "html",
    ".css": "css",
    ".scss": "scss",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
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
    ".jl": "julia",
    ".toml": "toml",
    ".xml": "xml",
    ".md": "markdown",
    ".mdx": "markdown",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".proto": "proto",
    ".prisma": "prisma",
    ".tf": "hcl",
}

SPECIAL_FILENAMES = {
    "Dockerfile": "dockerfile",
    "Makefile": "make",
    "Jenkinsfile": "groovy",
}

MAX_FILE_BYTES = 1_000_000      # Skip huge generated files (>1 MB).
MAX_AVG_LINE_LEN = 500          # Skip minified single-line bundles.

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
    name: str      # human display name, e.g. "fastapi/fastapi" or folder name
    root: Path
    files: list[SourceFile]
    repo_id: str = ""  # unique cache key avoiding collisions across local folders/branches

    def __post_init__(self) -> None:
        if not self.repo_id:
            self.repo_id = f"{self.name}::{self.root.as_posix()}"


def parse_github_url(url: str) -> tuple[str, str, str] | None:
    """Return (owner, repo, ref) or None if it's not a GitHub URL."""
    m = GITHUB_RE.match(url.strip())
    if not m:
        return None
    return m["owner"], m["repo"], m["ref"] or "HEAD"


def download_github_repo(owner: str, repo: str, ref: str = "HEAD", refresh: bool = False) -> Path:
    """Download a public repo as a ZIP (no key needed) and cache it on disk."""
    safe_ref = re.sub(r"[^\w.-]", "_", ref)
    target = CACHE_DIR / f"{owner}__{repo}__{safe_ref}"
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


def _is_minified(content: str) -> bool:
    if len(content) < 2048:
        return False
    n_lines = max(1, content.count("\n") + 1)
    return (len(content) / n_lines) > MAX_AVG_LINE_LEN


def collect_files(root: Path) -> list[SourceFile]:
    """Collect supported source files from any repository while filtering noise."""
    files: list[SourceFile] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        rel = p.relative_to(root)

        if any(part.lower() in SKIP_DIRS for part in rel.parts[:-1]):
            continue

        lower_name = p.name.lower()
        if lower_name in SKIP_FILENAMES or lower_name.endswith(SKIP_SUFFIXES):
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

        if not content.strip() or _is_minified(content):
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
        name = f"{owner}/{repo}" if ref == "HEAD" else f"{owner}/{repo}@{ref}"
        repo_id = f"github:{owner}/{repo}@{ref}".lower()
    else:
        root = Path(source).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Not a GitHub URL or existing folder: {source}")
        name = root.name
        repo_id = f"local:{root.as_posix()}".lower()
    return Repo(name=name, root=root, files=collect_files(root), repo_id=repo_id)


if __name__ == "__main__":
    import sys
    import time

    t = time.perf_counter()
    r = load_repo(sys.argv[1])
    print(f"{r.name}: {len(r.files)} files in {time.perf_counter() - t:.1f}s")
    for f in r.files[:10]:
        print("  ", f.path, f"[{f.language}]")
