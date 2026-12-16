"""Phase 2: Tree-sitter AST chunker.

Splits each Python file into meaningful pieces (functions, classes, methods)
instead of cutting every N characters. Each chunk keeps its context:
file path, parent class, signature, docstring and exact line numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codesense.ingest import SourceFile

PY_LANGUAGE = Language(tspython.language())
_parser = Parser(PY_LANGUAGE)

MAX_CHUNK_LINES = 120   # very long classes get split into their methods instead


@dataclass
class CodeChunk:
    id: str                 # "path::Class.method"
    file_path: str
    kind: str               # "function" | "method" | "class" | "module"
    name: str               # qualified name, e.g. "OAuth2PasswordBearer.__call__"
    signature: str          # first line, e.g. "def login(user, password):"
    docstring: str
    start_line: int         # 1-based, inclusive
    end_line: int
    code: str
    imports: list[str] = field(default_factory=list)

    def embedding_text(self) -> str:
        """Text we embed: context header + code. The header tells the model
        WHERE this code lives, which raw code alone doesn't."""
        header = f"# File: {self.file_path}\n# {self.kind}: {self.name}\n"
        if self.docstring:
            header += f"# Doc: {self.docstring[:300]}\n"
        return header + self.code


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _docstring(body: Node | None) -> str:
    """First statement of a body, if it's a string literal, is the docstring."""
    if body is None or not body.named_children:
        return ""
    first = body.named_children[0]
    if first.type == "expression_statement" and first.named_children \
            and first.named_children[0].type == "string":
        return _text(first.named_children[0]).strip("\"' \n")
    return ""


def _unwrap(node: Node) -> Node:
    """`@decorator def f()` is wrapped in a decorated_definition node."""
    if node.type == "decorated_definition":
        return node.child_by_field_name("definition")
    return node


def _make_chunk(f: SourceFile, outer: Node, defn: Node, kind: str,
                qualname: str, imports: list[str]) -> CodeChunk:
    code = _text(outer)  # outer includes decorators like @app.route
    return CodeChunk(
        id=f"{f.path}::{qualname}",
        file_path=f.path,
        kind=kind,
        name=qualname,
        signature=_text(defn).split("\n", 1)[0].strip(),
        docstring=_docstring(defn.child_by_field_name("body")),
        start_line=outer.start_point[0] + 1,
        end_line=outer.end_point[0] + 1,
        code=code,
        imports=imports,
    )


def chunk_file(f: SourceFile) -> list[CodeChunk]:
    tree = _parser.parse(f.content.encode("utf-8"))
    root = tree.root_node
    imports = [_text(n) for n in root.named_children
               if n.type in ("import_statement", "import_from_statement")]
    chunks: list[CodeChunk] = []
    leftover: list[Node] = []  # module-level code that isn't a def/class

    for top in root.named_children:
        defn = _unwrap(top)
        if defn.type == "function_definition":
            name = _text(defn.child_by_field_name("name"))
            chunks.append(_make_chunk(f, top, defn, "function", name, imports))
        elif defn.type == "class_definition":
            cls = _text(defn.child_by_field_name("name"))
            n_lines = top.end_point[0] - top.start_point[0] + 1
            body = defn.child_by_field_name("body")
            methods = [(m, _unwrap(m)) for m in body.named_children
                       if _unwrap(m).type == "function_definition"]
            if n_lines <= MAX_CHUNK_LINES or not methods:
                chunks.append(_make_chunk(f, top, defn, "class", cls, imports))
            else:
                # Big class: one chunk per method, each knowing its parent class.
                for outer, m in methods:
                    mname = f"{cls}.{_text(m.child_by_field_name('name'))}"
                    chunks.append(_make_chunk(f, outer, m, "method", mname, imports))
        elif top.type not in ("import_statement", "import_from_statement", "comment"):
            leftover.append(top)

    # Keep meaningful module-level code (config, app setup, routes) as one chunk.
    if leftover:
        code = "\n".join(_text(n) for n in leftover)
        if len(code.strip().splitlines()) >= 3:
            chunks.append(CodeChunk(
                id=f"{f.path}::<module>", file_path=f.path, kind="module",
                name="<module>", signature="", docstring="",
                start_line=leftover[0].start_point[0] + 1,
                end_line=leftover[-1].end_point[0] + 1,
                code=code, imports=imports,
            ))
    return chunks


def chunk_repo(files: list[SourceFile]) -> list[CodeChunk]:
    out: list[CodeChunk] = []
    for f in files:
        out.extend(chunk_file(f))
    return out


if __name__ == "__main__":
    import sys
    from collections import Counter
    from codesense.ingest import load_repo

    repo = load_repo(sys.argv[1])
    chunks = chunk_repo(repo.files)
    print(f"{repo.name}: {len(repo.files)} files -> {len(chunks)} chunks")
    print(dict(Counter(c.kind for c in chunks)))
    for c in chunks[:8]:
        print(f"  {c.file_path}:L{c.start_line}-L{c.end_line}  [{c.kind}] {c.name}")
