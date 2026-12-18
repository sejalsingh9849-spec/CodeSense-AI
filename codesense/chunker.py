"""Phase 2: Tree-sitter AST chunker.

Splits source files into meaningful pieces (functions, classes, methods, types)
instead of cutting every N characters. Each chunk keeps its context: language,
file path, parent class, signature, docstring and exact line numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node, Parser

try:  # tree-sitter-language-pack < 2.x
    from tree_sitter_language_pack import get_parser as _pack_get_parser
except ImportError:
    _pack_get_parser = None

try:  # tree-sitter-language-pack >= 2.x
    from tree_sitter_language_pack import get_language as _pack_get_language
except ImportError:
    _pack_get_language = None

from codesense.ingest import LANGUAGE_EXTENSIONS, SPECIAL_FILENAMES, SourceFile

MAX_CHUNK_LINES = 120   # very long classes get split into their methods instead
FALLBACK_CHUNK_LINES = 80
FALLBACK_OVERLAP_LINES = 15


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
    language: str = "text"

    def embedding_text(self) -> str:
      header = (
        f"# Language: {self.language}\n"
        f"# File: {self.file_path}\n"
        f"# {self.kind}: {self.name}\n"
    )

      if self.docstring:
        header += f"# Doc: {self.docstring[:300]}\n"

      return header + self.code


# ---------------------------------------------------------------------------
# Language configuration
# ---------------------------------------------------------------------------

# Some language names used by codesense.ingest differ from the grammar names
# exposed by tree-sitter-language-pack.
LANGUAGE_ALIASES = {
    "c_sharp": "csharp",
    "c#": "csharp",
    "cs": "csharp",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "shell": "bash",
    "sh": "bash",
    "yml": "yaml",
    "md": "markdown",
    "docker": "dockerfile",
}

# Each language maps to its own Tree-sitter node types.  Do not assume Python's
# `function_definition` / `class_definition` exist in every grammar.
SYMBOL_NODE_TYPES: dict[str, dict[str, set[str]]] = {
    "python": {
        "function": {"function_definition"},
        "class": {"class_definition"},
        "method": {"function_definition"},
        "type": set(),
        "container": set(),
    },
    "javascript": {
        "function": {
            "function_declaration",
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function_declaration",
            "generator_function",
        },
        "class": {"class_declaration", "class", "class_expression"},
        "method": {"method_definition"},
        "type": set(),
        "container": set(),
    },
    "typescript": {
        "function": {
            "function_declaration",
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function_declaration",
            "generator_function",
        },
        "class": {"class_declaration", "abstract_class_declaration"},
        "method": {
            "method_definition",
            "abstract_method_signature",
            "method_signature",
        },
        "type": {
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
        },
        "container": {"module", "internal_module"},
    },
    "tsx": {
        "function": {
            "function_declaration",
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function_declaration",
            "generator_function",
        },
        "class": {"class_declaration"},
        "method": {"method_definition"},
        "type": {
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
        },
        "container": {"module", "internal_module"},
    },
    "java": {
        "function": {"method_declaration", "constructor_declaration"},
        "class": {"class_declaration"},
        "method": {"method_declaration", "constructor_declaration"},
        "type": {
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "annotation_type_declaration",
        },
        "container": set(),
    },
    "go": {
        "function": {"function_declaration"},
        "class": {"type_declaration"},
        "method": {"method_declaration"},
        "type": set(),
        "container": set(),
    },
    "rust": {
        "function": {"function_item", "function_signature_item"},
        "class": {"struct_item", "enum_item", "union_item"},
        "method": {"function_item", "function_signature_item"},
        "type": {"trait_item", "type_item"},
        "container": {"impl_item", "mod_item"},
    },
    "c": {
        "function": {"function_definition"},
        "class": {"struct_specifier", "union_specifier", "enum_specifier"},
        "method": set(),
        "type": {"type_definition"},
        "container": set(),
    },
    "cpp": {
        "function": {"function_definition"},
        "class": {
            "class_specifier",
            "struct_specifier",
            "union_specifier",
            "enum_specifier",
        },
        "method": {"function_definition"},
        "type": {"type_definition", "alias_declaration"},
        "container": {"namespace_definition"},
    },
    "csharp": {
        "function": {
            "method_declaration",
            "constructor_declaration",
            "destructor_declaration",
            "operator_declaration",
        },
        "class": {
            "class_declaration",
            "struct_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
        },
        "method": {
            "method_declaration",
            "constructor_declaration",
            "destructor_declaration",
            "operator_declaration",
        },
        "type": set(),
        "container": {"namespace_declaration"},
    },
    "ruby": {
        "function": {"method", "singleton_method"},
        "class": {"class", "module"},
        "method": {"method", "singleton_method"},
        "type": set(),
        "container": set(),
    },
    "php": {
        "function": {"function_definition"},
        "class": {
            "class_declaration",
            "interface_declaration",
            "trait_declaration",
            "enum_declaration",
        },
        "method": {"method_declaration"},
        "type": set(),
        "container": {"namespace_definition"},
    },
    "kotlin": {
        "function": {"function_declaration"},
        "class": {"class_declaration", "object_declaration"},
        "method": {"function_declaration"},
        "type": {"type_alias"},
        "container": set(),
    },
    "swift": {
        "function": {
            "function_declaration",
            "init_declaration",
            "deinit_declaration",
            "subscript_declaration",
        },
        "class": {"class_declaration", "protocol_declaration"},
        "method": {
            "function_declaration",
            "init_declaration",
            "deinit_declaration",
            "subscript_declaration",
        },
        "type": set(),
        "container": set(),
    },
    "scala": {
        "function": {"function_definition"},
        "class": {"class_definition", "object_definition", "trait_definition"},
        "method": {"function_definition"},
        "type": set(),
        "container": set(),
    },
    "dart": {
        "function": {"function_signature"},
        "class": {
            "class_definition",
            "mixin_declaration",
            "extension_declaration",
            "enum_declaration",
        },
        "method": {"method_signature"},
        "type": {"type_alias"},
        "container": set(),
    },
    "lua": {
        "function": {"function_declaration"},
        "class": set(),
        "method": set(),
        "type": set(),
        "container": set(),
    },
}

# Per-language field names, wrapper nodes, body child types and import nodes.
LANGUAGE_FIELDS: dict[str, dict[str, object]] = {
    "python": {
        "wrapper": {"decorated_definition"},
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier"},
        "body_types": {"block"},
        "method_containers": set(),
    },
    "javascript": {
        "wrapper": {"export_statement"},
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "property_identifier"},
        "body_types": {"statement_block", "class_body"},
        "method_containers": set(),
    },
    "typescript": {
        "wrapper": {"export_statement", "expression_statement"},
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier", "property_identifier"},
        "body_types": {
            "statement_block",
            "class_body",
            "interface_body",
            "module_body",
        },
        "method_containers": set(),
    },
    "tsx": {
        "wrapper": {"export_statement", "expression_statement"},
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier", "property_identifier"},
        "body_types": {
            "statement_block",
            "class_body",
            "interface_body",
            "module_body",
        },
        "method_containers": set(),
    },
    "java": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier"},
        "body_types": {
            "class_body",
            "interface_body",
            "enum_body",
            "record_body",
            "annotation_type_body",
            "block",
        },
        "method_containers": set(),
    },
    "go": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier", "field_identifier"},
        "body_types": {"block", "type_spec"},
        "method_containers": set(),
    },
    "rust": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier"},
        "body_types": {"declaration_list", "field_declaration_list"},
        "method_containers": {"impl_item"},
    },
    "c": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier"},
        "body_types": {
            "compound_statement",
            "field_declaration_list",
            "enumerator_list",
        },
        "method_containers": set(),
    },
    "cpp": {
        "wrapper": {"template_declaration"},
        "name_field": "name",
        "body_field": "body",
        "name_types": {
            "identifier",
            "type_identifier",
            "field_identifier",
            "namespace_identifier",
        },
        "body_types": {
            "compound_statement",
            "field_declaration_list",
            "declaration_list",
        },
        "method_containers": set(),
    },
    "csharp": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier"},
        "body_types": {
            "declaration_list",
            "block",
            "enum_member_declaration_list",
        },
        "method_containers": set(),
    },
    "ruby": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "constant"},
        "body_types": {"body_statement"},
        "method_containers": set(),
    },
    "php": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"name", "identifier"},
        "body_types": {"declaration_list", "compound_statement"},
        "method_containers": set(),
    },
    "kotlin": {
        "wrapper": set(),
        "name_field": None,
        "body_field": None,
        "name_types": {"type_identifier", "simple_identifier"},
        "body_types": {"class_body", "enum_class_body", "function_body"},
        "method_containers": set(),
    },
    "swift": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"type_identifier", "simple_identifier", "user_type"},
        "body_types": {
            "class_body",
            "function_body",
            "protocol_body",
            "enum_class_body",
        },
        "method_containers": set(),
    },
    "scala": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier", "type_identifier"},
        "body_types": {"template_body", "block"},
        "method_containers": set(),
    },
    "dart": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": "body",
        "name_types": {"identifier"},
        "body_types": {
            "class_body",
            "extension_body",
            "enum_body",
            "function_body",
            "block",
        },
        "method_containers": set(),
    },
    "lua": {
        "wrapper": set(),
        "name_field": "name",
        "body_field": None,
        "name_types": {"identifier"},
        "body_types": {"block"},
        "method_containers": set(),
    },
}

IMPORT_NODE_TYPES: dict[str, set[str]] = {
    "python": {"import_statement", "import_from_statement"},
    "javascript": {"import_statement"},
    "typescript": {"import_statement"},
    "tsx": {"import_statement"},
    "java": {"import_declaration", "package_declaration"},
    "go": {"import_declaration", "package_clause"},
    "rust": {"use_declaration", "extern_crate_declaration"},
    "c": {"preproc_include"},
    "cpp": {"preproc_include", "using_declaration"},
    "csharp": {"using_directive"},
    "php": {"namespace_use_declaration"},
    "kotlin": {"import_header"},
    "swift": {"import_declaration"},
    "scala": {"import_declaration"},
    "dart": {"import_or_export", "library_import", "part_directive"},
    "ruby": set(),
    "lua": set(),
    "elixir": set(),
}

IMPORT_CONTAINER_TYPES: dict[str, set[str]] = {
    "kotlin": {"import_list"},
}

_IGNORED_LEFTOVER_TYPES = {
    "comment",
    "php_tag",
    "namespace_definition",
    "package_declaration",
}

_PARSER_CACHE: dict[str, Parser | None] = {}


@dataclass
class _Symbol:
    """One extracted definition. `outer` may include decorators/export."""

    outer: Node
    defn: Node
    kind: str
    name: str
    parent: str | None = None
    end_node: Node | None = None
    top: Node | None = None


# ---------------------------------------------------------------------------
# Language / parser helpers
# ---------------------------------------------------------------------------

def _normalize_language(language: str) -> str:
    lang = (language or "").strip().lower()
    return LANGUAGE_ALIASES.get(lang, lang)


def _language_for_file(f: SourceFile) -> str:
    """Use SourceFile.language, or infer it from the path when unset."""
    lang = (f.language or "").strip().lower()
    if lang and lang != "text":
        return lang

    name = Path(f.path).name
    if name in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[name]

    suffix = Path(f.path).suffix.lower()
    return LANGUAGE_EXTENSIONS.get(suffix, "text")


def _get_parser(language: str) -> Parser | None:
    """Return a cached Tree-sitter parser, or None when no grammar exists."""
    lang = _normalize_language(language)
    if lang in _PARSER_CACHE:
        return _PARSER_CACHE[lang]

    parser: Parser | None = None
    if lang and lang != "text":
        if _pack_get_parser is not None:
            try:
                parser = _pack_get_parser(lang)
            except Exception:
                parser = None
        if parser is None and _pack_get_language is not None:
            try:
                parser = Parser(_pack_get_language(lang))
            except Exception:
                parser = None

    _PARSER_CACHE[lang] = parser
    return parser


# ---------------------------------------------------------------------------
# Generic Tree-sitter helpers
# ---------------------------------------------------------------------------

def _text(node: Node | None) -> str:
    if node is None:
        return ""
    return node.text.decode("utf-8", errors="replace")


def _fields(language: str) -> dict[str, object]:
    return LANGUAGE_FIELDS.get(_normalize_language(language), {})


def _unwrap(node: Node, language: str) -> Node | None:
    """Strip decorator/export/template wrappers, keeping the inner definition."""
    lang = _normalize_language(language)
    wrappers = _fields(lang).get("wrapper", set())
    current: Node | None = node
    while current is not None and current.type in wrappers:
        inner = current.child_by_field_name("definition")
        if inner is None:
            inner = current.child_by_field_name("declaration")
        if inner is None:
            candidates = [
                c for c in current.named_children
                if c.type not in {"type_parameter_list", "template_parameter_list"}
            ]
            inner = candidates[-1] if candidates else None
        if inner is None:
            break
        current = inner
    return current


def _body_node(node: Node, language: str) -> Node | None:
    fields = _fields(language)
    body_field = fields.get("body_field")
    body: Node | None = None
    if body_field:
        body = node.child_by_field_name(str(body_field))
    if body is None:
        body_types = fields.get("body_types", set())
        for child in node.named_children:
            if child.type in body_types:
                body = child
                break
    return body


def _contains_type(node: Node, node_type: str) -> bool:
    if node.type == node_type:
        return True
    return any(_contains_type(child, node_type) for child in node.named_children)


def _declarator_name(node: Node | None) -> str:
    """Find the identifier inside C/C++ declarators like `int (*f)(int)`."""
    if node is None:
        return ""
    if node.type in {
        "identifier",
        "field_identifier",
        "type_identifier",
        "qualified_identifier",
        "destructor_name",
        "operator_name",
    }:
        return _text(node).strip()

    inner = node.child_by_field_name("declarator")
    if inner is not None:
        name = _declarator_name(inner)
        if name:
            return name

    for child in node.named_children:
        name = _declarator_name(child)
        if name:
            return name
    return ""


def _go_receiver_type(receiver: Node | None) -> str:
    if receiver is None:
        return ""
    for child in receiver.named_children:
        if child.type == "parameter_declaration":
            type_node = child.child_by_field_name("type")
            if type_node is not None:
                text = _text(type_node).strip()
                return text.lstrip("*").split(".")[-1]
    return ""


def _node_name(node: Node, language: str) -> str:
    lang = _normalize_language(language)
    fields = _fields(lang)

    # Go methods need the receiver type as a prefix: `func (t T) M()` -> T.M
    if lang == "go" and node.type == "method_declaration":
        receiver = node.child_by_field_name("receiver")
        recv_type = _go_receiver_type(receiver)
        method_name = _text(node.child_by_field_name("name")).strip()
        if recv_type and method_name:
            return f"{recv_type}.{method_name}"
        return method_name

    name_field = fields.get("name_field")
    candidate: Node | None = None
    if name_field:
        candidate = node.child_by_field_name(str(name_field))
    if candidate is None and name_field != "name":
        candidate = node.child_by_field_name("name")
    if candidate is not None:
        return _text(candidate).strip()

    if lang in {"c", "cpp"} and node.type in {
        "function_definition",
        "field_declaration",
        "declaration",
    }:
        declarator = node.child_by_field_name("declarator")
        name = _declarator_name(declarator)
        if name:
            return name

    if lang == "go" and node.type == "type_declaration":
        for child in node.named_children:
            if child.type == "type_spec":
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    return _text(name_node).strip()

    if lang == "rust" and node.type == "impl_item":
        type_node = node.child_by_field_name("type")
        if type_node is not None:
            return _text(type_node).strip()

    name_types = fields.get("name_types", set())
    for child in node.named_children:
        if child.type in name_types:
            return _text(child).strip()

    # Last resort: look one level down for a named field or known name type.
    for child in node.named_children:
        if name_field:
            nested = child.child_by_field_name(str(name_field))
            if nested is not None:
                return _text(nested).strip()
        if child.type in name_types:
            return _text(child).strip()
    for child in node.named_children:
        for grandchild in child.named_children:
            if grandchild.type in name_types:
                return _text(grandchild).strip()

    return ""


def _qualify(prefix: str | None, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _docstring(defn: Node, language: str, body: Node | None) -> str:
    """First Python docstring, or a leading comment for other languages."""
    lang = _normalize_language(language)
    if lang == "python" and body is not None and body.named_children:
        first = body.named_children[0]
        if first.type == "docstring":
            return _text(first).strip("\"' \n")
        if first.type == "expression_statement" and first.named_children:
            inner = first.named_children[0]
            if inner.type == "string":
                return _text(inner).strip("\"' \n")
    return ""


def _leading_comment(node: Node) -> str:
    parts: list[str] = []
    prev = node.prev_named_sibling
    while prev is not None and prev.type == "comment":
        parts.append(_text(prev))
        prev = prev.prev_named_sibling
    if not parts:
        return ""
    text = "\n".join(reversed(parts)).strip()
    text = re.sub(r"^/\*+|\*+/$", "", text, flags=re.S)
    text = re.sub(r"(?m)^\s*\*\s?", "", text)
    text = re.sub(r"(?m)^\s*//+\s?", "", text)
    return text.strip()[:500]


# ---------------------------------------------------------------------------
# Imports and symbols
# ---------------------------------------------------------------------------

def _extract_imports(root: Node, language: str) -> list[str]:
    lang = _normalize_language(language)
    import_types = IMPORT_NODE_TYPES.get(lang, set())
    container_types = IMPORT_CONTAINER_TYPES.get(lang, set())
    imports: list[str] = []

    for node in root.named_children:
        if node.type in import_types:
            imports.append(_text(node).strip())
        elif node.type in container_types:
            for child in node.named_children:
                if child.type in import_types:
                    imports.append(_text(child).strip())
        elif lang == "ruby" and node.type == "call":
            text = _text(node).strip()
            if text.startswith(("require ", "require_relative ", "load ")):
                imports.append(text)
        elif lang == "lua":
            text = _text(node).strip()
            if "require(" in text or text.startswith("require"):
                imports.append(text.splitlines()[0].strip())
        elif lang == "elixir" and node.type == "call":
            target = node.child_by_field_name("target")
            if target is not None and _text(target).strip() in {
                "import", "alias", "require", "use",
            }:
                imports.append(_text(node).splitlines()[0].strip())

    return imports


def _kind_for(defn: Node, language: str, config: dict[str, set[str]],
              inside_class: bool) -> str | None:
    lang = _normalize_language(language)
    node_type = defn.type

    if node_type in config.get("class", set()):
        return "class"
    if node_type in config.get("type", set()):
        return "type"
    if node_type in config.get("method", set()):
        if inside_class:
            return "method"
        # Node types that are *always* methods (e.g. Go method_declaration,
        # Java constructor_declaration) are not in the "function" set.
        if node_type not in config.get("function", set()):
            return "method"
        return "function"
    if node_type in config.get("function", set()):
        return "method" if inside_class else "function"
    if node_type in config.get("container", set()):
        return "container"

    # C++ out-of-line/in-class method declarations: `void m();`
    if lang == "cpp" and node_type == "field_declaration":
        declarator = defn.child_by_field_name("declarator")
        if declarator is not None and _contains_type(
            declarator, "function_declarator"
        ):
            return "method" if inside_class else "function"

    return None


def _collect_symbols(node: Node, language: str, config: dict[str, set[str]],
                     symbols: list[_Symbol], parent: str | None,
                     prefix: str | None, inside_class: bool,
                     top: Node) -> None:
    lang = _normalize_language(language)
    fields = _fields(lang)
    defn = _unwrap(node, lang)
    if defn is None:
        return

    # JS/TS: `const f = () => ...` is a function declaration wrapped in a
    # lexical_declaration / variable_declarator.
    if lang in {"javascript", "typescript", "tsx"} and defn.type in {
        "lexical_declaration", "variable_declaration",
    }:
        for child in defn.named_children:
            if child.type != "variable_declarator":
                continue
            value = child.child_by_field_name("value")
            if value is None or value.type not in config.get("function", set()):
                continue
            name_node = child.child_by_field_name("name")
            name = _text(name_node).strip() or "<anonymous>"
            symbols.append(_Symbol(
                outer=node,
                defn=value,
                kind="method" if inside_class else "function",
                name=_qualify(prefix, name),
                parent=parent,
                top=top,
            ))
        return

    kind = _kind_for(defn, lang, config, inside_class)
    if kind is None:
        return

    if kind == "container":
        body = _body_node(defn, lang)
        if body is None:
            return
        container_name = _node_name(defn, lang)
        new_prefix = _qualify(prefix, container_name) if container_name else prefix
        method_container = defn.type in fields.get("method_containers", set())
        for child in body.named_children:
            _collect_symbols(
                child, lang, config, symbols, parent, new_prefix,
                inside_class or method_container, top,
            )
        return

    name = _node_name(defn, lang) or "<anonymous>"
    qualname = _qualify(prefix, name)

    end_node: Node | None = None
    if lang == "dart" and defn.type in {"function_signature", "method_signature"}:
        sibling = defn.next_named_sibling
        if sibling is not None and sibling.type == "function_body":
            end_node = sibling

    symbols.append(_Symbol(
        outer=node,
        defn=defn,
        kind=kind,
        name=qualname,
        parent=parent,
        end_node=end_node,
        top=top,
    ))

    if kind in {"class", "type"}:
        body = _body_node(defn, lang)
        if body is not None:
            for child in body.named_children:
                _collect_symbols(
                    child, lang, config, symbols, qualname, qualname, True, top,
                )


def _extract_symbols(root: Node, language: str) -> list[_Symbol]:
    lang = _normalize_language(language)
    config = SYMBOL_NODE_TYPES.get(lang)
    if not config:
        return []

    symbols: list[_Symbol] = []
    for top in root.named_children:
        _collect_symbols(
            top, lang, config, symbols, parent=None, prefix=None,
            inside_class=False, top=top,
        )
    return symbols


# ---------------------------------------------------------------------------
# Chunk builders
# ---------------------------------------------------------------------------

def _make_chunk(f: SourceFile, outer: Node, defn: Node, kind: str,
                qualname: str, imports: list[str], language: str,
                end_node: Node | None = None) -> CodeChunk:
    lang = _normalize_language(language)
    body = _body_node(defn, lang)
    docstring = _docstring(defn, lang, body)
    if not docstring:
        docstring = _leading_comment(outer)

    if end_node is not None and end_node.end_byte > outer.end_byte:
        raw = f.content.encode("utf-8")
        code = raw[outer.start_byte:end_node.end_byte].decode(
            "utf-8", errors="replace"
        )
        end_line = end_node.end_point[0] + 1
    else:
        code = _text(outer)
        end_line = outer.end_point[0] + 1

    sig_node = defn
    if outer.type in {
        "lexical_declaration", "variable_declarator", "export_statement",
    } and defn.type in {"arrow_function", "function_expression"}:
        sig_node = outer
    signature = _text(sig_node).split("\n", 1)[0].strip()

    return CodeChunk(
        id=f"{f.path}::{qualname}",
        file_path=f.path,
        kind=kind,
        name=qualname,
        signature=signature,
        docstring=docstring,
        start_line=outer.start_point[0] + 1,
        end_line=end_line,
        code=code,
        imports=imports,
        language=language,
    )


def _fallback_chunk_file(f: SourceFile) -> list[CodeChunk]:
    """Overlapping line-range fallback used when no grammar exists or parsing fails."""
    lines = f.content.splitlines()
    chunks: list[CodeChunk] = []
    if not lines:
        return chunks

    step = FALLBACK_CHUNK_LINES - FALLBACK_OVERLAP_LINES
    for start in range(0, len(lines), step):
        end = min(start + FALLBACK_CHUNK_LINES, len(lines))
        code = "\n".join(lines[start:end])
        if code.strip():
            idx = len(chunks)
            chunks.append(
                CodeChunk(
                    id=f"{f.path}::fragment_{idx}",
                    file_path=f.path,
                    kind="fragment",
                    name=f"fragment_{idx}",
                    signature="",
                    docstring="",
                    start_line=start + 1,
                    end_line=end,
                    code=code,
                    language=f.language,
                )
            )
        if end == len(lines):
            break
    return chunks


def chunk_file(f: SourceFile) -> list[CodeChunk]:
    try:
        language = _language_for_file(f)
        parser = _get_parser(language)
        if parser is None:
            return _fallback_chunk_file(f)
        tree = parser.parse(f.content.encode("utf-8"))
        root = tree.root_node if tree is not None else None
        if root is None:
            return _fallback_chunk_file(f)
    except Exception:
        return _fallback_chunk_file(f)

    imports = _extract_imports(root, language)
    symbols = _extract_symbols(root, language)

    children: dict[str, list[_Symbol]] = {}
    for sym in symbols:
        if sym.parent is not None:
            children.setdefault(sym.parent, []).append(sym)

    chunks: list[CodeChunk] = []

    def emit_symbol(sym: _Symbol) -> None:
        if sym.kind in {"class", "type"}:
            direct = children.get(sym.name, [])
            methods = [c for c in direct if c.kind in {"method", "function"}]
            last = sym.end_node or sym.outer
            n_lines = last.end_point[0] - sym.outer.start_point[0] + 1
            if n_lines <= MAX_CHUNK_LINES or not methods:
                chunks.append(_make_chunk(
                    f, sym.outer, sym.defn, sym.kind, sym.name,
                    imports, language, sym.end_node,
                ))
            else:
                for child in direct:
                    if child.kind in {"method", "function"}:
                        chunks.append(_make_chunk(
                            f, child.outer, child.defn, "method", child.name,
                            imports, language, child.end_node,
                        ))
                    elif child.kind in {"class", "type"}:
                        emit_symbol(child)
            return

        chunks.append(_make_chunk(
            f, sym.outer, sym.defn, sym.kind, sym.name,
            imports, language, sym.end_node,
        ))

    for sym in symbols:
        if sym.parent is None:
            emit_symbol(sym)

    # Keep meaningful module-level code (config, app setup, routes) as one chunk.
    consumed_tops = {id(sym.top) for sym in symbols if sym.top is not None}
    lang_key = _normalize_language(language)
    import_types = IMPORT_NODE_TYPES.get(lang_key, set())
    container_types = IMPORT_CONTAINER_TYPES.get(lang_key, set())
    leftover: list[Node] = []
    for node in root.named_children:
        if id(node) in consumed_tops:
            continue
        if node.type in import_types or node.type in container_types:
            continue
        if node.type in _IGNORED_LEFTOVER_TYPES:
            continue
        leftover.append(node)

    if leftover:
        code = "\n".join(_text(node) for node in leftover)
        if len(code.strip().splitlines()) >= 3:
            chunks.append(CodeChunk(
                id=f"{f.path}::<module>",
                file_path=f.path,
                kind="module",
                name="<module>",
                signature="",
                docstring="",
                start_line=leftover[0].start_point[0] + 1,
                end_line=leftover[-1].end_point[0] + 1,
                code=code,
                imports=imports,
                language=language,
            ))

    if not chunks and f.content.strip():
        return _fallback_chunk_file(f)

    # Overloaded methods (Java/C#/C++/TS) can share a qualified name. Keep
    # chunk ids unique because the search index uses them as primary keys.
    seen: dict[str, int] = {}
    for chunk in chunks:
        base_id = chunk.id
        if base_id in seen:
            seen[base_id] += 1
            chunk.id = f"{base_id}#{seen[base_id]}"
        else:
            seen[base_id] = 1

    return chunks


def chunk_repo(files: list[SourceFile]) -> list[CodeChunk]:
    out: list[CodeChunk] = []
    for f in files:
        try:
            out.extend(chunk_file(f))
        except Exception:
            out.extend(_fallback_chunk_file(f))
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
