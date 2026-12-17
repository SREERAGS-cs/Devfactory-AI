import ast
from dataclasses import dataclass
import re

_JUSTIFICATION_INLINE_RE = re.compile(
    r"#\s*(?:ALLOW_DUPLICATE|DUPLICATE_JUSTIFICATION)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_JUSTIFICATION_NAMED_RE = re.compile(
    r"#\s*(?:ALLOW_DUPLICATE|DUPLICATE_JUSTIFICATION)\(\s*([A-Za-z0-9_.]+)\s*\)\s*:\s*(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExistingSymbolEntry:
    name: str
    qualified_name: str
    kind: str  # "function", "method", "class", "nested_function"
    file_path: str
    parent_class: str | None
    start_line: int
    end_line: int
    source: str = ""


@dataclass(frozen=True)
class DuplicateCollision:
    proposed_name: str
    proposed_qualified_name: str
    kind: str
    proposed_file: str
    proposed_line: int
    existing: ExistingSymbolEntry | None
    reason: str
    justification: str | None = None


class ExistingSymbolIndex:
    """Searchable index of existing Python symbols built from repository discovery."""

    def __init__(self, entries: list[ExistingSymbolEntry] | None = None):
        self._entries: list[ExistingSymbolEntry] = []
        self._seen: set[tuple[str, str, str, int]] = set()
        for entry in entries or []:
            self.add(entry)

    def add(self, entry: ExistingSymbolEntry) -> None:
        key = (entry.file_path, entry.qualified_name, entry.kind, entry.start_line)
        if key in self._seen:
            return
        self._seen.add(key)
        self._entries.append(entry)

    def __len__(self) -> int:
        return len(self._entries)

    def all_entries(self) -> list[ExistingSymbolEntry]:
        return list(self._entries)

    def find_top_level_collisions(
        self,
        name: str,
        kind: str,
        exclude_file: str | None = None,
    ) -> list[ExistingSymbolEntry]:
        norm_excl = _norm_path(exclude_file) if exclude_file else None
        return [
            e
            for e in self._entries
            if e.kind == kind
            and e.name == name
            and (norm_excl is None or e.file_path != norm_excl)
        ]

    def find_method_collisions(
        self,
        parent_class: str,
        method_name: str,
        exclude_file: str | None = None,
    ) -> list[ExistingSymbolEntry]:
        norm_excl = _norm_path(exclude_file) if exclude_file else None
        return [
            e
            for e in self._entries
            if e.kind == "method"
            and e.parent_class == parent_class
            and e.name == method_name
            and (norm_excl is None or e.file_path != norm_excl)
        ]


def _norm_path(path_str: str | None) -> str:
    return (path_str or "").strip().replace("\\", "/").lstrip("./")


def _parse_entry_from_dict(raw: dict) -> ExistingSymbolEntry | None:
    if not isinstance(raw, dict):
        return None
    file_path = _norm_path(raw.get("file_path"))
    raw_name = (raw.get("name") or "").strip()
    kind = (raw.get("kind") or "function").strip()
    if not file_path or not raw_name:
        return None

    parent_class = raw.get("parent_class")
    qualified_name = (raw.get("qualified_name") or raw_name).strip()
    short_name = raw_name

    if kind == "method":
        if parent_class and "." not in qualified_name:
            qualified_name = f"{parent_class}.{short_name}"
        elif "." in qualified_name and not parent_class:
            parent_class, short_name = qualified_name.split(".", 1)
    elif kind == "nested_function" and "." in raw_name:
        short_name = raw_name.split(".", 1)[1]

    return ExistingSymbolEntry(
        name=short_name,
        qualified_name=qualified_name,
        kind=kind,
        file_path=file_path,
        parent_class=parent_class,
        start_line=int(raw.get("start_line") or 0),
        end_line=int(raw.get("end_line") or 0),
        source=raw.get("source") or "",
    )


def build_existing_symbol_index(discovery_report: dict | None) -> ExistingSymbolIndex:
    """Build an ExistingSymbolIndex from a repository discovery report."""
    index = ExistingSymbolIndex()
    if not isinstance(discovery_report, dict):
        return index

    for raw in discovery_report.get("symbol_index") or []:
        entry = _parse_entry_from_dict(raw)
        if entry is not None:
            index.add(entry)

    for raw in discovery_report.get("relevant_symbols") or []:
        entry = _parse_entry_from_dict(raw)
        if entry is not None:
            index.add(entry)

    return index


def _find_justification(lines: list[str], node: ast.AST, qualified_name: str, short_name: str) -> str | None:
    """Check inline or preceding comments (or named file-level markers) for explicit duplicate justification."""
    decorators = getattr(node, "decorator_list", None) or []
    first_line = min([node.lineno] + [d.lineno for d in decorators])

    # 1. Inline comment on the def/class line itself
    if 1 <= node.lineno <= len(lines):
        m = _JUSTIFICATION_INLINE_RE.search(lines[node.lineno - 1])
        if m and m.group(1).strip():
            return m.group(1).strip()

    # 2. Preceding comment lines immediately above the definition/decorators
    idx = first_line - 2
    checked = 0
    while idx >= 0 and checked < 3:
        line_str = lines[idx].strip()
        if not line_str:
            idx -= 1
            continue
        if line_str.startswith("#"):
            m = _JUSTIFICATION_INLINE_RE.search(line_str)
            if m and m.group(1).strip():
                return m.group(1).strip()
            checked += 1
            idx -= 1
            continue
        break

    # 3. Explicit named marker anywhere in comments, e.g. # ALLOW_DUPLICATE(foo): reason
    for line_str in lines:
        m = _JUSTIFICATION_NAMED_RE.search(line_str)
        if m and m.group(1).strip() in (qualified_name, short_name) and m.group(2).strip():
            return m.group(2).strip()

    return None


def _extract_proposed_definitions(code: str) -> list[tuple[str, str | None, str, int, str | None]]:
    """Return list of (kind, parent_class, name, lineno, justification) from proposed Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines()
    defs: list[tuple[str, str | None, str, int, str | None]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            just = _find_justification(lines, node, node.name, node.name)
            defs.append(("function", None, node.name, node.lineno, just))
        elif isinstance(node, ast.ClassDef):
            just = _find_justification(lines, node, node.name, node.name)
            defs.append(("class", None, node.name, node.lineno, just))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{node.name}.{child.name}"
                    c_just = _find_justification(lines, child, qname, child.name) or just
                    defs.append(("method", node.name, child.name, child.lineno, c_just))

    return defs


def check_proposed_python_duplicates(
    file_path: str,
    proposed_code: str,
    symbol_index: ExistingSymbolIndex | None,
    *,
    is_overwrite: bool = False,
    ignore_existing_symbols: set[tuple[str, str | None, str]] | None = None,
) -> tuple[list[DuplicateCollision], list[DuplicateCollision]]:
    """
    Detect exact symbol-name collisions in proposed Python code against `symbol_index`
    and intra-file duplicates.

    Returns `(blocked_collisions, allowed_collisions)`.
    """
    norm_file = _norm_path(file_path)
    if not norm_file.lower().endswith(".py"):
        return [], []

    proposed_defs = _extract_proposed_definitions(proposed_code)
    if not proposed_defs:
        return [], []

    exclude_file = norm_file if is_overwrite else None
    ignore_set = ignore_existing_symbols or set()
    seen_in_file: dict[tuple[str, str | None, str], int] = {}

    blocked: list[DuplicateCollision] = []
    allowed: list[DuplicateCollision] = []

    for kind, parent_class, name, lineno, justification in proposed_defs:
        qname = f"{parent_class}.{name}" if parent_class else name
        scope_key = (kind, parent_class, name)

        # Check intra-file duplicate definitions (same symbol defined twice in the same scope)
        if scope_key in seen_in_file:
            prev_line = seen_in_file[scope_key]
            collision = DuplicateCollision(
                proposed_name=name,
                proposed_qualified_name=qname,
                kind=kind,
                proposed_file=norm_file,
                proposed_line=lineno,
                existing=None,
                reason=f"Duplicate {kind} '{qname}' defined multiple times in '{norm_file}' (lines {prev_line} and {lineno}).",
                justification=justification,
            )
            if justification:
                allowed.append(collision)
            else:
                blocked.append(collision)
            continue
        seen_in_file[scope_key] = lineno

        if scope_key in ignore_set or symbol_index is None or len(symbol_index) == 0:
            continue

        if kind in ("function", "class"):
            matches = symbol_index.find_top_level_collisions(name, kind, exclude_file=exclude_file)
        elif kind == "method" and parent_class:
            matches = symbol_index.find_method_collisions(parent_class, name, exclude_file=exclude_file)
        else:
            matches = []

        if not matches:
            continue

        existing = matches[0]
        collision = DuplicateCollision(
            proposed_name=name,
            proposed_qualified_name=qname,
            kind=kind,
            proposed_file=norm_file,
            proposed_line=lineno,
            existing=existing,
            reason=(
                f"Duplicate {kind} '{qname}' in '{norm_file}' (line {lineno}) "
                f"already exists in '{existing.file_path}' (lines {existing.start_line}-{existing.end_line})."
            ),
            justification=justification,
        )
        if justification:
            allowed.append(collision)
        else:
            blocked.append(collision)

    return blocked, allowed


def extract_symbol_scope_keys(code: str) -> set[tuple[str, str | None, str]]:
    """Return `(kind, parent_class, name)` keys for all definitions in a Python source string."""
    return {(kind, parent, name) for kind, parent, name, _, _ in _extract_proposed_definitions(code)}
