import ast
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import hashlib
import importlib
import math
import os
from pathlib import Path
import re
import threading

from backend.services.dependency_graph import ImportSpec, build_module_dependency_graph
from backend.services.repo_index import PersistentRepoIndex, sha256_bytes, sha256_text

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    ".devfactory",
}

BINARY_EXTENSIONS = {
    ".pyc", ".pyo", ".pyd", ".exe", ".dll", ".so", ".dylib",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".7z", ".rar",
    ".db", ".sqlite", ".sqlite3", ".bin", ".lock", ".whl",
}

SUPPORTED_SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".cs", ".rb", ".php", ".sql",
    ".html", ".css", ".json", ".yaml", ".yml", ".toml", ".md", ".txt",
}

MAX_FILE_BYTES = 128 * 1024  # 128 KB safety cap per file
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "to", "in", "of", "on", "with",
    "by", "from", "as", "is", "are", "be", "this", "that", "it", "into",
    "add", "create", "implement", "build", "make", "update", "feature",
    "system", "app", "application", "module", "file", "new", "existing",
}


def _tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text or "")
    tokens = []
    for tok in raw_tokens:
        # Split snake_case and camelCase
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").lower().split()
        for p in parts:
            if len(p) >= 2 and p not in STOPWORDS:
                tokens.append(p)
    return tokens


@dataclass
class SymbolRecord:
    file_path: str
    name: str
    kind: str  # "function", "method", "class", "nested_function"
    docstring: str
    start_line: int
    end_line: int
    source: str = ""
    source_sha256: str = ""
    abs_path: Path | None = field(default=None, repr=False)

    def get_source(self) -> str:
        if self.source:
            return self.source
        if self.abs_path is not None and self.start_line >= 1 and self.end_line >= self.start_line:
            try:
                raw = self.abs_path.read_bytes()
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw.decode("latin-1", errors="replace")
                lines = text.splitlines(keepends=True)
                if self.start_line <= len(lines):
                    self.source = "".join(
                        lines[self.start_line - 1 : min(self.end_line, len(lines))]
                    ).rstrip("\r\n")
            except OSError:
                pass
        return self.source

    def searchable_text(self) -> str:
        parts = [self.file_path, self.name, self.docstring, self.get_source()[:2000]]
        return "\n".join(p for p in parts if p)


@dataclass
class SourceFileRecord:
    rel_path: str
    size_bytes: int
    extension: str
    content: str = ""
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    symbols: list[SymbolRecord] = field(default_factory=list)
    import_specs: list[ImportSpec] = field(default_factory=list)
    searchable_excerpt: str = field(default="", repr=False)
    abs_path: Path | None = field(default=None, repr=False)

    def get_content(self) -> str:
        if self.content:
            return self.content
        if self.abs_path is not None and self.abs_path.is_file():
            try:
                raw = self.abs_path.read_bytes()
                try:
                    self.content = raw.decode("utf-8")
                except UnicodeDecodeError:
                    self.content = raw.decode("latin-1", errors="replace")
            except OSError:
                pass
        return self.content

    def searchable_text(self) -> str:
        excerpt = self.searchable_excerpt or self.get_content()[:4000]
        parts = [
            self.rel_path,
            " ".join(self.classes),
            " ".join(self.functions),
            " ".join(self.imports),
            excerpt,
        ]
        return "\n".join(p for p in parts if p)


@dataclass
class WorkspaceInventory:
    workspace_path: str
    total_files_scanned: int
    files: list[SourceFileRecord] = field(default_factory=list)
    skipped_files: list[dict] = field(default_factory=list)


_MODEL_CACHE_LOCK = threading.Lock()
_SENTENCE_TRANSFORMER_CACHE: dict[str, object] = {}
_EMBEDDING_CACHE_LOCK = threading.Lock()
_FILE_EMBEDDING_CACHE: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
_MAX_EMBEDDING_CACHE_SIZE = 2000


class EmbeddingProvider:
    """Modular embedding interface so providers can be swapped without changing discovery."""

    provider_name: str = "base"
    supports_incremental_cache: bool = False

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class LocalTfidfEmbeddingProvider(EmbeddingProvider):
    """Memory-efficient sparse TF-IDF + char-ngram embedding provider (no dense matrix allocation)."""

    provider_name = "local-tfidf"
    supports_incremental_cache = False

    def _featurize(self, text: str) -> Counter:
        words = _tokenize(text)
        counts = Counter(words)
        # Add character 3-grams for partial/morphological matching (e.g. calculate vs calculation)
        for w in words:
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    counts[f"~{w[i:i+3]}"] += 0.5
        return counts

    def embed_texts(self, texts: list[str]) -> list[dict[str, float]]:
        """Return L2-normalized sparse `{term: weight}` dicts containing only non-zero weights."""
        if not texts:
            return []

        doc_counters = [self._featurize(t) for t in texts]
        df: Counter[str] = Counter()
        for cnt in doc_counters:
            for term in cnt:
                df[term] += 1

        if not df:
            return [{} for _ in texts]

        n_docs = len(texts)
        idf = {
            term: math.log((n_docs + 1) / (doc_freq + 1)) + 1.0
            for term, doc_freq in df.items()
        }

        sparse_vectors: list[dict[str, float]] = []
        for cnt in doc_counters:
            if not cnt:
                sparse_vectors.append({})
                continue
            raw_weights = {
                term: tf * idf[term]
                for term, tf in cnt.items()
                if tf > 0
            }
            norm = math.sqrt(sum(w * w for w in raw_weights.values()))
            if norm <= 0.0:
                sparse_vectors.append({})
            else:
                sparse_vectors.append({term: w / norm for term, w in raw_weights.items()})
        return sparse_vectors

    def score_query(self, query: str, doc_texts: list[str]) -> list[float]:
        """Compute cosine similarity between `query` and `doc_texts` using a sparse inverted index."""
        if not doc_texts:
            return []
        sparse_vecs = self.embed_texts([query] + doc_texts)
        query_vec = sparse_vecs[0]
        if not query_vec:
            return [0.0] * len(doc_texts)

        inverted: dict[str, list[tuple[int, float]]] = {}
        for doc_idx, doc_vec in enumerate(sparse_vecs[1:]):
            for term in query_vec:
                w = doc_vec.get(term)
                if w:
                    inverted.setdefault(term, []).append((doc_idx, w))

        scores = [0.0] * len(doc_texts)
        for term, q_weight in query_vec.items():
            for doc_idx, d_weight in inverted.get(term, ()):
                scores[doc_idx] += q_weight * d_weight
        return scores


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local neural embedding provider backed by sentence-transformers (e.g., all-MiniLM-L6-v2)."""

    supports_incremental_cache = True

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("DEVFACTORY_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.provider_name = f"sentence-transformers:{self.model_name}"

    def _get_model(self):
        with _MODEL_CACHE_LOCK:
            if self.model_name not in _SENTENCE_TRANSFORMER_CACHE:
                st_module = importlib.import_module("sentence_transformers")
                _SENTENCE_TRANSFORMER_CACHE[self.model_name] = st_module.SentenceTransformer(
                    self.model_name
                )
            return _SENTENCE_TRANSFORMER_CACHE[self.model_name]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=min(32, max(1, len(texts))),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]


class FallbackEmbeddingProvider(EmbeddingProvider):
    """Tries neural embeddings first and falls back to LocalTfidfEmbeddingProvider on any failure."""

    def __init__(self, primary: EmbeddingProvider, fallback: EmbeddingProvider | None = None):
        self.primary = primary
        self.fallback = fallback or LocalTfidfEmbeddingProvider()
        self._primary_failed = False
        self.provider_name = primary.provider_name

    @property
    def supports_incremental_cache(self) -> bool:
        if self._primary_failed:
            return self.fallback.supports_incremental_cache
        return self.primary.supports_incremental_cache

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self._primary_failed:
            try:
                vecs = self.primary.embed_texts(texts)
                self.provider_name = self.primary.provider_name
                return vecs
            except Exception as exc:
                self._primary_failed = True
                self.provider_name = self.fallback.provider_name
                print(
                    f"[DISCOVERY] Neural embedding provider unavailable ({exc}); "
                    f"falling back to {self.fallback.provider_name}.",
                    flush=True,
                )
        self.provider_name = self.fallback.provider_name
        return self.fallback.embed_texts(texts)


def get_default_embedding_provider(mode: str | None = None, model_name: str | None = None) -> EmbeddingProvider:
    selected = (mode or os.getenv("DEVFACTORY_EMBEDDING_PROVIDER", "auto")).strip().lower()
    if selected == "tfidf":
        return LocalTfidfEmbeddingProvider()
    neural = SentenceTransformerEmbeddingProvider(model_name=model_name)
    if selected == "neural":
        return neural
    return FallbackEmbeddingProvider(primary=neural, fallback=LocalTfidfEmbeddingProvider())


def _cosine_similarity(vec_a, vec_b) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if isinstance(vec_a, dict) and isinstance(vec_b, dict):
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return float(sum(w * vec_b[k] for k, w in vec_a.items() if k in vec_b))
    if len(vec_a) != len(vec_b):
        return 0.0
    if np is not None:
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        return float(np.dot(a, b))
    return float(sum(x * y for x, y in zip(vec_a, vec_b)))


def _extract_node_source(content: str, lines: list[str], node: ast.AST) -> tuple[int, int, str]:
    decorators = getattr(node, "decorator_list", None) or []
    start_line = min([node.lineno] + [d.lineno for d in decorators])
    end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
    if decorators and lines and 1 <= start_line <= end_line <= len(lines):
        source = "\n".join(lines[start_line - 1 : end_line])
    else:
        source = ast.get_source_segment(content, node) or ""
        if not source and lines and 1 <= start_line <= end_line <= len(lines):
            source = "\n".join(lines[start_line - 1 : end_line])
    return start_line, end_line, source


def _extract_python_symbols(rel_path: str, content: str) -> list[SymbolRecord]:
    symbols: list[SymbolRecord] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return symbols

    lines = content.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start_l, end_l, src = _extract_node_source(content, lines, node)
            if src:
                symbols.append(
                    SymbolRecord(
                        file_path=rel_path,
                        name=node.name,
                        kind="function",
                        docstring=ast.get_docstring(node) or "",
                        start_line=start_l,
                        end_line=end_l,
                        source=src,
                    )
                )
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    c_start, c_end, c_src = _extract_node_source(content, lines, child)
                    if c_src:
                        symbols.append(
                            SymbolRecord(
                                file_path=rel_path,
                                name=f"{node.name}.{child.name}",
                                kind="nested_function",
                                docstring=ast.get_docstring(child) or "",
                                start_line=c_start,
                                end_line=c_end,
                                source=c_src,
                            )
                        )
        elif isinstance(node, ast.ClassDef):
            start_l, end_l, src = _extract_node_source(content, lines, node)
            if src:
                symbols.append(
                    SymbolRecord(
                        file_path=rel_path,
                        name=node.name,
                        kind="class",
                        docstring=ast.get_docstring(node) or "",
                        start_line=start_l,
                        end_line=end_l,
                        source=src,
                    )
                )
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start, m_end, m_src = _extract_node_source(content, lines, child)
                    if m_src:
                        symbols.append(
                            SymbolRecord(
                                file_path=rel_path,
                                name=f"{node.name}.{child.name}",
                                kind="method",
                                docstring=ast.get_docstring(child) or "",
                                start_line=m_start,
                                end_line=m_end,
                                source=m_src,
                            )
                        )
    return symbols


def _analyze_python_source_detailed(content: str) -> tuple[list[str], list[str], list[str], list[ImportSpec]]:
    functions, classes, imports, import_specs = [], [], [], []
    try:
        tree = ast.parse(content)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions.append(f"{node.name}.{child.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
                    import_specs.append(
                        ImportSpec(module=alias.name, names=(), level=0, is_from=False)
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
                import_specs.append(
                    ImportSpec(
                        module=node.module,
                        names=tuple(alias.name for alias in node.names),
                        level=int(getattr(node, "level", 0) or 0),
                        is_from=True,
                    )
                )
    except SyntaxError:
        functions = re.findall(r"(?m)^[ \t]*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", content)
        classes = re.findall(r"(?m)^[ \t]*class\s+([A-Za-z_][A-Za-z0-9_]*)", content)
        imports = re.findall(r"(?m)^[ \t]*(?:from|import)\s+([A-Za-z0-9_.]+)", content)
        import_specs = [
            ImportSpec(module=imp, names=(), level=0, is_from=False)
            for imp in imports
        ]
    return functions, classes, imports, import_specs


def _analyze_python_source(content: str) -> tuple[list[str], list[str], list[str]]:
    functions, classes, imports, _ = _analyze_python_source_detailed(content)
    return functions, classes, imports


def _analyze_generic_source(content: str) -> tuple[list[str], list[str], list[str]]:
    functions = re.findall(r"(?m)(?:function|def|func|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", content)
    classes = re.findall(r"(?m)class\s+([A-Za-z_][A-Za-z0-9_]*)", content)
    imports = re.findall(r"(?m)(?:import\s+.*from\s+['\"]([^'\"]+)['\"]|require\(['\"]([^'\"]+)['\"]\))", content)
    flat_imports = [a or b for a, b in imports if (a or b)]
    return functions[:40], classes[:20], flat_imports[:30]


class RepositoryInspector:
    """Safely scans a project workspace (read-only) and extracts source structure."""

    def __init__(self, max_file_bytes: int = MAX_FILE_BYTES):
        self.max_file_bytes = max_file_bytes

    def inspect(
        self,
        workspace_path: str | Path,
        use_index: bool = True,
        force_rebuild: bool = False,
    ) -> WorkspaceInventory:
        root = Path(workspace_path).resolve()
        inventory = WorkspaceInventory(workspace_path=str(root), total_files_scanned=0)
        if not root.exists() or not root.is_dir():
            return inventory

        index = PersistentRepoIndex(root) if use_index else None
        existing_files: dict[str, dict] = {}
        existing_syms: dict[str, list[dict]] = {}
        if index is not None:
            existing_files, existing_syms = index.load_snapshot()

        seen_paths: set[str] = set()
        upserts: list[dict] = []
        metadata_updates: list[tuple[str, int, int]] = []

        def _on_walk_error(exc: OSError) -> None:
            bad_path = str(exc.filename or root)
            try:
                rel_bad = str(Path(bad_path).resolve().relative_to(root)).replace("\\", "/")
            except ValueError:
                rel_bad = bad_path
            inventory.skipped_files.append({"path": rel_bad, "reason": f"directory error: {exc}"})

        def _record_from_indexed(rel_p: str, meta: dict, abs_p: Path) -> SourceFileRecord:
            specs = [
                ImportSpec(
                    module=sp.get("module"),
                    names=tuple(sp.get("names") or ()),
                    level=int(sp.get("level") or 0),
                    is_from=bool(sp.get("is_from")),
                )
                for sp in meta.get("import_specs", [])
            ]
            syms = [
                SymbolRecord(
                    file_path=rel_p,
                    name=s["qualified_name"] if s["kind"] in ("method", "nested_function") else s["name"],
                    kind=s["kind"],
                    docstring=s["docstring"],
                    start_line=int(s["start_line"]),
                    end_line=int(s["end_line"]),
                    source="",
                    source_sha256=s.get("source_sha256", ""),
                    abs_path=abs_p,
                )
                for s in existing_syms.get(rel_p, [])
            ]
            return SourceFileRecord(
                rel_path=rel_p,
                size_bytes=int(meta["size_bytes"]),
                extension=meta["extension"],
                content="",
                functions=list(meta["functions"]),
                classes=list(meta["classes"]),
                imports=list(meta["imports"]),
                symbols=syms,
                import_specs=specs,
                searchable_excerpt=meta.get("searchable_excerpt", ""),
                abs_path=abs_p,
            )

        for dirpath, dirs, files in os.walk(root, topdown=True, onerror=_on_walk_error, followlinks=False):
            dirs[:] = sorted(
                directory
                for directory in dirs
                if directory not in EXCLUDED_DIRS
            )
            current_dir = Path(dirpath)
            for filename in sorted(files):
                path = current_dir / filename
                if not path.is_file():
                    continue

                inventory.total_files_scanned += 1
                rel_path = str(path.relative_to(root)).replace("\\", "/")
                ext = path.suffix.lower()

                if ext in BINARY_EXTENSIONS:
                    inventory.skipped_files.append({"path": rel_path, "reason": "binary/excluded extension"})
                    continue
                if ext and ext not in SUPPORTED_SOURCE_EXTENSIONS:
                    inventory.skipped_files.append({"path": rel_path, "reason": f"unsupported extension ({ext})"})
                    continue

                try:
                    stat_res = path.stat()
                    size = stat_res.st_size
                    mtime_ns = stat_res.st_mtime_ns
                except OSError as exc:
                    inventory.skipped_files.append({"path": rel_path, "reason": f"stat error: {exc}"})
                    continue

                if size > self.max_file_bytes:
                    inventory.skipped_files.append(
                        {"path": rel_path, "reason": f"file too large ({size} bytes > {self.max_file_bytes})"}
                    )
                    continue

                seen_paths.add(rel_path)

                # Fast unchanged check: size + mtime_ns match (without reading or parsing)
                cached_meta = existing_files.get(rel_path) if (use_index and not force_rebuild) else None
                if (
                    cached_meta is not None
                    and cached_meta["size_bytes"] == size
                    and cached_meta["mtime_ns"] == mtime_ns
                ):
                    inventory.files.append(_record_from_indexed(rel_path, cached_meta, path))
                    continue

                try:
                    raw_bytes = path.read_bytes()
                except OSError as exc:
                    inventory.skipped_files.append({"path": rel_path, "reason": f"unreadable: {exc}"})
                    seen_paths.discard(rel_path)
                    continue

                if b"\x00" in raw_bytes[:2048]:
                    inventory.skipped_files.append({"path": rel_path, "reason": "binary content detected"})
                    seen_paths.discard(rel_path)
                    continue

                try:
                    content = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    try:
                        content = raw_bytes.decode("latin-1")
                    except UnicodeDecodeError:
                        inventory.skipped_files.append({"path": rel_path, "reason": "encoding error"})
                        seen_paths.discard(rel_path)
                        continue

                content_hash = sha256_bytes(raw_bytes)
                if (
                    cached_meta is not None
                    and cached_meta["content_sha256"] == content_hash
                ):
                    # Timestamp/size metadata changed, but file content is identical -> skip AST re-parsing
                    metadata_updates.append((rel_path, size, mtime_ns))
                    rec = _record_from_indexed(rel_path, cached_meta, path)
                    rec.content = content
                    rec.size_bytes = size
                    inventory.files.append(rec)
                    continue

                if ext == ".py":
                    funcs, clss, imps, imp_specs = _analyze_python_source_detailed(content)
                    syms = _extract_python_symbols(rel_path, content)
                    for s in syms:
                        s.abs_path = path
                        s.source_sha256 = sha256_text(s.source)
                else:
                    funcs, clss, imps = _analyze_generic_source(content)
                    imp_specs = []
                    syms = []

                excerpt = content[:4000]
                inventory.files.append(
                    SourceFileRecord(
                        rel_path=rel_path,
                        size_bytes=size,
                        extension=ext,
                        content=content,
                        functions=funcs,
                        classes=clss,
                        imports=imps,
                        symbols=syms,
                        import_specs=imp_specs,
                        searchable_excerpt=excerpt,
                        abs_path=path,
                    )
                )

                if use_index:
                    upserts.append(
                        {
                            "rel_path": rel_path,
                            "extension": ext,
                            "size_bytes": size,
                            "mtime_ns": mtime_ns,
                            "content_sha256": content_hash,
                            "functions": funcs,
                            "classes": clss,
                            "imports": imps,
                            "import_specs": [
                                {
                                    "module": sp.module,
                                    "names": list(sp.names),
                                    "level": sp.level,
                                    "is_from": sp.is_from,
                                }
                                for sp in imp_specs
                            ],
                            "searchable_excerpt": excerpt,
                            "symbols": [
                                {
                                    "name": s.name.split(".", 1)[1]
                                    if s.kind in ("method", "nested_function") and "." in s.name
                                    else s.name,
                                    "qualified_name": s.name,
                                    "kind": s.kind,
                                    "parent_class": s.name.split(".", 1)[0]
                                    if s.kind == "method" and "." in s.name
                                    else None,
                                    "docstring": s.docstring,
                                    "start_line": s.start_line,
                                    "end_line": s.end_line,
                                    "source_sha256": s.source_sha256 or sha256_text(s.source),
                                }
                                for s in syms
                            ],
                        }
                    )

        if index is not None:
            deleted_paths = [p for p in existing_files if p not in seen_paths]
            if upserts or metadata_updates or deleted_paths or force_rebuild:
                index.apply_incremental_changes(
                    upserts=upserts,
                    metadata_updates=metadata_updates,
                    deleted_paths=deleted_paths,
                    force_rebuild=force_rebuild,
                )

        return inventory


class SemanticFileDiscovery:
    """Hybrid discovery combining path, symbol, keyword, embedding similarity, and import graph."""

    def __init__(self, embedding_provider: EmbeddingProvider | None = None):
        self.embedding_provider = embedding_provider or get_default_embedding_provider()
        self.inspector = RepositoryInspector()

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256((text or "").encode("utf-8")).hexdigest()

    def _compute_texts_with_cache(self, query: str, doc_texts: list[str]) -> tuple[list[float], list[list[float]]]:
        if not doc_texts:
            q_vec = self.embedding_provider.embed_texts([query])[0]
            return q_vec, []
        if not self.embedding_provider.supports_incremental_cache:
            all_vecs = self.embedding_provider.embed_texts([query] + doc_texts)
            return all_vecs[0], all_vecs[1:]

        provider_key = self.embedding_provider.provider_name
        doc_hashes = [self._text_hash(t) for t in doc_texts]
        cached_vecs: dict[int, list[float]] = {}
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        with _EMBEDDING_CACHE_LOCK:
            for idx, h in enumerate(doc_hashes):
                key = (provider_key, h)
                vec = _FILE_EMBEDDING_CACHE.get(key)
                if vec is not None:
                    _FILE_EMBEDDING_CACHE.move_to_end(key)
                    cached_vecs[idx] = vec
                else:
                    missing_indices.append(idx)
                    missing_texts.append(doc_texts[idx])

        # Batch-embed query + only uncached texts in a single call
        batch = [query] + missing_texts
        batch_vecs = self.embedding_provider.embed_texts(batch)

        # If provider fell back to TF-IDF during embed_texts, recompute full batch with fallback
        if not self.embedding_provider.supports_incremental_cache:
            all_vecs = self.embedding_provider.embed_texts([query] + doc_texts)
            return all_vecs[0], all_vecs[1:]

        query_vec = batch_vecs[0]
        new_file_vecs = batch_vecs[1:]

        with _EMBEDDING_CACHE_LOCK:
            for offset, idx in enumerate(missing_indices):
                vec = new_file_vecs[offset]
                cached_vecs[idx] = vec
                key = (provider_key, doc_hashes[idx])
                _FILE_EMBEDDING_CACHE[key] = vec
                _FILE_EMBEDDING_CACHE.move_to_end(key)
                while len(_FILE_EMBEDDING_CACHE) > _MAX_EMBEDDING_CACHE_SIZE:
                    _FILE_EMBEDDING_CACHE.popitem(last=False)

        return query_vec, [cached_vecs[i] for i in range(len(doc_texts))]

    def _compute_embeddings_with_cache(self, query: str, files: list[SourceFileRecord]) -> tuple[list[float], list[list[float]]]:
        return self._compute_texts_with_cache(query, [f.searchable_text() for f in files])

    def _rank_and_retrieve_symbols(
        self,
        feature_query: str,
        query_tokens: set[str],
        files: list[SourceFileRecord],
        relevant_file_paths: set[str],
        max_symbols: int = 5,
        max_symbol_chars: int = 2400,
        max_single_symbol_chars: int = 1400,
        max_candidate_symbols: int = 120,
    ) -> list[dict]:
        relevant_syms: list[SymbolRecord] = []
        other_syms: list[SymbolRecord] = []
        for rec in files:
            if rec.rel_path in relevant_file_paths:
                relevant_syms.extend(rec.symbols)
            else:
                other_syms.extend(rec.symbols)

        if not relevant_syms and not other_syms:
            return []

        if len(relevant_syms) + len(other_syms) <= max_candidate_symbols:
            candidate_symbols = relevant_syms + other_syms
        else:
            remaining_slots = max(20, max_candidate_symbols - len(relevant_syms))
            scored_other = []
            for sym in other_syms:
                lex_tokens = set(_tokenize(sym.name)) | set(_tokenize(sym.docstring))
                overlap = len(query_tokens & lex_tokens)
                if overlap > 0:
                    scored_other.append((overlap, sym))
            scored_other.sort(key=lambda item: item[0], reverse=True)
            candidate_symbols = relevant_syms + [sym for _, sym in scored_other[:remaining_slots]]

        sym_texts = [s.searchable_text() for s in candidate_symbols]
        query_vec, sym_vecs = self._compute_texts_with_cache(feature_query, sym_texts)

        scored_syms = []
        for idx, sym in enumerate(candidate_symbols):
            name_tokens = set(_tokenize(sym.name))
            doc_tokens = set(_tokenize(sym.docstring))
            sym_src = sym.get_source()
            src_tokens = set(_tokenize(sym_src[:2000]))

            name_overlap = len(query_tokens & name_tokens) / max(1, len(query_tokens))
            doc_overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens))
            kw_overlap = len(query_tokens & src_tokens) / max(1, len(query_tokens))
            sem_sim = max(0.0, _cosine_similarity(query_vec, sym_vecs[idx]))
            file_boost = 0.06 if sym.file_path in relevant_file_paths else 0.0
            # Prefer specific functions/methods over whole-class wrappers when scores tie
            granularity_boost = 0.03 if sym.kind in ("function", "method") else 0.0

            score = (
                0.35 * name_overlap
                + 0.25 * doc_overlap
                + 0.15 * kw_overlap
                + 0.25 * sem_sim
                + file_boost
                + granularity_boost
            )
            scored_syms.append((score, sym))

        scored_syms.sort(key=lambda item: item[0], reverse=True)

        retrieved = []
        remaining_chars = max_symbol_chars
        for score, sym in scored_syms:
            if len(retrieved) >= max_symbols:
                break
            if score < 0.14 and retrieved:
                continue
            if score < 0.10 and not retrieved:
                break

            src = sym.get_source()
            if len(src) <= max_single_symbol_chars and len(src) <= remaining_chars:
                is_complete = True
                included_src = src
                remaining_chars -= len(src)
            else:
                is_complete = False
                cap = min(350, max(120, remaining_chars))
                included_src = src[:cap] + "\n# ... [oversized symbol truncated; incomplete]"
                remaining_chars = max(0, remaining_chars - len(included_src))

            retrieved.append(
                {
                    "file_path": sym.file_path,
                    "name": sym.name,
                    "kind": sym.kind,
                    "start_line": sym.start_line,
                    "end_line": sym.end_line,
                    "score": round(score, 3),
                    "is_complete": is_complete,
                    "docstring": sym.docstring[:200] if sym.docstring else "",
                    "source": included_src,
                }
            )
        return retrieved

    def discover(
        self,
        workspace_path: str | Path,
        feature_query: str,
        max_files: int = 5,
        max_total_code_chars: int = 2400,
        max_dependency_depth: int = 2,
    ) -> dict:
        inventory = self.inspector.inspect(workspace_path)
        if not inventory.files:
            return {
                "workspace_path": inventory.workspace_path,
                "total_files_scanned": inventory.total_files_scanned,
                "analyzed_files_count": 0,
                "skipped_files": inventory.skipped_files,
                "embedding_provider": self.embedding_provider.provider_name,
                "strategy": "create_new",
                "strategy_reason": "Workspace contains no existing source files.",
                "relevant_files": [],
                "relevant_symbols": [],
                "symbol_index": [],
                "dependencies": {
                    "edges": {},
                    "reverse_edges": {},
                    "circular_imports": [],
                    "unresolved_imports": {},
                },
                "code_snippets": {},
            }

        query_tokens = set(_tokenize(feature_query))
        query_vec, file_vecs = self._compute_embeddings_with_cache(feature_query, inventory.files)

        scored = []
        for idx, rec in enumerate(inventory.files):
            path_tokens = set(_tokenize(rec.rel_path))
            symbol_tokens = set(_tokenize(" ".join(rec.functions + rec.classes)))
            content_tokens = set(_tokenize(rec.searchable_excerpt or rec.get_content()[:4000]))

            path_overlap = len(query_tokens & path_tokens) / max(1, len(query_tokens))
            symbol_overlap = len(query_tokens & symbol_tokens) / max(1, len(query_tokens))
            keyword_overlap = len(query_tokens & content_tokens) / max(1, len(query_tokens))
            semantic_sim = max(0.0, _cosine_similarity(query_vec, file_vecs[idx]))

            score = (
                0.32 * path_overlap
                + 0.28 * symbol_overlap
                + 0.18 * keyword_overlap
                + 0.22 * semantic_sim
            )

            reasons = []
            matched_path = sorted(query_tokens & path_tokens)
            matched_syms = sorted(query_tokens & symbol_tokens)
            matched_kw = sorted((query_tokens & content_tokens) - set(matched_path) - set(matched_syms))
            if matched_path:
                reasons.append(f"filename/path matches ({', '.join(matched_path[:4])})")
            if matched_syms:
                reasons.append(f"symbol matches ({', '.join(matched_syms[:4])})")
            if matched_kw:
                reasons.append(f"keyword matches ({', '.join(matched_kw[:4])})")
            if semantic_sim >= 0.15:
                reasons.append(f"semantic similarity ({semantic_sim:.2f})")

            scored.append((score, rec, reasons, semantic_sim))

        scored.sort(key=lambda item: item[0], reverse=True)

        dep_graph = build_module_dependency_graph(inventory.files)
        score_by_path = {rec.rel_path: (score, rec, reasons) for score, rec, reasons, _sim in scored}

        top_score = scored[0][0] if scored else 0.0
        selected_records = []
        selected_paths = set()
        dep_depth_map: dict[str, int] = {}
        dep_reason_map: dict[str, list[str]] = {}

        for score, rec, reasons, _sim in scored:
            if len(selected_records) >= max_files:
                break
            if score >= 0.14 or (not selected_records and score >= 0.10):
                selected_records.append((score, rec, reasons or ["highest overall relevance"]))
                selected_paths.add(rec.rel_path)
                dep_depth_map[rec.rel_path] = 0
                dep_reason_map[rec.rel_path] = []

        # Bounded forward & reverse dependency traversal from all directly relevant files
        if selected_records and len(selected_records) < max_files:
            seed_list = [r[1].rel_path for r in selected_records]
            related = dep_graph.traverse_related(
                seed_paths=seed_list,
                max_depth=max_dependency_depth,
                limit=max_files - len(selected_records),
            )
            for rel_path, depth, dep_reason in related:
                if rel_path in selected_paths or rel_path not in score_by_path:
                    continue
                score, rec, reasons = score_by_path[rel_path]
                selected_records.append((score, rec, reasons + [dep_reason]))
                selected_paths.add(rel_path)
                dep_depth_map[rel_path] = depth
                dep_reason_map[rel_path] = [dep_reason]

        strategy = "modify_existing" if (selected_records and top_score >= 0.16) else "create_new"
        if strategy == "modify_existing":
            top_names = ", ".join(r[1].rel_path for r in selected_records[:3])
            strategy_reason = (
                f"Existing modules ({top_names}) align with the requested feature; "
                "prefer modifying or extending them instead of creating duplicate files."
            )
        else:
            strategy_reason = (
                "No existing source file strongly matches the requested feature; "
                "creating a dedicated module is appropriate."
            )

        relevant_files = []
        code_snippets = {}
        remaining_chars = max_total_code_chars
        for score, rec, reasons in selected_records:
            is_complete = False
            if remaining_chars > 120:
                rec_content = rec.get_content()
                per_file_cap = min(remaining_chars, max(450, max_total_code_chars // max(1, len(selected_records))))
                snippet = rec_content[:per_file_cap]
                is_complete = len(rec_content) <= per_file_cap
                if not is_complete:
                    snippet += "\n# ... [truncated for token budget]"
                code_snippets[rec.rel_path] = snippet
                remaining_chars -= len(snippet)

            relevant_files.append(
                {
                    "path": rec.rel_path,
                    "score": round(score, 3),
                    "reasons": reasons,
                    "is_complete": is_complete,
                    "functions": rec.functions[:20],
                    "classes": rec.classes[:10],
                    "imports": rec.imports[:15],
                    "internal_dependencies": dep_graph.get_forward(rec.rel_path),
                    "reverse_dependents": dep_graph.get_reverse(rec.rel_path),
                    "dependency_depth": dep_depth_map.get(rec.rel_path, 0),
                    "dependency_reasons": dep_reason_map.get(rec.rel_path, []),
                }
            )

        relevant_symbols = self._rank_and_retrieve_symbols(
            feature_query=feature_query,
            query_tokens=query_tokens,
            files=inventory.files,
            relevant_file_paths=selected_paths,
        )
        symbol_index = [
            {
                "name": sym.name.split(".", 1)[1] if sym.kind in ("method", "nested_function") and "." in sym.name else sym.name,
                "qualified_name": sym.name,
                "kind": sym.kind,
                "file_path": sym.file_path,
                "parent_class": sym.name.split(".", 1)[0] if sym.kind == "method" and "." in sym.name else None,
                "start_line": sym.start_line,
                "end_line": sym.end_line,
                "source": sym.source,
            }
            for rec in inventory.files
            for sym in rec.symbols
        ]

        dependencies_summary = {
            "edges": {
                p: dep_graph.get_forward(p)
                for p in selected_paths
                if dep_graph.get_forward(p)
            },
            "reverse_edges": {
                p: dep_graph.get_reverse(p)
                for p in selected_paths
                if dep_graph.get_reverse(p)
            },
            "circular_imports": dep_graph.circular_imports,
            "unresolved_imports": {
                p: dep_graph.unresolved_imports[p]
                for p in selected_paths
                if p in dep_graph.unresolved_imports
            },
        }

        return {
            "workspace_path": inventory.workspace_path,
            "total_files_scanned": inventory.total_files_scanned,
            "analyzed_files_count": len(inventory.files),
            "skipped_files": inventory.skipped_files,
            "embedding_provider": self.embedding_provider.provider_name,
            "strategy": strategy,
            "strategy_reason": strategy_reason,
            "relevant_files": relevant_files,
            "relevant_symbols": relevant_symbols,
            "symbol_index": symbol_index,
            "dependencies": dependencies_summary,
            "code_snippets": code_snippets,
        }


def discover_relevant_files(
    workspace_path: str | Path,
    feature_query: str,
    max_files: int = 5,
    max_dependency_depth: int = 2,
) -> dict:
    """Convenience entry point for repository inspection and semantic file discovery."""
    return SemanticFileDiscovery().discover(
        workspace_path=workspace_path,
        feature_query=feature_query,
        max_files=max_files,
        max_dependency_depth=max_dependency_depth,
    )
