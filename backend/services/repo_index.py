from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

SCHEMA_VERSION = "2"
INDEX_DIR_NAME = ".devfactory"
INDEX_DB_NAME = "repo_index.db"

_WS_LOCKS_GUARD = threading.Lock()
_WS_LOCKS: dict[str, threading.Lock] = {}


def get_workspace_index_lock(workspace_path: str | Path) -> threading.Lock:
    canonical = str(Path(workspace_path).resolve())
    with _WS_LOCKS_GUARD:
        if canonical not in _WS_LOCKS:
            _WS_LOCKS[canonical] = threading.Lock()
        return _WS_LOCKS[canonical]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


class PersistentRepoIndex:
    """
    Per-workspace SQLite incremental repository index stored at `<workspace>/.devfactory/repo_index.db`.

    Stores file metadata, content hashes, AST-extracted symbols (without duplicating full source
    bodies), and import specifications. Repository source files remain the single source of truth;
    corrupted or incompatible databases are safely discarded and rebuilt.
    """

    def __init__(self, workspace_path: str | Path):
        self.workspace_root = Path(workspace_path).resolve()
        self.canonical_workspace = str(self.workspace_root)
        self.db_path = self.workspace_root / INDEX_DIR_NAME / INDEX_DB_NAME
        self._lock = get_workspace_index_lock(self.workspace_root)

    @contextmanager
    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            conn.close()

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS files (
                rel_path TEXT PRIMARY KEY,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,
                functions_json TEXT NOT NULL,
                classes_json TEXT NOT NULL,
                imports_json TEXT NOT NULL,
                import_specs_json TEXT NOT NULL,
                searchable_excerpt TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS symbols (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL REFERENCES files(rel_path) ON DELETE CASCADE,
                name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                parent_class TEXT,
                docstring TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                source_sha256 TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_path);

            CREATE TABLE IF NOT EXISTS kg_nodes (
                id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                file_path TEXT,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_kg_nodes_type ON kg_nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_kg_nodes_file ON kg_nodes(file_path);

            CREATE TABLE IF NOT EXISTS kg_edges (
                source_id TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
                target_id TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
                relation TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (source_id, target_id, relation)
            );
            CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_id, relation);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_id, relation);
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('workspace_path', ?)",
            (self.canonical_workspace,),
        )

    def _reset_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass

    def _ensure_valid_db(self) -> None:
        needs_reset = False
        if self.db_path.exists():
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT value FROM index_meta WHERE key = 'schema_version'"
                    ).fetchone()
                    ws_row = conn.execute(
                        "SELECT value FROM index_meta WHERE key = 'workspace_path'"
                    ).fetchone()
                    if row is None or row["value"] != SCHEMA_VERSION:
                        needs_reset = True
                    elif ws_row is None or ws_row["value"] != self.canonical_workspace:
                        needs_reset = True
            except sqlite3.DatabaseError:
                needs_reset = True

        if needs_reset:
            self._reset_db_files()

        try:
            with self._connect() as conn:
                with conn:
                    self._create_schema(conn)
        except sqlite3.DatabaseError:
            self._reset_db_files()
            with self._connect() as conn:
                with conn:
                    self._create_schema(conn)

    def load_snapshot(self) -> tuple[dict[str, dict], dict[str, list[dict]]]:
        """
        Load indexed file metadata and symbols keyed by `rel_path`.
        Recovers automatically from corrupted or incompatible databases.
        """
        with self._lock:
            self._ensure_valid_db()
            try:
                with self._connect() as conn:
                    file_rows = conn.execute("SELECT * FROM files").fetchall()
                    sym_rows = conn.execute(
                        "SELECT * FROM symbols ORDER BY file_path, start_line, id"
                    ).fetchall()
            except sqlite3.DatabaseError:
                self._reset_db_files()
                with self._connect() as conn:
                    with conn:
                        self._create_schema(conn)
                return {}, {}

            files_map: dict[str, dict] = {}
            for r in file_rows:
                files_map[r["rel_path"]] = {
                    "rel_path": r["rel_path"],
                    "extension": r["extension"],
                    "size_bytes": int(r["size_bytes"]),
                    "mtime_ns": int(r["mtime_ns"]),
                    "content_sha256": r["content_sha256"],
                    "functions": json.loads(r["functions_json"]),
                    "classes": json.loads(r["classes_json"]),
                    "imports": json.loads(r["imports_json"]),
                    "import_specs": json.loads(r["import_specs_json"]),
                    "searchable_excerpt": r["searchable_excerpt"],
                }

            syms_map: dict[str, list[dict]] = {}
            for s in sym_rows:
                syms_map.setdefault(s["file_path"], []).append(
                    {
                        "file_path": s["file_path"],
                        "name": s["name"],
                        "qualified_name": s["qualified_name"],
                        "kind": s["kind"],
                        "parent_class": s["parent_class"],
                        "docstring": s["docstring"],
                        "start_line": int(s["start_line"]),
                        "end_line": int(s["end_line"]),
                        "source_sha256": s["source_sha256"],
                    }
                )
            return files_map, syms_map

    def apply_incremental_changes(
        self,
        *,
        upserts: list[dict],
        metadata_updates: list[tuple[str, int, int]],
        deleted_paths: list[str],
        force_rebuild: bool = False,
    ) -> None:
        """Atomically persist all incremental additions, modifications, metadata refreshes, and deletions."""
        with self._lock:
            self._ensure_valid_db()
            with self._connect() as conn:
                with conn:
                    if force_rebuild:
                        conn.execute("DELETE FROM files")

                    for rel_path in deleted_paths:
                        conn.execute("DELETE FROM files WHERE rel_path = ?", (rel_path,))

                    for rel_path, size_bytes, mtime_ns in metadata_updates:
                        conn.execute(
                            "UPDATE files SET size_bytes = ?, mtime_ns = ? WHERE rel_path = ?",
                            (int(size_bytes), int(mtime_ns), rel_path),
                        )

                    for item in upserts:
                        rel_path = item["rel_path"]
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO files (
                                rel_path, extension, size_bytes, mtime_ns, content_sha256,
                                functions_json, classes_json, imports_json, import_specs_json,
                                searchable_excerpt
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                rel_path,
                                item["extension"],
                                int(item["size_bytes"]),
                                int(item["mtime_ns"]),
                                item["content_sha256"],
                                json.dumps(item["functions"]),
                                json.dumps(item["classes"]),
                                json.dumps(item["imports"]),
                                json.dumps(item["import_specs"]),
                                item["searchable_excerpt"],
                            ),
                        )
                        conn.execute("DELETE FROM symbols WHERE file_path = ?", (rel_path,))
                        for sym in item["symbols"]:
                            conn.execute(
                                """
                                INSERT INTO symbols (
                                    file_path, name, qualified_name, kind, parent_class,
                                    docstring, start_line, end_line, source_sha256
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    rel_path,
                                    sym["name"],
                                    sym["qualified_name"],
                                    sym["kind"],
                                    sym.get("parent_class"),
                                    sym["docstring"],
                                    int(sym["start_line"]),
                                    int(sym["end_line"]),
                                    sym["source_sha256"],
                                ),
                            )

                    conn.execute(
                        "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('last_indexed_at', ?)",
                        (_utc_now_iso(),),
                    )

                    from backend.services.knowledge_graph import sync_code_graph_in_conn

                    sync_code_graph_in_conn(
                        conn,
                        upserts=upserts,
                        deleted_paths=deleted_paths,
                        force_rebuild=force_rebuild,
                    )
