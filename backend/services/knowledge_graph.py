from collections import deque
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any

from backend.services.dependency_graph import ImportSpec, build_module_dependency_graph
from backend.services.repo_index import PersistentRepoIndex, _utc_now_iso

CODE_NODE_TYPES = ("file", "module", "class", "function", "method")
SDLC_NODE_TYPES = (
    "agent",
    "requirement",
    "design_decision",
    "test_case",
    "test_result",
    "bug",
    "debug_finding",
    "documentation",
)
_CODE_TYPES_SQL = "('file', 'module', 'class', 'function', 'method')"


def file_node_id(rel_path: str) -> str:
    return f"file:{rel_path}"


def module_node_id(rel_path: str) -> str:
    return f"module:{rel_path}"


def symbol_node_id(rel_path: str, qualified_name: str) -> str:
    return f"symbol:{rel_path}::{qualified_name}"


def agent_node_id(agent_name: str) -> str:
    return f"agent:{agent_name}"


def sdlc_node_id(node_type: str, session_key: str, suffix: str = "") -> str:
    if suffix:
        return f"{node_type}:{session_key}:{suffix}"
    return f"{node_type}:{session_key}"


def _compact_summary(text: str | None, max_len: int = 220) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


def _row_to_node(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "node_type": row["node_type"],
        "label": row["label"],
        "file_path": row["file_path"],
        "metadata": json.loads(row["metadata_json"]),
        "updated_at": row["updated_at"],
    }


def _row_to_edge(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "source_id": row["source_id"],
        "target_id": row["target_id"],
        "relation": row["relation"],
        "weight": float(row["weight"]),
        "metadata": json.loads(row["metadata_json"]),
        "updated_at": row["updated_at"],
    }


def _upsert_node_conn(
    conn: sqlite3.Connection,
    *,
    node_id: str,
    node_type: str,
    label: str,
    file_path: str | None = None,
    metadata: dict[str, Any] | None = None,
    now: str | None = None,
) -> None:
    ts = now or _utc_now_iso()
    conn.execute(
        """
        INSERT INTO kg_nodes (id, node_type, label, file_path, metadata_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            node_type = excluded.node_type,
            label = excluded.label,
            file_path = excluded.file_path,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (node_id, node_type, label, file_path, json.dumps(metadata or {}), ts),
    )


def _upsert_edge_conn(
    conn: sqlite3.Connection,
    *,
    source_id: str,
    target_id: str,
    relation: str,
    weight: float = 1.0,
    metadata: dict[str, Any] | None = None,
    now: str | None = None,
) -> None:
    ts = now or _utc_now_iso()
    conn.execute(
        """
        INSERT INTO kg_edges (source_id, target_id, relation, weight, metadata_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
            weight = excluded.weight,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """,
        (source_id, target_id, relation, float(weight), json.dumps(metadata or {}), ts),
    )


def sync_code_graph_in_conn(
    conn: sqlite3.Connection,
    *,
    upserts: list[dict[str, Any]],
    deleted_paths: list[str],
    force_rebuild: bool = False,
) -> None:
    """
    Incrementally synchronize code nodes (`file`, `module`, `class`, `function`, `method`)
    and code edges (`CONTAINS`, `DEPENDS_ON`) inside an open SQLite transaction, while
    preserving any non-code SDLC nodes and their relationships.
    """
    now = _utc_now_iso()

    if force_rebuild:
        conn.execute(f"DELETE FROM kg_nodes WHERE node_type IN {_CODE_TYPES_SQL}")

    # 1. Remove code nodes for deleted files (never touching non-code SDLC nodes)
    for rel_path in deleted_paths:
        conn.execute(
            f"DELETE FROM kg_nodes WHERE file_path = ? AND node_type IN {_CODE_TYPES_SQL}",
            (rel_path,),
        )

    # 2. Upsert file, module, and symbol nodes + CONTAINS edges for changed/added files
    for item in upserts:
        rel_path = item["rel_path"]
        ext = item["extension"]
        f_id = file_node_id(rel_path)

        _upsert_node_conn(
            conn,
            node_id=f_id,
            node_type="file",
            label=Path(rel_path).name,
            file_path=rel_path,
            metadata={
                "extension": ext,
                "size_bytes": int(item["size_bytes"]),
                "content_sha256": item["content_sha256"],
            },
            now=now,
        )

        # Remove stale CONTAINS edges originating from this file/module/classes before re-syncing
        conn.execute(
            """
            DELETE FROM kg_edges
            WHERE relation = 'CONTAINS'
              AND source_id IN (
                  SELECT id FROM kg_nodes WHERE file_path = ? AND node_type IN ('file', 'module', 'class')
              )
            """,
            (rel_path,),
        )

        expected_symbol_ids: set[str] = set()
        if ext == ".py":
            m_id = module_node_id(rel_path)
            _upsert_node_conn(
                conn,
                node_id=m_id,
                node_type="module",
                label=Path(rel_path).with_suffix("").as_posix().replace("/", "."),
                file_path=rel_path,
                metadata={"imports": item.get("imports", [])},
                now=now,
            )
            _upsert_edge_conn(conn, source_id=f_id, target_id=m_id, relation="CONTAINS", now=now)

            for sym in item.get("symbols", []):
                kind = sym["kind"]
                if kind not in ("class", "function", "method"):
                    continue
                qname = sym["qualified_name"]
                s_id = symbol_node_id(rel_path, qname)
                expected_symbol_ids.add(s_id)
                _upsert_node_conn(
                    conn,
                    node_id=s_id,
                    node_type=kind,
                    label=sym["name"],
                    file_path=rel_path,
                    metadata={
                        "qualified_name": qname,
                        "parent_class": sym.get("parent_class"),
                        "start_line": int(sym["start_line"]),
                        "end_line": int(sym["end_line"]),
                        "docstring": (sym.get("docstring") or "")[:200],
                        "source_sha256": sym.get("source_sha256", ""),
                    },
                    now=now,
                )
                if kind == "method" and sym.get("parent_class"):
                    parent_id = symbol_node_id(rel_path, sym["parent_class"])
                    _upsert_edge_conn(conn, source_id=parent_id, target_id=s_id, relation="CONTAINS", now=now)
                else:
                    _upsert_edge_conn(conn, source_id=f_id, target_id=s_id, relation="CONTAINS", now=now)

        # Prune removed symbols from this modified file without deleting the file node itself
        existing_sym_rows = conn.execute(
            "SELECT id FROM kg_nodes WHERE file_path = ? AND node_type IN ('class', 'function', 'method')",
            (rel_path,),
        ).fetchall()
        for row in existing_sym_rows:
            if row["id"] not in expected_symbol_ids:
                conn.execute("DELETE FROM kg_nodes WHERE id = ?", (row["id"],))

    # 3. Refresh DEPENDS_ON edges from indexed import_specs when structure/files changed
    if upserts or deleted_paths or force_rebuild:
        _refresh_dependency_edges_conn(conn, now=now)


def _refresh_dependency_edges_conn(conn: sqlite3.Connection, *, now: str) -> None:
    """Recompute internal DEPENDS_ON edges using indexed import_specs (zero file re-reads)."""
    py_rows = conn.execute(
        "SELECT rel_path, import_specs_json FROM files WHERE extension = '.py'"
    ).fetchall()

    light_records = []
    for r in py_rows:
        specs = [
            ImportSpec(
                module=sp.get("module"),
                names=tuple(sp.get("names") or ()),
                level=int(sp.get("level") or 0),
                is_from=bool(sp.get("is_from")),
            )
            for sp in json.loads(r["import_specs_json"])
        ]
        light_records.append(SimpleNamespace(rel_path=r["rel_path"], import_specs=specs))

    dep_graph = build_module_dependency_graph(light_records)

    desired_edges: set[tuple[str, str]] = set()
    for src_path, targets in dep_graph.forward.items():
        src_mod = module_node_id(src_path)
        for dst_path in targets:
            desired_edges.add((src_mod, module_node_id(dst_path)))

    # Update unresolved_imports metadata on module nodes
    for src_path in dep_graph.nodes:
        m_id = module_node_id(src_path)
        row = conn.execute("SELECT metadata_json FROM kg_nodes WHERE id = ?", (m_id,)).fetchone()
        if row is not None:
            meta = json.loads(row["metadata_json"])
            unres = dep_graph.unresolved_imports.get(src_path, [])
            if meta.get("unresolved_imports") != unres:
                meta["unresolved_imports"] = unres
                conn.execute(
                    "UPDATE kg_nodes SET metadata_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(meta), now, m_id),
                )

    existing_rows = conn.execute(
        "SELECT source_id, target_id FROM kg_edges WHERE relation = 'DEPENDS_ON'"
    ).fetchall()
    existing_edges = {(r["source_id"], r["target_id"]) for r in existing_rows}

    for src_id, dst_id in existing_edges - desired_edges:
        conn.execute(
            "DELETE FROM kg_edges WHERE source_id = ? AND target_id = ? AND relation = 'DEPENDS_ON'",
            (src_id, dst_id),
        )

    for src_id, dst_id in desired_edges - existing_edges:
        _upsert_edge_conn(conn, source_id=src_id, target_id=dst_id, relation="DEPENDS_ON", now=now)


class KnowledgeGraph:
    """Workspace-scoped SQLite Knowledge Graph backed by `<workspace>/.devfactory/repo_index.db`."""

    def __init__(self, workspace_path: str | Path):
        self.index = PersistentRepoIndex(workspace_path)

    def upsert_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        file_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                with conn:
                    _upsert_node_conn(
                        conn,
                        node_id=node_id,
                        node_type=node_type,
                        label=label,
                        file_path=file_path,
                        metadata=metadata,
                    )

    def upsert_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                with conn:
                    _upsert_edge_conn(
                        conn,
                        source_id=source_id,
                        target_id=target_id,
                        relation=relation,
                        weight=weight,
                        metadata=metadata,
                    )

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                row = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (node_id,)).fetchone()
                return _row_to_node(row) if row is not None else None

    def get_nodes_by_type(self, node_type: str, limit: int = 100) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 500))
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM kg_nodes WHERE node_type = ? ORDER BY id LIMIT ?",
                    (node_type, capped),
                ).fetchall()
                return [_row_to_node(r) for r in rows]

    def get_outgoing(
        self,
        node_id: str,
        relation: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 500))
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                if relation:
                    rows = conn.execute(
                        "SELECT * FROM kg_edges WHERE source_id = ? AND relation = ? ORDER BY target_id LIMIT ?",
                        (node_id, relation, capped),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM kg_edges WHERE source_id = ? ORDER BY relation, target_id LIMIT ?",
                        (node_id, capped),
                    ).fetchall()
                return [_row_to_edge(r) for r in rows]

    def get_incoming(
        self,
        node_id: str,
        relation: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 500))
        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                if relation:
                    rows = conn.execute(
                        "SELECT * FROM kg_edges WHERE target_id = ? AND relation = ? ORDER BY source_id LIMIT ?",
                        (node_id, relation, capped),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM kg_edges WHERE target_id = ? ORDER BY relation, source_id LIMIT ?",
                        (node_id, capped),
                    ).fetchall()
                return [_row_to_edge(r) for r in rows]

    def traverse(
        self,
        start_node_id: str,
        *,
        max_depth: int = 2,
        max_nodes: int = 40,
        max_edges: int = 80,
        direction: str = "both",
        relations: list[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        """Bounded BFS traversal from `start_node_id` returning compact nodes and edges."""
        rel_filter = set(relations) if relations else None
        depth_cap = max(0, min(int(max_depth), 5))
        node_cap = max(1, min(int(max_nodes), 200))
        edge_cap = max(1, min(int(max_edges), 400))

        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                root_row = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (start_node_id,)).fetchone()
                if root_row is None:
                    return {"root": start_node_id, "nodes": [], "edges": [], "truncated": False}

                nodes_by_id: dict[str, dict[str, Any]] = {start_node_id: _row_to_node(root_row)}
                edges_seen: set[tuple[str, str, str]] = set()
                edges_out: list[dict[str, Any]] = []
                truncated = False

                queue: deque[tuple[str, int]] = deque([(start_node_id, 0)])
                while queue:
                    curr_id, depth = queue.popleft()
                    if depth >= depth_cap:
                        continue

                    candidate_edges: list[sqlite3.Row] = []
                    if direction in ("out", "both"):
                        candidate_edges.extend(
                            conn.execute(
                                "SELECT * FROM kg_edges WHERE source_id = ? ORDER BY relation, target_id LIMIT ?",
                                (curr_id, edge_cap + 1),
                            ).fetchall()
                        )
                    if direction in ("in", "both"):
                        candidate_edges.extend(
                            conn.execute(
                                "SELECT * FROM kg_edges WHERE target_id = ? ORDER BY relation, source_id LIMIT ?",
                                (curr_id, edge_cap + 1),
                            ).fetchall()
                        )

                    for e_row in candidate_edges:
                        if rel_filter and e_row["relation"] not in rel_filter:
                            continue
                        e_key = (e_row["source_id"], e_row["target_id"], e_row["relation"])
                        if e_key in edges_seen:
                            continue
                        if len(edges_out) >= edge_cap:
                            truncated = True
                            break

                        neighbor_id = e_row["target_id"] if e_row["source_id"] == curr_id else e_row["source_id"]
                        if neighbor_id not in nodes_by_id:
                            if len(nodes_by_id) >= node_cap:
                                truncated = True
                                continue
                            n_row = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (neighbor_id,)).fetchone()
                            if n_row is None:
                                continue
                            nodes_by_id[neighbor_id] = _row_to_node(n_row)
                            queue.append((neighbor_id, depth + 1))

                        edges_seen.add(e_key)
                        edges_out.append(_row_to_edge(e_row))

                    if len(edges_out) >= edge_cap:
                        break

                return {
                    "root": start_node_id,
                    "nodes": list(nodes_by_id.values()),
                    "edges": edges_out,
                    "truncated": truncated,
                }

    def search_nodes(
        self,
        query: str = "",
        node_types: list[str] | set[str] | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Search graph nodes by ID, label, or file_path without returning source code."""
        capped = max(1, min(int(limit), 100))
        q = (query or "").strip()
        type_list = [str(t) for t in node_types] if node_types else []

        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                clauses = []
                params: list[Any] = []
                if q:
                    like = f"%{q}%"
                    clauses.append("(id LIKE ? OR label LIKE ? OR COALESCE(file_path, '') LIKE ?)")
                    params.extend([like, like, like])
                if type_list:
                    placeholders = ",".join("?" for _ in type_list)
                    clauses.append(f"node_type IN ({placeholders})")
                    params.extend(type_list)

                where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                sql = f"SELECT * FROM kg_nodes {where_sql} ORDER BY updated_at DESC, id LIMIT ?"
                params.append(capped)
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [_row_to_node(r) for r in rows]

    def query(
        self,
        *,
        node_id: str | None = None,
        query: str | None = None,
        node_types: list[str] | set[str] | None = None,
        relations: list[str] | set[str] | None = None,
        direction: str = "both",
        max_depth: int = 2,
        max_nodes: int = 25,
        max_edges: int = 50,
    ) -> dict[str, Any]:
        """Unified read-only Knowledge Graph query by starting node ID or search term."""
        type_set = set(node_types) if node_types else None
        if node_id:
            res = self.traverse(
                node_id,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_edges=max_edges,
                direction=direction,
                relations=relations,
            )
            if type_set:
                res["nodes"] = [n for n in res["nodes"] if n["id"] == node_id or n["node_type"] in type_set]
            return res

        matched = self.search_nodes(query=query or "", node_types=type_set, limit=max_nodes)
        if not matched:
            return {"root": None, "nodes": [], "edges": [], "truncated": False}

        if int(max_depth) <= 0:
            return {"root": matched[0]["id"], "nodes": matched, "edges": [], "truncated": False}

        res = self.traverse(
            matched[0]["id"],
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_edges=max_edges,
            direction=direction,
            relations=relations,
        )
        if type_set:
            res["nodes"] = [n for n in res["nodes"] if n["id"] == matched[0]["id"] or n["node_type"] in type_set]
        return res

    def build_stage_summary(
        self,
        stage_key: str,
        query: str = "",
        focus_files: list[str] | None = None,
        max_items: int = 5,
    ) -> dict[str, Any]:
        """
        Return a compact, stage-specific Knowledge Graph summary (no source code,
        summaries <= 120 chars, <= max_items nodes) or `{}` if no relevant data exists.
        """
        stage_specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
            "requirements": (("requirement", "file"), ("IMPLEMENTS", "PRODUCED_BY", "REALIZED_BY")),
            "design": (("requirement", "design_decision", "module", "file"), ("REALIZED_BY", "IMPLEMENTED_IN", "DEPENDS_ON")),
            "coding": (("requirement", "design_decision", "bug", "file", "module"), ("IMPLEMENTS", "IMPLEMENTED_IN", "FOUND_IN", "DEPENDS_ON", "CONTAINS")),
            "testing": (("test_case", "test_result", "bug", "requirement", "file"), ("TESTS", "VALIDATES", "FOUND_IN", "IMPLEMENTS")),
            "debugging": (("bug", "debug_finding", "test_result", "file"), ("FOUND_IN", "RESOLVES", "IMPLEMENTED_IN", "VALIDATES")),
            "documentation": (("requirement", "design_decision", "documentation", "file"), ("DOCUMENTS", "IMPLEMENTS", "IMPLEMENTED_IN", "REALIZED_BY")),
        }
        if stage_key not in stage_specs:
            return {}
        if not self.index.db_path.exists():
            return {}

        allowed_types, allowed_rels = stage_specs[stage_key]
        allowed_type_set = set(allowed_types)
        allowed_rel_set = set(allowed_rels)
        item_cap = max(1, min(int(max_items), 10))
        norm_focus = [f.replace("\\", "/") for f in (focus_files or []) if f]

        selected_nodes: dict[str, dict[str, Any]] = {}
        collected_edges: list[dict[str, Any]] = []
        edges_seen: set[tuple[str, str, str]] = set()

        def _add_node(node: dict[str, Any]) -> bool:
            nid = node["id"]
            if nid in selected_nodes:
                return True
            if len(selected_nodes) >= item_cap:
                return False
            selected_nodes[nid] = node
            return True

        # 1. Prioritize focus_files and their immediate stage-relevant relationships
        for rel_p in norm_focus:
            if len(selected_nodes) >= item_cap:
                break
            for root_id in (file_node_id(rel_p), module_node_id(rel_p)):
                trav = self.traverse(
                    root_id,
                    max_depth=1,
                    max_nodes=item_cap * 4,
                    max_edges=item_cap * 4,
                    direction="both",
                    relations=allowed_rel_set,
                )
                for n in trav.get("nodes", []):
                    if n["node_type"] in allowed_type_set:
                        _add_node(n)
                for e in trav.get("edges", []):
                    ek = (e["source_id"], e["target_id"], e["relation"])
                    if ek not in edges_seen and len(collected_edges) < item_cap * 2:
                        edges_seen.add(ek)
                        collected_edges.append(e)

        # 2. Fill remaining slots with stage-relevant nodes matching query (or recent stage nodes)
        if len(selected_nodes) < item_cap:
            for q_term in ([query] if query else []) + [""]:
                if len(selected_nodes) >= item_cap:
                    break
                for n in self.search_nodes(query=q_term, node_types=allowed_types, limit=item_cap * 2):
                    if not _add_node(n):
                        break

        if not selected_nodes:
            return {}

        # 3. Ensure edges among selected nodes are included (preserving actual stored direction)
        selected_ids = set(selected_nodes.keys())
        for nid in list(selected_nodes.keys()):
            if len(collected_edges) >= item_cap * 2:
                break
            for e in self.get_outgoing(nid, limit=item_cap * 2):
                if e["relation"] in allowed_rel_set and e["target_id"] in selected_ids:
                    ek = (e["source_id"], e["target_id"], e["relation"])
                    if ek not in edges_seen:
                        edges_seen.add(ek)
                        collected_edges.append(e)
                        if len(collected_edges) >= item_cap * 2:
                            break

        compact_items = []
        for n in selected_nodes.values():
            meta = n.get("metadata") or {}
            raw_sum = meta.get("summary") or meta.get("error") or n["label"]
            compact_items.append(
                {
                    "id": n["id"],
                    "type": n["node_type"],
                    "label": n["label"],
                    "file_path": n.get("file_path"),
                    "status": meta.get("status") or meta.get("last_status"),
                    "summary": _compact_summary(str(raw_sum), max_len=120),
                }
            )

        compact_edges = [
            {
                "source": e["source_id"],
                "relation": e["relation"],
                "target": e["target_id"],
            }
            for e in collected_edges[: item_cap * 2]
            if e["source_id"] in selected_ids and e["target_id"] in selected_ids
        ]

        return {
            "stage": stage_key,
            "items": compact_items,
            "relationships": compact_edges,
        }

    def record_sdlc_event(
        self,
        *,
        session_key: str,
        stage_key: str,
        agent_name: str,
        status: str,
        summary: str = "",
        affected_files: list[str] | None = None,
        test_info: dict[str, Any] | None = None,
        handoff_target_agent: str | None = None,
        handoff_target_stage: str | None = None,
        handoff_reason: str = "",
        error: str | None = None,
        event_key: str | None = None,
    ) -> None:
        """
        Transactionally record SDLC nodes and provenance/lifecycle relationships
        based on actual execution evidence.
        """
        now = _utc_now_iso()
        files = sorted({f.replace("\\", "/") for f in (affected_files or []) if f})
        short_sum = _compact_summary(summary or error or "")

        with self.index._lock:
            self.index._ensure_valid_db()
            with self.index._connect() as conn:
                with conn:
                    a_id = agent_node_id(agent_name)
                    _upsert_node_conn(
                        conn,
                        node_id=a_id,
                        node_type="agent",
                        label=agent_name,
                        metadata={"last_stage": stage_key, "last_status": status},
                        now=now,
                    )

                    req_id = sdlc_node_id("requirement", session_key)
                    des_id = sdlc_node_id("design_decision", session_key)

                    def _ensure_file_node(rel_p: str) -> str:
                        fid = file_node_id(rel_p)
                        if conn.execute("SELECT 1 FROM kg_nodes WHERE id = ?", (fid,)).fetchone() is None:
                            _upsert_node_conn(
                                conn,
                                node_id=fid,
                                node_type="file",
                                label=Path(rel_p).name,
                                file_path=rel_p,
                                metadata={"session_key": session_key},
                                now=now,
                            )
                        return fid

                    def _node_exists(nid: str) -> bool:
                        return conn.execute("SELECT 1 FROM kg_nodes WHERE id = ?", (nid,)).fetchone() is not None

                    if stage_key == "requirements":
                        _upsert_node_conn(
                            conn,
                            node_id=req_id,
                            node_type="requirement",
                            label=f"Requirements ({session_key})",
                            metadata={
                                "session_key": session_key,
                                "stage": stage_key,
                                "status": status,
                                "summary": short_sum,
                                "error": _compact_summary(error) if error else None,
                            },
                            now=now,
                        )
                        _upsert_edge_conn(conn, source_id=req_id, target_id=a_id, relation="PRODUCED_BY", now=now)

                    elif stage_key == "design":
                        _upsert_node_conn(
                            conn,
                            node_id=des_id,
                            node_type="design_decision",
                            label=f"Design ({session_key})",
                            metadata={
                                "session_key": session_key,
                                "stage": stage_key,
                                "status": status,
                                "summary": short_sum,
                                "error": _compact_summary(error) if error else None,
                            },
                            now=now,
                        )
                        _upsert_edge_conn(conn, source_id=des_id, target_id=a_id, relation="PRODUCED_BY", now=now)
                        if _node_exists(req_id):
                            _upsert_edge_conn(conn, source_id=req_id, target_id=des_id, relation="REALIZED_BY", now=now)

                    elif stage_key == "coding":
                        for rel_p in files:
                            fid = _ensure_file_node(rel_p)
                            _upsert_edge_conn(conn, source_id=fid, target_id=a_id, relation="PRODUCED_BY", now=now)
                            if _node_exists(des_id):
                                _upsert_edge_conn(conn, source_id=des_id, target_id=fid, relation="IMPLEMENTED_IN", now=now)
                            if _node_exists(req_id):
                                _upsert_edge_conn(conn, source_id=fid, target_id=req_id, relation="IMPLEMENTS", now=now)

                    elif stage_key == "testing":
                        t_passed = test_info.get("passed") if test_info else None
                        if test_info is not None and t_passed is not None:
                            t_target = test_info.get("target_path") or "suite"
                            tc_id = sdlc_node_id("test_case", session_key, t_target)
                            tr_id = sdlc_node_id("test_result", session_key, t_target)

                            _upsert_node_conn(
                                conn,
                                node_id=tc_id,
                                node_type="test_case",
                                label=f"Tests ({t_target})",
                                file_path=t_target if t_target not in ("suite", ".") else None,
                                metadata={"session_key": session_key, "target_path": t_target},
                                now=now,
                            )
                            _upsert_node_conn(
                                conn,
                                node_id=tr_id,
                                node_type="test_result",
                                label=f"Test Result ({'PASS' if t_passed is True else 'FAIL'})",
                                metadata={
                                    "session_key": session_key,
                                    "stage": stage_key,
                                    "status": status,
                                    "passed": t_passed,
                                    "summary": short_sum,
                                },
                                now=now,
                            )
                            _upsert_edge_conn(conn, source_id=tr_id, target_id=a_id, relation="PRODUCED_BY", now=now)
                            _upsert_edge_conn(conn, source_id=tr_id, target_id=tc_id, relation="VALIDATES", now=now)
                            if t_passed is True and _node_exists(req_id):
                                _upsert_edge_conn(conn, source_id=tr_id, target_id=req_id, relation="VALIDATES", now=now)

                            for rel_p in files:
                                fid = _ensure_file_node(rel_p)
                                _upsert_edge_conn(conn, source_id=tc_id, target_id=fid, relation="TESTS", now=now)

                            if t_passed is False:
                                fail_sig = hashlib.sha256(
                                    f"{event_key or ''}|{t_target}|{short_sum}".encode("utf-8")
                                ).hexdigest()[:8]
                                bug_id = sdlc_node_id("bug", session_key, f"{t_target}:{fail_sig}")
                                _upsert_node_conn(
                                    conn,
                                    node_id=bug_id,
                                    node_type="bug",
                                    label=f"Test Failure ({t_target})",
                                    file_path=t_target if t_target not in ("suite", ".") else None,
                                    metadata={
                                        "session_key": session_key,
                                        "event_key": event_key,
                                        "target_path": t_target,
                                        "status": "open",
                                        "summary": short_sum,
                                    },
                                    now=now,
                                )
                                for rel_p in files:
                                    fid = _ensure_file_node(rel_p)
                                    _upsert_edge_conn(conn, source_id=bug_id, target_id=fid, relation="FOUND_IN", now=now)

                    elif stage_key == "debugging":
                        t_passed = (test_info or {}).get("passed")
                        is_verified = t_passed is True
                        dbg_id = sdlc_node_id("debug_finding", session_key)
                        _upsert_node_conn(
                            conn,
                            node_id=dbg_id,
                            node_type="debug_finding",
                            label=f"Debug Finding ({session_key})",
                            metadata={
                                "session_key": session_key,
                                "stage": stage_key,
                                "status": status,
                                "verified": is_verified,
                                "summary": short_sum,
                                "error": _compact_summary(error) if error else None,
                            },
                            now=now,
                        )
                        _upsert_edge_conn(conn, source_id=dbg_id, target_id=a_id, relation="PRODUCED_BY", now=now)
                        for rel_p in files:
                            fid = _ensure_file_node(rel_p)
                            _upsert_edge_conn(conn, source_id=dbg_id, target_id=fid, relation="IMPLEMENTED_IN", now=now)

                        if is_verified:
                            bug_rows = conn.execute(
                                "SELECT id, metadata_json FROM kg_nodes WHERE node_type = 'bug' AND id LIKE ?",
                                (f"bug:{session_key}%",),
                            ).fetchall()
                            for b_row in bug_rows:
                                b_meta = json.loads(b_row["metadata_json"])
                                if b_meta.get("status") == "open":
                                    _upsert_edge_conn(conn, source_id=dbg_id, target_id=b_row["id"], relation="RESOLVES", now=now)
                                    b_meta["status"] = "resolved"
                                    conn.execute(
                                        "UPDATE kg_nodes SET metadata_json = ?, updated_at = ? WHERE id = ?",
                                        (json.dumps(b_meta), now, b_row["id"]),
                                    )

                    elif stage_key == "documentation":
                        doc_id = sdlc_node_id("documentation", session_key)
                        _upsert_node_conn(
                            conn,
                            node_id=doc_id,
                            node_type="documentation",
                            label=f"Documentation ({session_key})",
                            metadata={
                                "session_key": session_key,
                                "stage": stage_key,
                                "status": status,
                                "summary": short_sum,
                            },
                            now=now,
                        )
                        _upsert_edge_conn(conn, source_id=doc_id, target_id=a_id, relation="PRODUCED_BY", now=now)
                        if _node_exists(req_id):
                            _upsert_edge_conn(conn, source_id=doc_id, target_id=req_id, relation="DOCUMENTS", now=now)
                        for rel_p in files:
                            fid = _ensure_file_node(rel_p)
                            _upsert_edge_conn(conn, source_id=doc_id, target_id=fid, relation="DOCUMENTS", now=now)

                    if status == "handoff" and (handoff_target_agent or handoff_target_stage):
                        target_label = handoff_target_agent or handoff_target_stage
                        t_id = agent_node_id(target_label)
                        _upsert_node_conn(
                            conn,
                            node_id=t_id,
                            node_type="agent",
                            label=target_label,
                            metadata={"last_stage": handoff_target_stage},
                            now=now,
                        )
                        _upsert_edge_conn(
                            conn,
                            source_id=a_id,
                            target_id=t_id,
                            relation="HANDED_OFF_TO",
                            metadata={
                                "session_key": session_key,
                                "from_stage": stage_key,
                                "target_stage": handoff_target_stage,
                                "reason": _compact_summary(handoff_reason),
                                "timestamp": now,
                            },
                            now=now,
                        )
