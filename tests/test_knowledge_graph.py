import sqlite3

from backend.services.knowledge_graph import (
    KnowledgeGraph,
    file_node_id,
    module_node_id,
    symbol_node_id,
)
from backend.services.repo_index import SCHEMA_VERSION
from backend.services.repository_discovery import RepositoryInspector


def test_1_2_3_4_manual_nodes_edges_queries_and_bounded_traversal(tmp_path):
    kg = KnowledgeGraph(tmp_path)
    kg.upsert_node("n:a", "requirement", "Req A", metadata={"priority": "high"})
    kg.upsert_node("n:a", "requirement", "Req A Updated", metadata={"priority": "critical"})
    kg.upsert_node("n:b", "design_decision", "Design B")
    kg.upsert_node("n:c", "file", "app.py", file_path="app.py")

    assert kg.get_node("n:a")["label"] == "Req A Updated"
    assert kg.get_node("n:a")["metadata"]["priority"] == "critical"

    kg.upsert_edge("n:a", "n:b", "REALIZED_BY", weight=1.0)
    kg.upsert_edge("n:a", "n:b", "REALIZED_BY", weight=2.5)
    kg.upsert_edge("n:b", "n:c", "IMPLEMENTS")

    out_a = kg.get_outgoing("n:a", relation="REALIZED_BY")
    assert len(out_a) == 1 and out_a[0]["weight"] == 2.5
    inc_b = kg.get_incoming("n:b")
    assert len(inc_b) == 1 and inc_b[0]["source_id"] == "n:a"

    # Depth=1 from n:a reaches n:b only; depth=2 reaches n:c
    t1 = kg.traverse("n:a", max_depth=1, direction="out")
    assert {n["id"] for n in t1["nodes"]} == {"n:a", "n:b"}
    t2 = kg.traverse("n:a", max_depth=2, direction="out")
    assert {n["id"] for n in t2["nodes"]} == {"n:a", "n:b", "n:c"}


def test_5_6_7_file_symbol_contains_and_depends_on(tmp_path):
    pkg = tmp_path / "services"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "db.py").write_text("def get_conn():\n    return None\n", encoding="utf-8")
    (pkg / "attendance.py").write_text(
        "from .db import get_conn\n\n"
        "class AttendanceService:\n"
        "    def mark(self):\n"
        "        return True\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text("import services.attendance\ndef main():\n    pass\n", encoding="utf-8")

    RepositoryInspector().inspect(tmp_path)
    kg = KnowledgeGraph(tmp_path)

    # Nodes created
    assert kg.get_node(file_node_id("app.py"))["node_type"] == "file"
    assert kg.get_node(module_node_id("app.py"))["node_type"] == "module"
    assert kg.get_node(symbol_node_id("app.py", "main"))["node_type"] == "function"
    assert kg.get_node(symbol_node_id("services/attendance.py", "AttendanceService"))["node_type"] == "class"
    assert kg.get_node(symbol_node_id("services/attendance.py", "AttendanceService.mark"))["node_type"] == "method"

    # CONTAINS edges
    att_out = {e["target_id"] for e in kg.get_outgoing(file_node_id("services/attendance.py"), relation="CONTAINS")}
    assert module_node_id("services/attendance.py") in att_out
    assert symbol_node_id("services/attendance.py", "AttendanceService") in att_out
    cls_out = {
        e["target_id"]
        for e in kg.get_outgoing(symbol_node_id("services/attendance.py", "AttendanceService"), relation="CONTAINS")
    }
    assert symbol_node_id("services/attendance.py", "AttendanceService.mark") in cls_out

    # DEPENDS_ON edges (absolute dotted & relative)
    assert [e["target_id"] for e in kg.get_outgoing(module_node_id("app.py"), relation="DEPENDS_ON")] == [
        module_node_id("services/attendance.py")
    ]
    assert [e["target_id"] for e in kg.get_outgoing(module_node_id("services/attendance.py"), relation="DEPENDS_ON")] == [
        module_node_id("services/db.py")
    ]


def test_8_9_10_11_12_13_incremental_sync_unresolved_and_sdlc_preservation(tmp_path):
    app_file = tmp_path / "app.py"
    app_file.write_text("import helper\ndef start():\n    return 1\n", encoding="utf-8")
    RepositoryInspector().inspect(tmp_path)
    kg = KnowledgeGraph(tmp_path)

    # Preserve non-code SDLC node referencing app.py
    kg.upsert_node("bug:1", "bug", "Login crash", file_path="app.py")
    assert kg.get_outgoing(module_node_id("app.py"), relation="DEPENDS_ON") == []
    assert "helper" in kg.get_node(module_node_id("app.py"))["metadata"]["unresolved_imports"]

    # 9 & 11. Add helper.py -> resolves previously unresolved import in app.py WITHOUT app.py changing!
    helper_file = tmp_path / "helper.py"
    helper_file.write_text("def help_fn():\n    return 42\n", encoding="utf-8")
    RepositoryInspector().inspect(tmp_path)
    assert [e["target_id"] for e in kg.get_outgoing(module_node_id("app.py"), relation="DEPENDS_ON")] == [
        module_node_id("helper.py")
    ]
    assert kg.get_node(module_node_id("app.py"))["metadata"]["unresolved_imports"] == []

    # 8 & 12. Modify helper.py (replace help_fn with new_fn) -> stale symbol removed, SDLC bug node preserved
    helper_file.write_text("def new_fn():\n    return 99\n", encoding="utf-8")
    RepositoryInspector().inspect(tmp_path)
    assert kg.get_node(symbol_node_id("helper.py", "help_fn")) is None
    assert kg.get_node(symbol_node_id("helper.py", "new_fn")) is not None
    assert kg.get_node("bug:1") is not None

    # 10. Rename helper.py -> helper_v2.py -> stale code nodes/edges removed, SDLC bug node still preserved
    helper_file.rename(tmp_path / "helper_v2.py")
    RepositoryInspector().inspect(tmp_path)
    assert kg.get_node(file_node_id("helper.py")) is None
    assert kg.get_node(file_node_id("helper_v2.py")) is not None
    assert kg.get_outgoing(module_node_id("app.py"), relation="DEPENDS_ON") == []
    assert kg.get_node("bug:1") is not None


def test_14_15_16_17_isolation_empty_limits_and_schema_upgrade(tmp_path):
    # 14. Multi-workspace isolation
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "one.py").write_text("def one(): pass\n", encoding="utf-8")
    (ws2 / "two.py").write_text("def two(): pass\n", encoding="utf-8")
    RepositoryInspector().inspect(ws1)
    RepositoryInspector().inspect(ws2)
    assert KnowledgeGraph(ws1).get_node(file_node_id("two.py")) is None
    assert KnowledgeGraph(ws2).get_node(file_node_id("one.py")) is None

    # 15. Empty repo & unsupported file
    empty_ws = tmp_path / "empty"
    empty_ws.mkdir()
    (empty_ws / "blob.xyz").write_text("unsupported", encoding="utf-8")
    RepositoryInspector().inspect(empty_ws)
    assert KnowledgeGraph(empty_ws).get_nodes_by_type("file") == []

    # 16. Large-repo traversal limits
    big_ws = tmp_path / "big"
    big_ws.mkdir()
    lines = "\n".join(f"def f_{i}():\n    return {i}\n" for i in range(40))
    (big_ws / "many.py").write_text(lines, encoding="utf-8")
    RepositoryInspector().inspect(big_ws)
    trav = KnowledgeGraph(big_ws).traverse(file_node_id("many.py"), max_depth=1, max_nodes=5, max_edges=4)
    assert len(trav["nodes"]) <= 5
    assert len(trav["edges"]) <= 4
    assert trav["truncated"] is True

    # 17. Schema upgrade from v1 -> v2 rebuilds cleanly
    db_path = ws1 / ".devfactory" / "repo_index.db"
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute("UPDATE index_meta SET value = '1' WHERE key = 'schema_version'")
    conn.close()
    RepositoryInspector().inspect(ws1)
    conn2 = sqlite3.connect(str(db_path))
    ver = conn2.execute("SELECT value FROM index_meta WHERE key = 'schema_version'").fetchone()[0]
    conn2.close()
    assert ver == SCHEMA_VERSION
    assert KnowledgeGraph(ws1).get_node(file_node_id("one.py")) is not None
