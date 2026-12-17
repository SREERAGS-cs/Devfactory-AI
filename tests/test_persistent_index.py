from concurrent.futures import ThreadPoolExecutor
import sqlite3
from unittest.mock import patch

import pytest

from backend.services import repository_discovery as rd
from backend.services.repo_index import PersistentRepoIndex
from backend.services.repository_discovery import RepositoryInspector, discover_relevant_files


def test_1_and_2_first_indexing_and_unchanged_skips_ast_parsing(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "student.py").write_text(
        "class Student:\n"
        "    def get_id(self):\n"
        "        return 1\n",
        encoding="utf-8",
    )

    r1 = discover_relevant_files(tmp_path, "Calculate attendance")
    db_path = tmp_path / ".devfactory" / "repo_index.db"
    assert db_path.exists()
    assert r1["analyzed_files_count"] == 2

    files_map, syms_map = PersistentRepoIndex(tmp_path).load_snapshot()
    assert set(files_map.keys()) == {"attendance.py", "student.py"}
    assert len(syms_map["attendance.py"]) == 1
    assert len(syms_map["student.py"]) == 2  # Student + Student.get_id

    # Second discovery with no changes must NOT re-parse AST
    with (
        patch.object(rd, "_analyze_python_source_detailed", side_effect=AssertionError("Should not re-parse")) as _p1,
        patch.object(rd, "_extract_python_symbols", side_effect=AssertionError("Should not re-extract")) as _p2,
    ):
        r2 = discover_relevant_files(tmp_path, "Calculate attendance")

    assert r2["relevant_files"][0]["path"] == "attendance.py"
    assert "calculate_attendance" in r2["relevant_symbols"][0]["source"]


def test_3_4_5_6_incremental_modify_add_delete_rename(tmp_path):
    f_a = tmp_path / "a.py"
    f_b = tmp_path / "b.py"
    f_a.write_text("def func_a():\n    return 1\n", encoding="utf-8")
    f_b.write_text("def func_b():\n    return 2\n", encoding="utf-8")

    RepositoryInspector().inspect(tmp_path)

    # 3. Modify only a.py -> only a.py is re-parsed
    f_a.write_text("def func_a():\n    return 100\n\ndef func_a2():\n    return 200\n", encoding="utf-8")
    parsed_files = []
    orig_parse = rd._analyze_python_source_detailed

    def spy_parse(content):
        parsed_files.append(content)
        return orig_parse(content)

    with patch.object(rd, "_analyze_python_source_detailed", side_effect=spy_parse):
        RepositoryInspector().inspect(tmp_path)
    assert len(parsed_files) == 1
    assert "func_a2" in parsed_files[0]

    # 4. Add c.py
    (tmp_path / "c.py").write_text("def func_c():\n    return 3\n", encoding="utf-8")
    RepositoryInspector().inspect(tmp_path)
    files_map, syms_map = PersistentRepoIndex(tmp_path).load_snapshot()
    assert "c.py" in files_map
    assert any(s["name"] == "func_c" for s in syms_map["c.py"])

    # 5. Delete b.py -> removes file and its symbols via cascade
    f_b.unlink()
    RepositoryInspector().inspect(tmp_path)
    files_map, syms_map = PersistentRepoIndex(tmp_path).load_snapshot()
    assert "b.py" not in files_map
    assert "b.py" not in syms_map

    # 6. Rename c.py -> c_renamed.py
    (tmp_path / "c.py").rename(tmp_path / "c_renamed.py")
    RepositoryInspector().inspect(tmp_path)
    files_map, syms_map = PersistentRepoIndex(tmp_path).load_snapshot()
    assert "c.py" not in files_map
    assert "c_renamed.py" in files_map
    assert any(s["name"] == "func_c" for s in syms_map["c_renamed.py"])


def test_7_changed_imports_update_dependencies(tmp_path):
    (tmp_path / "db.py").write_text("def connect():\n    return True\n", encoding="utf-8")
    (tmp_path / "cache.py").write_text("def get_cache():\n    return {}\n", encoding="utf-8")
    (tmp_path / "service.py").write_text("from db import connect\ndef run():\n    return connect()\n", encoding="utf-8")

    r1 = discover_relevant_files(tmp_path, "Update run in service")
    svc1 = next(rf for rf in r1["relevant_files"] if rf["path"] == "service.py")
    assert svc1["internal_dependencies"] == ["db.py"]

    (tmp_path / "service.py").write_text("from cache import get_cache\ndef run():\n    return get_cache()\n", encoding="utf-8")
    r2 = discover_relevant_files(tmp_path, "Update run in service")
    svc2 = next(rf for rf in r2["relevant_files"] if rf["path"] == "service.py")
    assert svc2["internal_dependencies"] == ["cache.py"]


def test_8_workspace_isolation(tmp_path):
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_a / "alpha.py").write_text("def alpha():\n    return 'A'\n", encoding="utf-8")
    (ws_b / "beta.py").write_text("def beta():\n    return 'B'\n", encoding="utf-8")

    discover_relevant_files(ws_a, "alpha")
    discover_relevant_files(ws_b, "beta")

    fa, _ = PersistentRepoIndex(ws_a).load_snapshot()
    fb, _ = PersistentRepoIndex(ws_b).load_snapshot()
    assert list(fa.keys()) == ["alpha.py"]
    assert list(fb.keys()) == ["beta.py"]


def test_9_and_10_corrupted_db_and_schema_mismatch_recover(tmp_path):
    (tmp_path / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    discover_relevant_files(tmp_path, "main")
    db_path = tmp_path / ".devfactory" / "repo_index.db"
    assert db_path.exists()

    # 9. Corrupt DB with garbage bytes -> recovers automatically
    db_path.write_bytes(b"NOT A VALID SQLITE DATABASE!!!")
    r_corrupt = discover_relevant_files(tmp_path, "main")
    assert r_corrupt["analyzed_files_count"] == 1
    assert r_corrupt["relevant_files"][0]["path"] == "app.py"

    # 10. Schema-version mismatch -> resets and rebuilds cleanly
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute("UPDATE index_meta SET value = '999' WHERE key = 'schema_version'")
        conn.execute("DELETE FROM files")
    conn.close()

    r_schema = discover_relevant_files(tmp_path, "main")
    assert r_schema["analyzed_files_count"] == 1
    files_map, _ = PersistentRepoIndex(tmp_path).load_snapshot()
    assert "app.py" in files_map


def test_11_interrupted_update_preserves_prior_committed_state(tmp_path):
    (tmp_path / "one.py").write_text("def one():\n    return 1\n", encoding="utf-8")
    RepositoryInspector().inspect(tmp_path)

    idx = PersistentRepoIndex(tmp_path)
    # Simulate an exception mid-transaction during apply_incremental_changes
    with patch("backend.services.repo_index.json.dumps", side_effect=RuntimeError("Simulated interruption")):
        with pytest.raises(RuntimeError, match="Simulated interruption"):
            idx.apply_incremental_changes(
                upserts=[{
                    "rel_path": "two.py",
                    "extension": ".py",
                    "size_bytes": 10,
                    "mtime_ns": 10,
                    "content_sha256": "abc",
                    "functions": ["two"],
                    "classes": [],
                    "imports": [],
                    "import_specs": [],
                    "searchable_excerpt": "def two(): pass",
                    "symbols": [],
                }],
                metadata_updates=[],
                deleted_paths=["one.py"],
            )

    # Prior committed state ('one.py') must still be intact; 'two.py' must not exist
    files_map, _ = idx.load_snapshot()
    assert "one.py" in files_map
    assert "two.py" not in files_map


def test_12_concurrent_discovery_requests_succeed(tmp_path):
    for i in range(10):
        (tmp_path / f"mod_{i}.py").write_text(
            f"def feature_{i}(x):\n    return x + {i}\n",
            encoding="utf-8",
        )

    def _run(i):
        return discover_relevant_files(tmp_path, f"Update feature_{i}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(8)))

    assert len(results) == 8
    assert all(r["analyzed_files_count"] == 10 for r in results)
