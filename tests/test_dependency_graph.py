from backend.orchestrator.project_context import ProjectContext
from backend.services.dependency_graph import build_module_dependency_graph
from backend.services.repository_discovery import RepositoryInspector, discover_relevant_files


def test_a_b_c_d_import_resolution_variants(tmp_path):
    (tmp_path / "models.py").write_text("class Student:\n    pass\n", encoding="utf-8")
    pkg = tmp_path / "services"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .attendance_service import mark\n", encoding="utf-8")
    (pkg / "database.py").write_text("from ..models import Student\n", encoding="utf-8")
    (pkg / "attendance_service.py").write_text(
        "from .database import get_connection\n"
        "def mark():\n    return True\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "import models\n"
        "import services\n"
        "import services.attendance_service\n"
        "from services.database import get_connection\n",
        encoding="utf-8",
    )

    inventory = RepositoryInspector().inspect(tmp_path)
    graph = build_module_dependency_graph(inventory.files)

    # A, B, D: direct, dotted, and __init__.py resolution
    assert set(graph.get_forward("app.py")) == {
        "models.py",
        "services/__init__.py",
        "services/attendance_service.py",
        "services/database.py",
    }
    # C: relative imports (.database and ..models)
    assert graph.get_forward("services/attendance_service.py") == ["services/database.py"]
    assert graph.get_forward("services/database.py") == ["models.py"]
    assert graph.get_forward("services/__init__.py") == ["services/attendance_service.py"]


def test_e_and_l_stdlib_external_and_unresolved_not_falsely_internal(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "json.py").write_text("def custom():\n    return 1\n", encoding="utf-8")
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "helpers.py").write_text("def help_me():\n    return 1\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "import json\n"
        "import os\n"
        "import pytest\n"
        "from utils.nonexistent import foo\n"
        "import totally_missing_mod\n",
        encoding="utf-8",
    )

    inventory = RepositoryInspector().inspect(tmp_path)
    graph = build_module_dependency_graph(inventory.files)

    assert graph.get_forward("main.py") == []
    assert set(graph.stdlib_imports.get("main.py", [])) == {"json", "os"}
    assert "pytest" in graph.external_imports.get("main.py", [])
    assert set(graph.unresolved_imports.get("main.py", [])) == {"utils.nonexistent", "totally_missing_mod"}


def test_f_g_h_multi_level_forward_and_reverse_dependencies(tmp_path):
    (tmp_path / "models.py").write_text("class Student:\n    pass\n", encoding="utf-8")
    (tmp_path / "database.py").write_text("from models import Student\ndef get_conn():\n    return None\n", encoding="utf-8")
    (tmp_path / "attendance_service.py").write_text(
        "from database import get_conn\ndef compute_attendance():\n    return 100\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "from attendance_service import compute_attendance\ndef run():\n    return compute_attendance()\n",
        encoding="utf-8",
    )

    inventory = RepositoryInspector().inspect(tmp_path)
    graph = build_module_dependency_graph(inventory.files)

    assert graph.get_forward("app.py") == ["attendance_service.py"]
    assert graph.get_forward("attendance_service.py") == ["database.py"]
    assert graph.get_forward("database.py") == ["models.py"]
    assert graph.get_reverse("attendance_service.py") == ["app.py"]
    assert graph.get_reverse("database.py") == ["attendance_service.py"]

    # Bounded BFS from attendance_service.py with depth=2 reaches both reverse (app.py) and forward (database.py -> models.py)
    related = graph.traverse_related(["attendance_service.py"], max_depth=2, limit=5)
    related_paths = [p for p, _d, _r in related]
    assert "app.py" in related_paths
    assert "database.py" in related_paths
    assert "models.py" in related_paths


def test_i_and_k_respects_max_depth_max_files_and_no_duplicates(tmp_path):
    (tmp_path / "d.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("import d\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import c\nimport d\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("import b\nimport b as b2\ndef target_feature():\n    return 1\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Update target_feature", max_files=3, max_dependency_depth=1)
    paths = [rf["path"] for rf in report["relevant_files"]]
    assert len(paths) <= 3
    assert len(paths) == len(set(paths))
    # With depth=1 from a.py, b.py is depth 1, while d.py (depth 2 via b->d) is excluded when max_dependency_depth=1
    assert "a.py" in paths
    assert "b.py" in paths
    assert "d.py" not in paths


def test_j_circular_import_detection_canonical_and_non_crashing(tmp_path):
    (tmp_path / "module_a.py").write_text("import module_b\ndef fa():\n    return 1\n", encoding="utf-8")
    (tmp_path / "module_b.py").write_text("import module_c\ndef fb():\n    return 2\n", encoding="utf-8")
    (tmp_path / "module_c.py").write_text("import module_a\ndef fc():\n    return 3\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Update fa in module_a")
    cycles = report["dependencies"]["circular_imports"]
    assert len(cycles) == 1
    assert cycles[0] == ["module_a.py", "module_b.py", "module_c.py", "module_a.py"]


def test_m_dependency_summary_reaches_coding_agent_context(tmp_path):
    (tmp_path / "database.py").write_text("def query():\n    return []\n", encoding="utf-8")
    (tmp_path / "attendance.py").write_text(
        "from database import query\ndef calculate_attendance():\n    return query()\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text("from attendance import calculate_attendance\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Update calculate_attendance")
    ctx_mgr = ProjectContext(initial_prompt="Update calculate_attendance")
    ctx_mgr.discovery_report = report
    coding_ctx = ctx_mgr.build_agent_context("coding")

    deps = coding_ctx["repository_discovery"]["dependencies"]
    assert "attendance.py" in deps["edges"]
    assert "database.py" in deps["edges"]["attendance.py"]
    assert "app.py" in deps["reverse_edges"]["attendance.py"]

    att_entry = next(rf for rf in coding_ctx["repository_discovery"]["relevant_files"] if rf["path"] == "attendance.py")
    assert att_entry["internal_dependencies"] == ["database.py"]
    assert att_entry["reverse_dependents"] == ["app.py"]


def test_n_empty_repo_and_malformed_python_do_not_crash(tmp_path):
    empty_report = discover_relevant_files(tmp_path, "Anything")
    assert empty_report["relevant_files"] == []
    assert empty_report["dependencies"]["circular_imports"] == []

    (tmp_path / "broken.py").write_text("def bad(:\n    import missing_mod\n", encoding="utf-8")
    (tmp_path / "good.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    report = discover_relevant_files(tmp_path, "ok")
    assert report["analyzed_files_count"] == 2
