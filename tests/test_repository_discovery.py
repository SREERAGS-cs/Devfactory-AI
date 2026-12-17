import json
from unittest.mock import patch

from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.repository_discovery import (
    RepositoryInspector,
    discover_relevant_files,
)


def _create_sample_project(root):
    (root / "app.py").write_text("from login import authenticate\nfrom attendance import mark_attendance\n", encoding="utf-8")
    (root / "attendance.py").write_text(
        "from student import get_student\n\ndef mark_attendance(student_id, present):\n    return True\n",
        encoding="utf-8",
    )
    (root / "student.py").write_text(
        "class Student:\n    def __init__(self, sid, name):\n        self.sid = sid\n        self.name = name\n\ndef get_student(sid):\n    return None\n",
        encoding="utf-8",
    )
    (root / "database.py").write_text("import sqlite3\ndef get_conn():\n    return sqlite3.connect('app.db')\n", encoding="utf-8")
    (root / "login.py").write_text("def authenticate(user, pw):\n    return False\n", encoding="utf-8")


def test_scenario_a_existing_file_modification_and_orchestrator_integration(tmp_path):
    _create_sample_project(tmp_path)
    report = discover_relevant_files(tmp_path, "Add attendance percentage calculation.")

    assert report["strategy"] == "modify_existing"
    discovered_paths = [f["path"] for f in report["relevant_files"]]
    assert "attendance.py" in discovered_paths
    assert "student.py" in discovered_paths
    assert "attendance.py" in report["code_snippets"]

    # Integrate with SoftwareFactory Coding stage
    ctx = ProjectContext(initial_prompt="Add attendance percentage calculation.")
    ctx.stage_statuses["requirements"] = "completed"
    ctx.stage_approvals["requirements"] = "approved"
    ctx.stage_outputs["requirements"] = "Calculate attendance percentage for each student."
    ctx.stage_statuses["design"] = "completed"
    ctx.stage_approvals["design"] = "approved"
    ctx.stage_outputs["design"] = "Extend attendance.py with percentage function."
    ctx.reviewed_stages = ["requirements", "design"]
    ctx.clarified_stages = ["requirements", "design", "coding"]

    captured_prompts = []

    def fake_llm(sys_p, usr_p, timeout=None):
        captured_prompts.append((sys_p, usr_p))
        return (
            "FILE: attendance.py\n"
            "```python\n"
            "from student import get_student\n\n"
            "def mark_attendance(student_id, present):\n"
            "    return True\n\n"
            "def calculate_attendance_percentage(present_days, total_days):\n"
            "    return (present_days / total_days) * 100 if total_days else 0.0\n"
            "```\n"
        )

    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        outcome = factory.run_until_pause(ctx)

    assert outcome == "stage_review"
    assert ctx.discovery_report["applied_changes"]["modified"] == ["attendance.py"]
    assert ctx.discovery_report["applied_changes"]["created"] == []
    assert "repository_discovery" in captured_prompts[0][1]
    assert "calculate_attendance_percentage" in (tmp_path / "attendance.py").read_text(encoding="utf-8")


def test_scenario_b_new_file_creation_when_unrelated(tmp_path):
    (tmp_path / "login.py").write_text("def authenticate(u, p):\n    return True\n", encoding="utf-8")
    (tmp_path / "database.py").write_text("def connect():\n    pass\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Create a PDF invoice generator using reportlab")
    assert report["strategy"] == "create_new"


def test_scenario_c_existing_similar_functionality_detected(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present_days, total_days):\n"
        "    return (present_days / total_days) * 100 if total_days else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Calculate attendance percentage for students")
    assert report["strategy"] == "modify_existing"
    att_entry = next(f for f in report["relevant_files"] if f["path"] == "attendance.py")
    assert "calculate_attendance_percentage" in att_entry["functions"]
    assert "calculate_attendance_percentage" in report["code_snippets"]["attendance.py"]


def test_scenario_d_unrelated_files_preserved_and_excluded_dirs_ignored(tmp_path):
    _create_sample_project(tmp_path)
    login_before = (tmp_path / "login.py").read_text(encoding="utf-8")
    db_before = (tmp_path / "database.py").read_text(encoding="utf-8")

    # Excluded directories should never be scanned
    for d in (".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build"):
        p = tmp_path / d
        p.mkdir()
        (p / "attendance_secret.py").write_text("def attendance(): pass\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Add attendance percentage calculation")
    discovered_paths = [f["path"] for f in report["relevant_files"]]
    assert all(not any(d in path for d in (".git", "node_modules", "venv", "__pycache__", "dist", "build")) for path in discovered_paths)
    assert (tmp_path / "login.py").read_text(encoding="utf-8") == login_before
    assert (tmp_path / "database.py").read_text(encoding="utf-8") == db_before


def test_scenario_e_large_binary_and_unreadable_files_handled_safely(tmp_path):
    (tmp_path / "valid.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (tmp_path / "huge.py").write_text("#" * (200 * 1024), encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (tmp_path / "binary_like.py").write_bytes(b"print(1)\x00\x01\x02")

    inv = RepositoryInspector().inspect(tmp_path)
    analyzed_paths = [f.rel_path for f in inv.files]
    skipped_paths = {s["path"]: s["reason"] for s in inv.skipped_files}

    assert analyzed_paths == ["valid.py"]
    assert "huge.py" in skipped_paths and "large" in skipped_paths["huge.py"]
    assert "image.png" in skipped_paths
    assert "binary_like.py" in skipped_paths and "binary" in skipped_paths["binary_like.py"]

    report = discover_relevant_files(tmp_path, "Update hello greeting")
    assert report["analyzed_files_count"] == 1
    assert report["relevant_files"][0]["path"] == "valid.py"


def test_os_walk_prunes_excluded_and_nested_dirs_deterministically(tmp_path):
    import os
    from pathlib import Path

    # Normal nested structure
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "src" / "sub" / "beta.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    (tmp_path / "notes.xyz").write_text("unsupported ext", encoding="utf-8")
    (tmp_path / "oversized.py").write_text("x" * (140 * 1024), encoding="utf-8")

    # Root-level and nested excluded directories with deep children
    for excl in (".git", "node_modules", ".venv", "venv", "dist", "build"):
        deep = tmp_path / excl / "deep_child"
        deep.mkdir(parents=True)
        (deep / "hidden.py").write_text("def hidden(): pass\n", encoding="utf-8")

    nested_excl = tmp_path / "src" / "node_modules" / "pkg"
    nested_excl.mkdir(parents=True)
    (nested_excl / "mod.py").write_text("def mod(): pass\n", encoding="utf-8")

    visited_dirs = []
    real_walk = os.walk

    def spy_walk(top, *args, **kwargs):
        for dirpath, dirs, files in real_walk(top, *args, **kwargs):
            visited_dirs.append(Path(dirpath).resolve())
            yield dirpath, dirs, files

    with patch("backend.services.repository_discovery.os.walk", side_effect=spy_walk):
        inv1 = RepositoryInspector().inspect(tmp_path)
        inv2 = RepositoryInspector().inspect(tmp_path)

    # Excluded directories (and their children) were never entered by os.walk
    visited_names = {p.name for p in visited_dirs}
    for excl in (".git", "node_modules", ".venv", "venv", "dist", "build", "deep_child", "pkg"):
        assert excl not in visited_names

    # Supported nested files discovered with forward-slash relative paths in deterministic order
    assert [f.rel_path for f in inv1.files] == ["src/alpha.py", "src/sub/beta.py"]
    assert [f.rel_path for f in inv2.files] == [f.rel_path for f in inv1.files]

    # Unsupported & oversized files still recorded in skipped_files; excluded files never scanned
    skipped = {s["path"]: s["reason"] for s in inv1.skipped_files}
    assert "notes.xyz" in skipped
    assert "oversized.py" in skipped and "large" in skipped["oversized.py"]
    assert inv1.total_files_scanned == 4  # alpha.py, beta.py, notes.xyz, oversized.py

