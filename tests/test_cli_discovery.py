import json
from pathlib import Path
from unittest.mock import patch
import pytest

from backend.orchestrator import orchestrator as orch_mod
from backend.orchestrator.orchestrator import SoftwareFactory


def test_a_b_c_e_cli_invokes_discovery_passes_context_and_modifies_existing_file(tmp_path):
    att_file = tmp_path / "attendance.py"
    att_file.write_text(
        "def mark_attendance(sid, present):\n    return True\n",
        encoding="utf-8",
    )

    captured_queries = []
    captured_coding_contexts = []
    orig_discover = orch_mod.discover_relevant_files

    def spy_discover(ws_path, feature_query, max_files=5):
        captured_queries.append((ws_path, feature_query))
        return orig_discover(ws_path, feature_query, max_files=max_files)

    def fake_llm(sys_p, usr_p, timeout=None):
        if "Software Requirements Analyst" in sys_p:
            return "SRS: Add attendance percentage calculation."
        if "Software Architect" in sys_p:
            return "Design: Extend attendance.py."
        if "Software Developer" in sys_p:
            captured_coding_contexts.append(usr_p)
            return (
                "MODIFY: attendance.py\n"
                "```text\n"
                "<<<SEARCH\n"
                "def mark_attendance(sid, present):\n"
                "    return True\n"
                "===\n"
                "def mark_attendance(sid, present):\n"
                "    return True\n\n\n"
                "def calculate_attendance_percentage(present_days, total_days):\n"
                "    return (present_days / total_days) * 100 if total_days else 0.0\n"
                ">>>REPLACE\n"
                "```\n"
            )
        return "Stage output"

    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with patch.object(orch_mod, "discover_relevant_files", side_effect=spy_discover), \
         patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        results = factory.build_software("Add attendance percentage calculation")

    # A & B: Discovery called before coding with project_idea + requirements
    assert len(captured_queries) == 1
    assert "Add attendance percentage calculation" in captured_queries[0][1]
    assert "SRS: Add attendance percentage calculation." in captured_queries[0][1]

    # C: CodingAgent received repository_discovery
    assert len(captured_coding_contexts) == 1
    assert "repository_discovery" in captured_coding_contexts[0]
    assert "attendance.py" in captured_coding_contexts[0]

    # E: Existing file modified via targeted edit
    updated = att_file.read_text(encoding="utf-8")
    assert "calculate_attendance_percentage" in updated
    assert results["created_files"] == ["File modified successfully: attendance.py"]
    assert results["discovery_report"]["strategy"] == "modify_existing"


def test_d_and_f_cli_passes_incomplete_files_and_rejects_full_overwrite(tmp_path):
    big_file = tmp_path / "attendance.py"
    original = (
        "def mark_attendance(sid, present):\n    return True\n\n"
        + ("# attendance padding comment line for truncation\n" * 120)
        + "\ndef existing_two():\n    return 2\n"
    )
    big_file.write_text(original, encoding="utf-8")

    captured_incomplete = []
    orig_extract = orch_mod.extract_and_save_files

    def spy_extract(code_output, workspace_path=None, incomplete_files=None, **kwargs):
        captured_incomplete.append(set(incomplete_files or []))
        return orig_extract(
            code_output,
            workspace_path=workspace_path,
            incomplete_files=incomplete_files,
            **kwargs,
        )

    def fake_llm(sys_p, usr_p, timeout=None):
        if "Software Developer" in sys_p:
            return (
                "FILE: attendance.py\n"
                "```python\n"
                "def existing_one():\n    return 999\n"
                "```\n"
            )
        return "Attendance requirements and design"

    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with patch.object(orch_mod, "extract_and_save_files", side_effect=spy_extract), \
         patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        with pytest.raises(ValueError, match="Refusing to overwrite existing file"):
            factory.build_software("Update attendance calculation")

    assert "attendance.py" in captured_incomplete[0]
    assert big_file.read_text(encoding="utf-8") == original


def test_g_cli_works_on_empty_workspace(tmp_path):
    def fake_llm(sys_p, usr_p, timeout=None):
        if "Software Developer" in sys_p:
            return (
                "CREATE: main.py\n"
                "```python\n"
                "print('New CLI app')\n"
                "```\n"
            )
        return "Requirements and design"

    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        results = factory.build_software("Build a new CLI app")

    assert (tmp_path / "main.py").exists()
    assert results["discovery_report"]["strategy"] == "create_new"
    assert results["created_files"] == ["File created successfully: main.py"]


def test_h_discovery_failure_does_not_overwrite_existing_files(tmp_path):
    existing = tmp_path / "attendance.py"
    existing.write_text("def keep_safe():\n    return True\n", encoding="utf-8")

    # 1. Workspace path is a file instead of a directory
    bad_ws = tmp_path / "not_a_dir.txt"
    bad_ws.write_text("hello", encoding="utf-8")
    factory_bad = SoftwareFactory(workspace_path=str(bad_ws))
    with patch("backend.agents.base_agent.generate_response", return_value="ok"):
        with pytest.raises(ValueError, match="not a directory"):
            factory_bad.build_software("Add feature")

    # 2. Discovery raises an unexpected error -> aborts before extract_and_save_files
    factory_ok = SoftwareFactory(workspace_path=str(tmp_path))
    with patch.object(orch_mod, "discover_relevant_files", side_effect=RuntimeError("Discovery crashed")), \
         patch.object(orch_mod, "extract_and_save_files") as mock_extract, \
         patch("backend.agents.base_agent.generate_response", return_value="ok"):
        with pytest.raises(RuntimeError, match="Discovery crashed"):
            factory_ok.build_software("Add feature")

    mock_extract.assert_not_called()
    assert existing.read_text(encoding="utf-8") == "def keep_safe():\n    return True\n"


def test_j_root_main_py_remains_unchanged():
    root_main = Path(__file__).resolve().parent.parent / "main.py"
    content = root_main.read_text(encoding="utf-8")
    assert "from app import create_app, db" in content
    assert "SoftwareFactory" not in content
