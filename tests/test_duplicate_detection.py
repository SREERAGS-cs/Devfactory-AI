from unittest.mock import patch
import pytest

from backend.orchestrator.orchestrator import CodeExtractionError, SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.duplicate_detector import (
    build_existing_symbol_index,
    check_proposed_python_duplicates,
)
from backend.services.repository_discovery import discover_relevant_files
from backend.tools.code_extractor import extract_and_save_files


def test_a_exact_duplicate_top_level_function_blocked(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Add attendance percentage calculation")
    assert report.get("symbol_index")

    proposed_output = (
        "CREATE: attendance_utils.py\n"
        "```python\n"
        "def calculate_attendance_percentage(p, t):\n"
        "    return p / t * 100\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Duplicate function 'calculate_attendance_percentage'"):
        extract_and_save_files(proposed_output, workspace_path=tmp_path, discovery_report=report)
    assert not (tmp_path / "attendance_utils.py").exists()


def test_b_exact_duplicate_class_name_blocked(tmp_path):
    (tmp_path / "student.py").write_text(
        "class StudentRecord:\n"
        "    def get_name(self):\n"
        "        return 'Alice'\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Add StudentRecord model")

    proposed_output = (
        "CREATE: models.py\n"
        "```python\n"
        "class StudentRecord:\n"
        "    pass\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Duplicate class 'StudentRecord'"):
        extract_and_save_files(proposed_output, workspace_path=tmp_path, discovery_report=report)
    assert not (tmp_path / "models.py").exists()


def test_c_same_method_name_in_different_classes_allowed(tmp_path):
    (tmp_path / "student.py").write_text(
        "class StudentService:\n"
        "    def validate(self, payload):\n"
        "        return bool(payload)\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Add CourseService validate method")

    proposed_output = (
        "CREATE: course.py\n"
        "```python\n"
        "class CourseService:\n"
        "    def validate(self, payload):\n"
        "        return 'course_id' in payload\n"
        "```\n"
    )
    res = extract_and_save_files(proposed_output, workspace_path=tmp_path, discovery_report=report)
    assert res == ["File created successfully: course.py"]
    assert (tmp_path / "course.py").exists()


def test_d_legitimate_function_with_different_name_allowed(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Add absenteeism summary")

    proposed_output = (
        "CREATE: reporting.py\n"
        "```python\n"
        "def summarize_absences(records):\n"
        "    return sum(1 for r in records if not r)\n"
        "```\n"
    )
    res = extract_and_save_files(proposed_output, workspace_path=tmp_path, discovery_report=report)
    assert res == ["File created successfully: reporting.py"]
    assert (tmp_path / "reporting.py").exists()


def test_e_intentional_duplicate_with_explicit_justification_allowed(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Add legacy adapter")

    proposed_output = (
        "CREATE: legacy_adapter.py\n"
        "```python\n"
        "# ALLOW_DUPLICATE: Legacy CSV adapter requires integer rounding\n"
        "def calculate_attendance_percentage(present, total):\n"
        "    return int((present / total) * 100) if total else 0\n"
        "```\n"
    )
    res = extract_and_save_files(proposed_output, workspace_path=tmp_path, discovery_report=report)
    assert res == ["File created successfully: legacy_adapter.py"]
    assert (tmp_path / "legacy_adapter.py").exists()


def test_modify_existing_function_allowed_but_adding_duplicate_blocked(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "helper.py").write_text(
        "def format_percent(val):\n"
        "    return f'{val:.1f}%'\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Enhance format_percent")

    # Modifying format_percent in place is allowed
    valid_modify = (
        "MODIFY: helper.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def format_percent(val):\n"
        "    return f'{val:.1f}%'\n"
        "===\n"
        "def format_percent(val):\n"
        "    return f'{val:.2f}%'\n"
        ">>>REPLACE\n"
        "```\n"
    )
    res = extract_and_save_files(valid_modify, workspace_path=tmp_path, discovery_report=report)
    assert res == ["File modified successfully: helper.py"]

    # Adding a duplicate calculate_attendance_percentage into helper.py is blocked
    dup_modify = (
        "MODIFY: helper.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def format_percent(val):\n"
        "    return f'{val:.2f}%'\n"
        "===\n"
        "def format_percent(val):\n"
        "    return f'{val:.2f}%'\n\n"
        "def calculate_attendance_percentage(p, t):\n"
        "    return p / t * 100\n"
        ">>>REPLACE\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Duplicate function 'calculate_attendance_percentage'"):
        extract_and_save_files(dup_modify, workspace_path=tmp_path, discovery_report=report)


def test_f_duplicate_detection_in_cli_and_interactive_paths(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    dup_output = (
        "CREATE: dup_mod.py\n"
        "```python\n"
        "def calculate_attendance_percentage(a, b):\n"
        "    return (a / b) * 100\n"
        "```\n"
    )

    factory = SoftwareFactory(workspace_path=str(tmp_path))

    # 1. Interactive Streamlit path (_execute_stage_agent("coding", ...))
    ctx = ProjectContext(initial_prompt="Add attendance percentage calculation")
    ctx.stage_outputs["requirements"] = "Calculate attendance percentage"
    ctx.stage_outputs["design"] = "Use attendance module"
    with patch.object(factory.coding_agent, "run", return_value=dup_output):
        with pytest.raises(CodeExtractionError, match="Duplicate function 'calculate_attendance_percentage'"):
            factory._execute_stage_agent("coding", ctx)
    assert not (tmp_path / "dup_mod.py").exists()

    # 2. Legacy CLI path (build_software())
    with (
        patch.object(factory.requirements_agent, "run", return_value="SRS"),
        patch.object(factory.design_agent, "run", return_value="Design"),
        patch.object(factory.coding_agent, "run", return_value=dup_output),
    ):
        with pytest.raises(ValueError, match="Duplicate function 'calculate_attendance_percentage'"):
            factory.build_software("Add attendance percentage calculation")
    assert not (tmp_path / "dup_mod.py").exists()


def test_symbol_index_tracks_metadata_and_parent_class(tmp_path):
    (tmp_path / "svc.py").write_text(
        "class OrderService:\n"
        "    def submit(self):\n"
        "        return True\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "OrderService submit")
    idx = build_existing_symbol_index(report)
    entries = idx.all_entries()
    method_entry = next(e for e in entries if e.kind == "method")
    assert method_entry.name == "submit"
    assert method_entry.parent_class == "OrderService"
    assert method_entry.file_path == "svc.py"
    assert method_entry.start_line == 2
    assert method_entry.end_line == 3
    assert "def submit(self):" in method_entry.source
    blocked, _ = check_proposed_python_duplicates(
        "other.py",
        "class OrderService:\n    def submit(self):\n        return False\n",
        idx,
    )
    assert len(blocked) == 2  # class OrderService + method OrderService.submit
