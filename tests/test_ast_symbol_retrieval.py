from unittest.mock import patch

from backend.orchestrator.project_context import ProjectContext
from backend.services.repository_discovery import (
    FallbackEmbeddingProvider,
    LocalTfidfEmbeddingProvider,
    SemanticFileDiscovery,
    SentenceTransformerEmbeddingProvider,
    discover_relevant_files,
)


def test_a_and_e_retrieve_function_near_end_of_large_file_with_line_numbers(tmp_path):
    padding = "\n".join(f"def helper_{i}():\n    return {i}\n" for i in range(90))
    target_fn = (
        "\ndef calculate_attendance_percentage(present_days, total_days):\n"
        '    """Compute attendance percentage for a student."""\n'
        "    if total_days <= 0:\n"
        "        return 0.0\n"
        "    return round((present_days / total_days) * 100, 2)\n"
    )
    full_code = padding + target_fn
    (tmp_path / "attendance.py").write_text(full_code, encoding="utf-8")

    report = discover_relevant_files(tmp_path, "Add attendance percentage calculation")
    syms = report["relevant_symbols"]
    assert syms, "Expected relevant_symbols to be populated"
    match = next(s for s in syms if s["name"] == "calculate_attendance_percentage")
    assert match["file_path"] == "attendance.py"
    assert match["is_complete"] is True
    assert "return round((present_days / total_days) * 100, 2)" in match["source"]

    lines = full_code.splitlines()
    assert lines[match["start_line"] - 1].startswith("def calculate_attendance_percentage")
    assert "return round(" in lines[match["end_line"] - 1]


def test_b_retrieve_class_method(tmp_path):
    (tmp_path / "service.py").write_text(
        "class AttendanceService:\n"
        "    def mark(self, sid):\n"
        "        return True\n\n"
        "    def calculate_rate(self, present, total):\n"
        '        """Calculate student attendance rate."""\n'
        "        return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Update AttendanceService calculate rate")
    names = [s["name"] for s in report["relevant_symbols"]]
    assert "AttendanceService.calculate_rate" in names
    m = next(s for s in report["relevant_symbols"] if s["name"] == "AttendanceService.calculate_rate")
    assert m["kind"] == "method"
    assert m["is_complete"] is True
    assert "return (present / total) * 100" in m["source"]


def test_c_retrieve_decorated_function_includes_decorator_and_start_line(tmp_path):
    (tmp_path / "cached_ops.py").write_text(
        "from functools import lru_cache\n\n"
        "@lru_cache(maxsize=64)\n"
        "def compute_gpa(credits, points):\n"
        '    """Compute weighted GPA."""\n'
        "    return points / credits if credits else 0.0\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Enhance compute_gpa calculation")
    fn = next(s for s in report["relevant_symbols"] if s["name"] == "compute_gpa")
    assert fn["start_line"] == 3
    assert fn["end_line"] == 6
    assert fn["source"].startswith("@lru_cache(maxsize=64)")


def test_d_match_function_by_docstring_and_source_content(tmp_path):
    (tmp_path / "processor.py").write_text(
        "def process_one(x):\n"
        '    """Format CSV export rows for billing."""\n'
        "    return str(x)\n\n"
        "def process_two(present, total):\n"
        '    """Compute monthly attendance percentage ratio for students."""\n'
        "    ratio = (present / total) * 100\n"
        "    return ratio\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "monthly attendance percentage ratio")
    assert report["relevant_symbols"][0]["name"] == "process_two"


def test_f_oversized_function_marked_incomplete(tmp_path):
    body_lines = "\n".join(f"    val += {i}  # attendance accumulation step" for i in range(60))
    (tmp_path / "big_fn.py").write_text(
        "def calculate_attendance_report(records):\n"
        '    """Generate detailed attendance report."""\n'
        "    val = 0\n"
        f"{body_lines}\n"
        "    return val\n",
        encoding="utf-8",
    )
    report = discover_relevant_files(tmp_path, "Update calculate_attendance_report")
    fn = next(s for s in report["relevant_symbols"] if s["name"] == "calculate_attendance_report")
    assert fn["is_complete"] is False
    assert "oversized symbol truncated; incomplete" in fn["source"]


def test_g_fallback_and_project_context_integration(tmp_path):
    (tmp_path / "attendance.py").write_text(
        "def calculate_attendance(p, t):\n    return p / t\n",
        encoding="utf-8",
    )
    failing_neural = SentenceTransformerEmbeddingProvider(model_name="bad-model")
    with patch.object(failing_neural, "_get_model", side_effect=ImportError("no sentence-transformers")):
        provider = FallbackEmbeddingProvider(primary=failing_neural, fallback=LocalTfidfEmbeddingProvider())
        report = SemanticFileDiscovery(embedding_provider=provider).discover(
            tmp_path, "calculate attendance"
        )

    assert report["embedding_provider"] == "local-tfidf"
    assert report["relevant_symbols"][0]["name"] == "calculate_attendance"

    ctx = ProjectContext(initial_prompt="calculate attendance")
    ctx.discovery_report = report
    coding_ctx = ctx.build_agent_context("coding")
    assert "relevant_symbols" in coding_ctx["repository_discovery"]
    assert coding_ctx["repository_discovery"]["relevant_symbols"][0]["name"] == "calculate_attendance"


def test_edge_cases_nested_syntax_error_and_non_python(tmp_path):
    (tmp_path / "nested.py").write_text(
        "def outer_attendance():\n"
        "    def inner_percentage(p, t):\n"
        "        return p / t\n"
        "    return inner_percentage\n",
        encoding="utf-8",
    )
    (tmp_path / "broken.py").write_text("def bad_syntax(:\n    pass\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Attendance Notes\nSome docs.\n", encoding="utf-8")

    report = discover_relevant_files(tmp_path, "attendance inner percentage")
    names = [s["name"] for s in report["relevant_symbols"]]
    assert "outer_attendance" in names or "outer_attendance.inner_percentage" in names
