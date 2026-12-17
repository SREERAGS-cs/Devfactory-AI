import json
from unittest.mock import patch

from backend.agents.agent_result import AgentResult
from backend.agents.coding_agent import CodingAgent
from backend.agents.requirements_agent import RequirementsAgent
from backend.agents.testing_agent import TestingAgent


def _setup_project(tmp_path):
    (tmp_path / "database.py").write_text(
        "def get_connection():\n    return 'sqlite://app.db'\n",
        encoding="utf-8",
    )
    (tmp_path / "attendance.py").write_text(
        "from database import get_connection\n\n"
        "def mark_attendance(student_id, present):\n"
        "    return True\n",
        encoding="utf-8",
    )


def test_1_2_3_4_5_14_discover_inspect_dependencies_and_modify(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()
    captured_prompts = []

    modify_block = (
        "MODIFY: attendance.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def mark_attendance(student_id, present):\n"
        "    return True\n"
        "===\n"
        "def mark_attendance(student_id, present):\n"
        "    return True\n\n\n"
        "def calculate_attendance_percentage(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n"
        ">>>REPLACE\n"
        "```"
    )
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "discover_files", "arguments": {"query": "attendance percentage"}}),
        json.dumps({"action": "call_tool", "tool_name": "get_dependencies", "arguments": {"file_path": "attendance.py"}}),
        json.dumps({"action": "call_tool", "tool_name": "read_file_lines", "arguments": {"file_path": "attendance.py", "start_line": 1, "end_line": 10}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": modify_block}}),
        json.dumps({"action": "complete", "output": "Updated attendance.py; runtime tests not yet run."}),
    ])

    def fake_llm(sys_p, usr_p, timeout=None):
        captured_prompts.append(usr_p)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic_coding("Add attendance percentage", workspace_path=tmp_path)

    assert isinstance(res, AgentResult)
    assert res.status == "complete"
    assert [t["tool_name"] for t in res.tool_trace] == [
        "discover_files",
        "get_dependencies",
        "read_file_lines",
        "apply_code_output",
    ]
    assert "database.py" in captured_prompts[2]
    assert "calculate_attendance_percentage" in (tmp_path / "attendance.py").read_text(encoding="utf-8")


def test_6_create_new_file_when_appropriate(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()
    create_block = (
        "CREATE: invoice_pdf.py\n"
        "```python\n"
        "def render_invoice(order_id):\n"
        "    return f'PDF-{order_id}'\n"
        "```"
    )
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "discover_files", "arguments": {"query": "invoice pdf"}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": create_block}}),
        json.dumps({"action": "complete", "output": "Created invoice_pdf.py"}),
    ])

    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = agent.run_agentic_coding("Create PDF invoice generator", workspace_path=tmp_path)

    assert res.status == "complete"
    assert (tmp_path / "invoice_pdf.py").exists()


def test_7_8_9_self_correction_after_anchor_mismatch(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()
    captured_prompts = []

    bad_modify = (
        "MODIFY: attendance.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def non_existent_anchor():\n"
        "    pass\n"
        "===\n"
        "def non_existent_anchor():\n"
        "    return 1\n"
        ">>>REPLACE\n"
        "```"
    )
    fixed_modify = (
        "MODIFY: attendance.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def mark_attendance(student_id, present):\n"
        "    return True\n"
        "===\n"
        "def mark_attendance(student_id, present):\n"
        "    return bool(present)\n"
        ">>>REPLACE\n"
        "```"
    )
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": bad_modify}}),
        json.dumps({"action": "call_tool", "tool_name": "get_symbol_source", "arguments": {"file_path": "attendance.py", "symbol_name": "mark_attendance"}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": fixed_modify}}),
        json.dumps({"action": "complete", "output": "Corrected anchor and updated attendance.py"}),
    ])

    def fake_llm(sys_p, usr_p, timeout=None):
        captured_prompts.append(usr_p)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic_coding("Update mark_attendance", workspace_path=tmp_path)

    assert res.status == "complete"
    assert res.tool_trace[0]["ok"] is False
    assert "anchor not found" in captured_prompts[1]
    assert res.tool_trace[1]["tool_name"] == "get_symbol_source"
    assert res.tool_trace[2]["ok"] is True
    assert "bool(present)" in (tmp_path / "attendance.py").read_text(encoding="utf-8")


def test_10_11_duplicate_and_unsafe_or_invalid_syntax_blocked(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()

    # 10. Duplicate symbol rejected -> 11. Invalid syntax in MODIFY also rejected -> stops at max_consecutive_errors
    dup_create = (
        "CREATE: dup.py\n"
        "```python\n"
        "def mark_attendance(sid, p):\n    return False\n"
        "```"
    )
    bad_syntax_modify = (
        "MODIFY: attendance.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def mark_attendance(student_id, present):\n"
        "    return True\n"
        "===\n"
        "def mark_attendance(student_id, present:\n"
        "    return True\n"
        ">>>REPLACE\n"
        "```"
    )
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": dup_create}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": bad_syntax_modify}}),
    ])

    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = agent.run_agentic_coding("Add feature", workspace_path=tmp_path, max_consecutive_errors=2)

    assert res.status == "failed"
    assert res.tool_trace[0]["ok"] is False
    assert "Duplicate function 'mark_attendance'" in res.tool_trace[0]["error"]
    assert res.tool_trace[1]["ok"] is False
    assert not (tmp_path / "dup.py").exists()


def test_12_identical_failed_write_and_max_write_attempts_enforced(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()

    bad_modify = (
        "MODIFY: attendance.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "missing()\n"
        "===\n"
        "ok()\n"
        ">>>REPLACE\n"
        "```"
    )
    # Identical failed write repeated -> blocked on step 2 without re-executing tool
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": bad_modify}}),
    ):
        res_dup_write = agent.run_agentic_coding("Modify", workspace_path=tmp_path, max_consecutive_errors=2)
    assert res_dup_write.status == "failed"
    assert res_dup_write.tool_trace[1]["error_type"] == "duplicate_failed_write"

    # Different writes exceeding max_write_attempts=1
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": "CREATE: one.py\n```python\nx = 1\n```"}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": "CREATE: two.py\n```python\ny = 2\n```"}}),
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res_limit = agent.run_agentic_coding("Write two", workspace_path=tmp_path, max_write_attempts=1)
    assert res_limit.status == "failed"
    assert res_limit.error == "max_write_attempts_exceeded"
    assert (tmp_path / "one.py").exists()
    assert not (tmp_path / "two.py").exists()


def test_13_coding_agent_can_ask_user_for_clarification(tmp_path):
    _setup_project(tmp_path)
    agent = CodingAgent()
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({
            "action": "needs_input",
            "questions": ["Should attendance percentage round to 2 decimal places?"],
            "reason": "Rounding precision unspecified.",
        }),
    ):
        res = agent.run_agentic_coding("Add attendance percentage", workspace_path=tmp_path)
    assert res.status == "needs_input"
    assert "round to 2 decimal places" in res.questions[0]


def test_15_and_16_backward_compatibility_and_other_agents_unchanged():
    coding = CodingAgent()
    req = RequirementsAgent()
    tst = TestingAgent()

    with patch("backend.agents.base_agent.generate_response", return_value="FILE: main.py\n```python\nprint(1)\n```"):
        assert "FILE: main.py" in coding.run("Build CLI")

    with patch("backend.agents.base_agent.generate_response", return_value="SRS doc"):
        assert req.run("Idea") == "SRS doc"

    with patch("backend.agents.base_agent.generate_response", return_value="Test cases"):
        assert tst.run("Code") == "Test cases"
