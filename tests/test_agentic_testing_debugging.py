import json
import subprocess
from unittest.mock import patch

import pytest

from backend.agents.debugging_agent import DebuggingAgent
from backend.agents.testing_agent import TestingAgent
from backend.services.test_runner import run_workspace_tests
from backend.tools.tool_registry import create_default_tool_registry


def _setup_buggy_project(tmp_path):
    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n"
        "    return a - b  # bug\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )


def test_run_workspace_tests_pass_fail_path_traversal_and_timeout(tmp_path):
    _setup_buggy_project(tmp_path)

    # Failing test
    fail_res = run_workspace_tests(tmp_path, target_path="test_calc.py")
    assert fail_res["passed"] is False
    assert fail_res["exit_code"] != 0
    assert fail_res["timed_out"] is False

    # Fix and pass
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    pass_res = run_workspace_tests(tmp_path, target_path="test_calc.py")
    assert pass_res["passed"] is True
    assert pass_res["exit_code"] == 0

    # Path traversal rejected
    with pytest.raises(ValueError, match="Invalid file path"):
        run_workspace_tests(tmp_path, target_path="../outside.py")

    # Missing target rejected
    with pytest.raises(FileNotFoundError, match="Test target not found"):
        run_workspace_tests(tmp_path, target_path="no_such_test.py")

    # Timeout handled cleanly
    with patch(
        "backend.services.test_runner.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["pytest"], timeout=2.0),
    ):
        to_res = run_workspace_tests(tmp_path, timeout_seconds=2.0)
    assert to_res["passed"] is False
    assert to_res["timed_out"] is True
    assert "Timed out" in to_res["summary"]


def test_tool_registry_permissions_for_testing_and_debugging(tmp_path):
    _setup_buggy_project(tmp_path)
    reg = create_default_tool_registry()

    assert reg.is_authorized("Testing Agent", "run_tests") is True
    assert reg.is_authorized("Testing Agent", "apply_code_output") is False
    assert reg.is_authorized("Debugging Agent", "run_tests") is True
    assert reg.is_authorized("Debugging Agent", "apply_code_output") is True
    assert reg.is_authorized("Requirements Agent", "run_tests") is False


def test_testing_agent_run_tests_and_handoff_on_failure(tmp_path):
    _setup_buggy_project(tmp_path)
    agent = TestingAgent()
    captured = []
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}}),
        json.dumps({
            "action": "handoff",
            "target_agent": "Debugging Agent",
            "target_stage": "debugging",
            "reason": "test_add failed: 2 - 3 != 5",
        }),
    ])

    def fake_llm(sys_p, usr_p, timeout=None):
        captured.append(usr_p)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic_testing("Verify calc tests", workspace_path=tmp_path)

    assert res.status == "handoff"
    assert res.target_agent == "Debugging Agent"
    assert res.target_stage == "debugging"
    assert res.tool_trace[0]["tool_name"] == "run_tests"
    assert "Tests failed" in captured[1]
    assert "assert -1 == 5" in captured[1]


def test_debugging_agent_inspects_fixes_and_verifies_with_run_tests(tmp_path):
    _setup_buggy_project(tmp_path)
    agent = DebuggingAgent()
    fix_block = (
        "MODIFY: calc.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def add(a, b):\n"
        "    return a - b  # bug\n"
        "===\n"
        "def add(a, b):\n"
        "    return a + b\n"
        ">>>REPLACE\n"
        "```"
    )
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "read_file_lines", "arguments": {"file_path": "calc.py", "start_line": 1, "end_line": 5}}),
        json.dumps({"action": "call_tool", "tool_name": "apply_code_output", "arguments": {"code_output": fix_block}}),
        json.dumps({"action": "call_tool", "tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}}),
        json.dumps({"action": "complete", "output": "Fixed subtraction bug in calc.py; test_calc.py passed."}),
    ])

    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = agent.run_agentic_debugging("Fix failing test_add", workspace_path=tmp_path)

    assert res.status == "complete"
    assert [t["tool_name"] for t in res.tool_trace] == ["read_file_lines", "apply_code_output", "run_tests"]
    assert res.tool_trace[2]["ok"] is True
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_backward_compatibility_of_testing_and_debugging_run():
    t = TestingAgent()
    d = DebuggingAgent()
    with patch("backend.agents.base_agent.generate_response", return_value="single-shot"):
        assert t.run("Test") == "single-shot"
        assert d.run("Debug") == "single-shot"
