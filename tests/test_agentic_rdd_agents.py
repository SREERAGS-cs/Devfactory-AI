import json
from unittest.mock import patch

from backend.agents.design_agent import DesignAgent
from backend.agents.documentation_agent import DocumentationAgent
from backend.agents.requirements_agent import RequirementsAgent
from backend.tools.tool_registry import create_default_tool_registry


def _setup_existing_repo(tmp_path):
    (tmp_path / "db.py").write_text("def connect():\n    return 'sqlite:///app.db'\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("from db import connect\ndef main():\n    return connect()\n", encoding="utf-8")


def test_requirements_agent_inspects_workspace_and_can_request_clarification(tmp_path):
    _setup_existing_repo(tmp_path)
    agent = RequirementsAgent()

    # Inspects workspace and completes SRS
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "list_workspace_files", "arguments": {}}),
        json.dumps({"action": "complete", "output": "## SRS\nExtend app.py and db.py with attendance tracking."}),
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = agent.run_agentic_requirements("Add attendance tracking", workspace_path=tmp_path)
    assert res.status == "complete"
    assert res.tool_trace[0]["tool_name"] == "list_workspace_files"
    assert "app.py" in res.tool_trace[0]["output_preview"]

    # Missing essential info -> needs_input
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({"action": "needs_input", "questions": ["Which user roles are required?"], "reason": "Roles missing"}),
    ):
        res_clar = agent.run_agentic_requirements("Build portal", workspace_path=tmp_path)
    assert res_clar.status == "needs_input"
    assert res_clar.questions == ["Which user roles are required?"]


def test_design_agent_inspects_dependencies_without_prior_requirements(tmp_path):
    _setup_existing_repo(tmp_path)
    agent = DesignAgent()
    captured = []
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "get_dependencies", "arguments": {"file_path": "app.py"}}),
        json.dumps({"action": "complete", "output": "## Architecture\nExtend app.py -> db.py cleanly."}),
    ])

    def fake_llm(s, u, timeout=None):
        captured.append(u)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic_design("Design attendance module", context={}, workspace_path=tmp_path)

    assert res.status == "complete"
    assert res.tool_trace[0]["tool_name"] == "get_dependencies"
    assert "db.py" in captured[1]


def test_documentation_agent_inspects_codebase_without_upstream_outputs(tmp_path):
    _setup_existing_repo(tmp_path)
    agent = DocumentationAgent()
    captured = []
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "list_workspace_files", "arguments": {}}),
        json.dumps({"action": "call_tool", "tool_name": "read_file_lines", "arguments": {"file_path": "app.py", "start_line": 1, "end_line": 10}}),
        json.dumps({"action": "complete", "output": "# Project Docs\nEntry point: `app.py`."}),
    ])

    def fake_llm(s, u, timeout=None):
        captured.append(u)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic_documentation("Generate project documentation", context={}, workspace_path=tmp_path)

    assert res.status == "complete"
    assert [t["tool_name"] for t in res.tool_trace] == ["list_workspace_files", "read_file_lines"]
    assert "def main():" in captured[2]


def test_rdd_agents_cannot_write_or_run_tests_and_preserve_run(tmp_path):
    _setup_existing_repo(tmp_path)
    reg = create_default_tool_registry()
    for agent_name in ("Requirements Agent", "Design Agent", "Documentation Agent"):
        assert reg.is_authorized(agent_name, "list_workspace_files") is True
        assert reg.is_authorized(agent_name, "apply_code_output") is False
        assert reg.is_authorized(agent_name, "run_tests") is False

    req = RequirementsAgent()
    des = DesignAgent()
    doc = DocumentationAgent()
    with patch("backend.agents.base_agent.generate_response", return_value="legacy-ok"):
        assert req.run("Idea") == "legacy-ok"
        assert des.run("Design") == "legacy-ok"
        assert doc.run("Docs") == "legacy-ok"
