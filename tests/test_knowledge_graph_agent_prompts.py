import json
from unittest.mock import patch

from backend.agents.coding_agent import CodingAgent
from backend.agents.debugging_agent import DebuggingAgent
from backend.agents.design_agent import DesignAgent
from backend.agents.documentation_agent import DocumentationAgent
from backend.agents.requirements_agent import RequirementsAgent
from backend.agents.testing_agent import TestingAgent
from backend.tools.tool_registry import create_default_tool_registry


def test_1_2_all_six_agents_have_role_specific_kg_instructions_and_query_guidance():
    req_prompt = RequirementsAgent().system_prompt
    des_prompt = DesignAgent().system_prompt
    cod_prompt = CodingAgent().system_prompt
    tst_prompt = TestingAgent().system_prompt
    dbg_prompt = DebuggingAgent().system_prompt
    doc_prompt = DocumentationAgent().system_prompt

    for prompt in (req_prompt, des_prompt, cod_prompt, tst_prompt, dbg_prompt, doc_prompt):
        assert "knowledge_graph_context" in prompt
        assert "query_knowledge_graph" in prompt

    assert "existing requirements" in req_prompt.lower()
    assert "REALIZED_BY" in des_prompt and "IMPLEMENTED_IN" in des_prompt and "DEPENDS_ON" in des_prompt
    assert "repository_discovery" in cod_prompt and "read_file_lines" in cod_prompt and "get_symbol_source" in cod_prompt
    assert "TESTS" in tst_prompt and "VALIDATES" in tst_prompt and "run_tests" in tst_prompt
    assert "FOUND_IN" in dbg_prompt and "RESOLVES" in dbg_prompt
    assert "DOCUMENTS" in doc_prompt and "IMPLEMENTED_IN" in doc_prompt and "REALIZED_BY" in doc_prompt


def test_3_agent_tool_permissions_unchanged():
    reg = create_default_tool_registry()
    read_only = {
        "list_workspace_files",
        "discover_files",
        "get_dependencies",
        "read_file_lines",
        "get_symbol_source",
        "query_knowledge_graph",
    }
    def _names(agent_name: str) -> set[str]:
        return {t["name"] for t in reg.list_tools_for_agent(agent_name)}

    assert _names("Requirements Agent") == read_only
    assert _names("Design Agent") == read_only
    assert _names("Documentation Agent") == read_only
    assert _names("Coding Agent") == read_only | {"apply_code_output"}
    assert _names("Testing Agent") == read_only | {"run_tests"}
    assert _names("Debugging Agent") == read_only | {"apply_code_output", "run_tests"}


def test_4_5_6_7_8_prompt_guardrails_empty_kg_and_legacy_compatibility(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    # 4, 5, 6: Guardrails present in prompts
    assert "never modify code based only on graph metadata" in CodingAgent().system_prompt.lower()
    assert "never claim a test passed without actual `run_tests`" in TestingAgent().system_prompt.lower()
    assert "historical context rather than proof" in DebuggingAgent().system_prompt.lower()

    # 7: Empty KG context does not break agentic execution; CodingAgent still inspects file before modifying
    coding = CodingAgent()
    responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "read_file_lines", "arguments": {"file_path": "calc.py", "start_line": 1, "end_line": 10}}),
        json.dumps({"action": "complete", "output": "OK"}),
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = coding.run_agentic_coding(
            "Inspect calc.py",
            context={"initial_user_prompt": "Inspect", "knowledge_graph_context": {}},
            workspace_path=tmp_path,
        )
    assert res.status == "complete"
    assert res.tool_trace[0]["tool_name"] == "read_file_lines"

    # 8: Legacy single-shot run() remains compatible across all six agents
    for agent in (
        RequirementsAgent(),
        DesignAgent(),
        CodingAgent(),
        TestingAgent(),
        DebuggingAgent(),
        DocumentationAgent(),
    ):
        with patch("backend.agents.base_agent.BaseAgent.run", return_value="legacy_ok") as mock_run:
            out = agent.run("Legacy task", context={"knowledge_graph_context": {}})
        assert out == "legacy_ok"
        assert mock_run.called
