import json
from unittest.mock import patch

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.knowledge_graph import KnowledgeGraph
from backend.services.repository_discovery import RepositoryInspector
from backend.tools.tool_registry import create_default_tool_registry


def _seed_e2e_workspace(tmp_path):
    (tmp_path / "helpers.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "calc.py").write_text(
        "from helpers import helper\n"
        "SECRET_SOURCE_CODE = 'never_in_kg'\n"
        "def add(a, b):\n"
        "    return a + b + helper()\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(1, 2) == 4\n",
        encoding="utf-8",
    )

    RepositoryInspector().inspect(tmp_path)
    kg = KnowledgeGraph(tmp_path)
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="requirements",
        agent_name="Requirements Agent",
        status="complete",
        summary="Support calculator addition with helper",
    )
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="design",
        agent_name="Design Agent",
        status="complete",
        summary="Modular calc.py depending on helpers.py",
    )
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="coding",
        agent_name="Coding Agent",
        status="complete",
        summary="Implemented add() in calc.py",
        affected_files=["calc.py"],
    )
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="Historical test_add failure",
        affected_files=["calc.py"],
        test_info={"passed": False, "target_path": "test_calc.py"},
    )
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="debugging",
        agent_name="Debugging Agent",
        status="complete",
        summary="Historical fix for add()",
        affected_files=["calc.py"],
        test_info={"passed": True, "target_path": "test_calc.py"},
    )
    kg.record_sdlc_event(
        session_key="hist-s1",
        stage_key="documentation",
        agent_name="Documentation Agent",
        status="complete",
        summary="Documented calc.py addition feature",
        affected_files=["calc.py"],
    )
    return kg


def test_e2e_all_six_agents_context_flow_and_real_query_tool_execution(tmp_path):
    _seed_e2e_workspace(tmp_path)
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    stage_queries = {
        "requirements": {"node_types": ["requirement"], "query": "calculator"},
        "design": {"node_types": ["design_decision", "module"], "relations": ["REALIZED_BY", "DEPENDS_ON"]},
        "coding": {"node_types": ["requirement", "design_decision", "bug", "file"], "query": "calc"},
        "testing": {"node_types": ["test_case", "test_result"], "relations": ["TESTS", "VALIDATES"]},
        "debugging": {"node_types": ["bug", "debug_finding"], "relations": ["FOUND_IN", "RESOLVES"]},
        "documentation": {"node_types": ["documentation", "requirement", "file"], "relations": ["DOCUMENTS", "IMPLEMENTED_IN"]},
    }

    for stage, q_args in stage_queries.items():
        captured_prompts = []
        ctx = ProjectContext(initial_prompt="Extend calculator module", created_files=["calc.py"])

        steps = [
            json.dumps({"action": "call_tool", "tool_name": "query_knowledge_graph", "arguments": q_args}),
        ]
        if stage == "coding":
            steps.append(
                json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "read_file_lines",
                        "arguments": {"file_path": "calc.py", "start_line": 1, "end_line": 10},
                    }
                )
            )
        steps.append(json.dumps({"action": "complete", "output": f"{stage} completed using KG observation"}))
        responses = iter(steps)

        def fake_llm(sys_p, usr_p, timeout=None):
            captured_prompts.append((sys_p, usr_p))
            return next(responses)

        with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
            res = factory.run_agent_task(stage, f"Run {stage} task", project_context=ctx)

        assert res.status == "complete"
        assert res.tool_trace[0]["tool_name"] == "query_knowledge_graph"
        assert res.tool_trace[0]["ok"] is True

        initial_usr = captured_prompts[0][1]
        obs_usr = captured_prompts[1][1]
        assert "knowledge_graph_context" in initial_usr
        assert "query_knowledge_graph" in initial_usr
        assert "SECRET_SOURCE_CODE" not in initial_usr
        assert "SECRET_SOURCE_CODE" not in obs_usr

        if stage == "coding":
            assert "repository_discovery" in initial_usr
            assert res.tool_trace[1]["tool_name"] == "read_file_lines"
            assert res.tool_trace[1]["ok"] is True
        if stage == "testing":
            assert "test_case" in obs_usr or "test_result" in obs_usr
        if stage == "debugging":
            assert "RESOLVES" in obs_usr or "bug:" in obs_usr


def test_e2e_lifecycle_recording_requires_real_run_tests_and_is_idempotent(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")

    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    ctx = ProjectContext(initial_prompt="Fix add", created_files=["calc.py"])
    kg = KnowledgeGraph(tmp_path)

    # 1. TestingAgent completing WITHOUT run_tests must NOT fabricate test_result
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({"action": "complete", "output": "Looks fine"}),
    ):
        res_no_test = factory.run_agent_task("testing", "Check tests", project_context=ctx)
    assert res_no_test.status == "complete"
    assert kg.query(node_types=["test_result"])["nodes"] == []

    # 2. TestingAgent running real failing pytest records test_result(passed=False) and bug FOUND_IN calc.py
    test_responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}}),
        json.dumps({"action": "handoff", "target_stage": "debugging", "reason": "test_add failed", "output": "AssertionError"}),
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(test_responses)):
        res_fail = factory.run_agent_task("testing", "Run pytest", project_context=ctx)
    assert res_fail.status == "handoff"
    assert len(kg.query(node_types=["test_result"])["nodes"]) == 1
    assert len(kg.query(node_types=["bug"])["nodes"]) == 1

    # 3. DebuggingAgent completing WITHOUT run_tests must NOT create RESOLVES
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({"action": "complete", "output": "Claimed fixed without test"}),
    ):
        factory.run_agent_task("debugging", "Fix add", project_context=ctx)
    bug_id = kg.query(node_types=["bug"])["nodes"][0]["id"]
    assert not any(e["relation"] == "RESOLVES" for e in kg.get_incoming(bug_id))

    # 4. DebuggingAgent fixes calc.py and runs real passing pytest -> creates RESOLVES
    (tmp_path / "calc.py").write_text("# fixed\ndef add(a, b):\n    return a + b\n", encoding="utf-8")
    dbg_responses = iter([
        json.dumps({"action": "call_tool", "tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}}),
        json.dumps({"action": "complete", "output": "Verified fix with pytest"}),
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(dbg_responses)):
        res_dbg = factory.run_agent_task("debugging", "Verify fix", project_context=ctx)
    assert res_dbg.status == "complete"
    assert any(e["relation"] == "RESOLVES" for e in kg.get_incoming(bug_id))

    # 5. Repeated recording of same event remains idempotent
    before_nodes = len(kg.query(node_types=["bug"])["nodes"])
    for _ in range(2):
        kg.record_sdlc_event(
            session_key="s-idem",
            stage_key="testing",
            agent_name="Testing Agent",
            status="handoff",
            summary="AssertionError",
            error="test_add failed",
            affected_files=["calc.py"],
            test_info={"passed": False, "target_path": "test_calc.py", "event_key": "cycle_0"},
        )
    assert len(kg.query(node_types=["bug"])["nodes"]) == before_nodes + 1


def test_e2e_empty_corrupt_legacy_and_bounded_metadata_safety(tmp_path):
    (tmp_path / "app.py").write_text("SECRET_BODY = 'x'\ndef run_app():\n    return 1\n", encoding="utf-8")

    # 1. Empty graph does not break execution or create DB prematurely
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value=json.dumps({"action": "complete", "output": "OK"}),
    ):
        res_empty = factory.run_agent_task("requirements", "Analyze app")
    assert res_empty.status == "complete"

    # 2. Corrupt DB does not interrupt agentic execution; repository_discovery remains intact
    dev_dir = tmp_path / ".devfactory"
    dev_dir.mkdir(exist_ok=True)
    (dev_dir / "repo_index.db").write_bytes(b"corrupt sqlite header")
    captured = {}

    def spy_coding(task, context=None, **kwargs):
        captured["ctx"] = context
        return AgentResult(status="complete", output="Done")

    with (
        patch("backend.orchestrator.orchestrator.KnowledgeGraph.build_stage_summary", side_effect=RuntimeError("corrupt db")),
        patch.object(factory.coding_agent, "run_agentic_coding", side_effect=spy_coding),
    ):
        res_corrupt = factory.run_agent_task("coding", "Update run_app")
    assert res_corrupt.status == "complete"
    assert "knowledge_graph_context" not in captured["ctx"]
    assert "repository_discovery" in captured["ctx"]

    # 3. Legacy non-agentic execution remains functional
    legacy_factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=False)
    with patch("backend.agents.base_agent.generate_response", return_value="FILE: main.py\n```python\nprint(1)\n```"):
        legacy_out = legacy_factory.build_software("Build CLI")
    assert "requirements" in legacy_out and "created_files" in legacy_out

    # 4. ToolRegistry query_knowledge_graph remains bounded and metadata-only
    reg = create_default_tool_registry()
    obs = reg.execute(
        "query_knowledge_graph",
        agent_name="Testing Agent",
        workspace_path=tmp_path,
        arguments={"query": "", "max_nodes": 500, "max_edges": 500},
    )
    assert obs.ok is True
    assert "SECRET_BODY" not in str(obs.output)
    assert len(obs.output["nodes"]) <= 50
