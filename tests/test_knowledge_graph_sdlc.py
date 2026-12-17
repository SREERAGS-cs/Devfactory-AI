from unittest.mock import patch

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.knowledge_graph import KnowledgeGraph, agent_node_id, file_node_id, sdlc_node_id
from backend.tools.tool_registry import create_default_tool_registry


def test_1_to_9_full_workflow_sdlc_lifecycle_and_handoff_recording(tmp_path):
    (tmp_path / "calc.py").write_text("SECRET_SOURCE_MARKER = 123\ndef add(a, b):\n    return a - b\n", encoding="utf-8")
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    testing_results = iter([
        AgentResult(
            status="handoff",
            target_agent="Debugging Agent",
            target_stage="debugging",
            reason="test_add failed",
            tool_trace=[{
                "tool_name": "run_tests",
                "arguments": {"target_path": "test_calc.py"},
                "ok": True,
                "output_preview": '{"passed":false}',
            }],
        ),
        AgentResult(
            status="complete",
            output="All tests passed",
            tool_trace=[{
                "tool_name": "run_tests",
                "arguments": {"target_path": "test_calc.py"},
                "ok": True,
                "output_preview": '{"passed":true}',
            }],
        ),
    ])

    with (
        patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="SRS for calculator")),
        patch.object(factory.design_agent, "run_agentic_design", return_value=AgentResult(status="complete", output="Architecture for calc.py")),
        patch.object(
            factory.coding_agent,
            "run_agentic_coding",
            return_value=AgentResult(
                status="complete",
                output="Updated calc.py",
                tool_trace=[{"tool_name": "apply_code_output", "ok": True, "output_preview": '["File modified successfully: calc.py"]'}],
            ),
        ),
        patch.object(factory.testing_agent, "run_agentic_testing", side_effect=lambda *a, **kw: next(testing_results)),
        patch.object(
            factory.debugging_agent,
            "run_agentic_debugging",
            return_value=AgentResult(
                status="complete",
                output="Fixed calc.py",
                tool_trace=[
                    {"tool_name": "apply_code_output", "ok": True, "output_preview": '["File modified successfully: calc.py"]'},
                    {"tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}, "ok": True, "output_preview": '{"passed":true}'},
                ],
            ),
        ),
        patch.object(factory.documentation_agent, "run_agentic_documentation", return_value=AgentResult(status="complete", output="# Calc Docs")),
    ):
        res = factory.build_software("Build calculator")

    assert res["workflow_status"] == "completed"
    kg = KnowledgeGraph(tmp_path)

    # Check SDLC nodes & edges
    reqs = kg.get_nodes_by_type("requirement")
    dess = kg.get_nodes_by_type("design_decision")
    bugs = kg.get_nodes_by_type("bug")
    dbgs = kg.get_nodes_by_type("debug_finding")
    docs = kg.get_nodes_by_type("documentation")
    trs = kg.get_nodes_by_type("test_result")
    assert len(reqs) == 1 and len(dess) == 1 and len(bugs) == 1 and len(dbgs) == 1 and len(docs) == 1 and len(trs) == 1

    req_id = reqs[0]["id"]
    des_id = dess[0]["id"]
    bug_id = bugs[0]["id"]
    dbg_id = dbgs[0]["id"]
    doc_id = docs[0]["id"]

    assert any(e["target_id"] == des_id for e in kg.get_outgoing(req_id, relation="REALIZED_BY"))
    assert any(e["target_id"] == file_node_id("calc.py") for e in kg.get_outgoing(des_id, relation="IMPLEMENTED_IN"))
    assert any(e["target_id"] == req_id for e in kg.get_outgoing(file_node_id("calc.py"), relation="IMPLEMENTS"))
    assert any(e["target_id"] == bug_id for e in kg.get_outgoing(dbg_id, relation="RESOLVES"))
    assert any(e["target_id"] == req_id for e in kg.get_outgoing(doc_id, relation="DOCUMENTS"))
    assert any(
        e["target_id"] == agent_node_id("Debugging Agent")
        for e in kg.get_outgoing(agent_node_id("Testing Agent"), relation="HANDED_OFF_TO")
    )


def test_8_10_11_12_independent_session_isolation_duplicates_and_failed(tmp_path):
    (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
    factory = SoftwareFactory(workspace_path=str(tmp_path))

    # 8 & 10. Repeated execution in same session_key does not duplicate nodes/edges
    ctx_a = ProjectContext(initial_prompt="Task Alpha")
    with patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="SRS A")):
        factory.run_agent_task("requirements", "Task Alpha", project_context=ctx_a)
        factory.run_agent_task("requirements", "Task Alpha", project_context=ctx_a)

    # 11. Different prompt/session isolates nodes
    ctx_b = ProjectContext(initial_prompt="Task Beta")
    with patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="needs_input", questions=["What DB?"], reason="DB missing")):
        res_ni = factory.run_agent_task("requirements", "Task Beta", project_context=ctx_b)
    assert res_ni.status == "needs_input"

    # 12. Failed stage outcome recorded safely
    with patch.object(factory.coding_agent, "run_agentic_coding", return_value=AgentResult(status="failed", reason="Syntax error", error="syntax")):
        res_fail = factory.run_agent_task("coding", "Task Beta", project_context=ctx_b)
    assert res_fail.status == "failed"

    kg = KnowledgeGraph(tmp_path)
    reqs = kg.get_nodes_by_type("requirement")
    assert len(reqs) == 2
    statuses = {r["metadata"]["status"] for r in reqs}
    assert statuses == {"complete", "needs_input"}


def test_13_to_17_query_knowledge_graph_tool_filtering_caps_permissions_and_no_source_leak(tmp_path):
    (tmp_path / "secret_mod.py").write_text("TOP_SECRET_CODE_LINE = 'do_not_leak'\ndef fn():\n    return 1\n", encoding="utf-8")
    kg = KnowledgeGraph(tmp_path)
    kg.record_sdlc_event(
        session_key="s1",
        stage_key="requirements",
        agent_name="Requirements Agent",
        status="complete",
        summary="Build secret_mod feature",
    )
    kg.record_sdlc_event(
        session_key="s1",
        stage_key="coding",
        agent_name="Coding Agent",
        status="complete",
        summary="Implemented secret_mod.py",
        affected_files=["secret_mod.py"],
    )

    reg = create_default_tool_registry()
    # All 6 agents can call query_knowledge_graph
    for agent_name in (
        "Requirements Agent",
        "Design Agent",
        "Coding Agent",
        "Testing Agent",
        "Debugging Agent",
        "Documentation Agent",
    ):
        assert reg.is_authorized(agent_name, "query_knowledge_graph") is True
    assert reg.is_authorized("Requirements Agent", "apply_code_output") is False

    # Query by search term + relation filter
    q_res = reg.execute(
        "query_knowledge_graph",
        agent_name="Testing Agent",
        workspace_path=tmp_path,
        arguments={
            "query": "secret_mod",
            "relations": ["IMPLEMENTS"],
            "max_depth": 1,
            "max_nodes": 5,
            "max_edges": 5,
        },
    )
    assert q_res.ok is True
    assert len(q_res.output["nodes"]) <= 5
    assert all(e["relation"] == "IMPLEMENTS" for e in q_res.output["edges"])
    # No source-code leakage
    assert "TOP_SECRET_CODE_LINE" not in str(q_res.output)

    # Path/workspace validation: invalid workspace fails cleanly
    bad_ws = reg.execute(
        "query_knowledge_graph",
        agent_name="Testing Agent",
        workspace_path=tmp_path / "does_not_exist",
        arguments={"query": "anything"},
    )
    assert bad_ws.ok is False


def test_18_graph_recording_failure_does_not_corrupt_successful_agent(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with (
        patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="Valid SRS")),
        patch("backend.orchestrator.orchestrator.KnowledgeGraph.record_sdlc_event", side_effect=RuntimeError("Disk full")),
    ):
        res = factory.run_agent_task("requirements", "Build app")

    assert res.status == "complete"
    assert res.output == "Valid SRS"


def test_reg_1_2_3_resolves_requires_verified_test_pass(tmp_path):
    kg = KnowledgeGraph(tmp_path)
    kg.record_sdlc_event(
        session_key="s_dbg",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="test_add failed",
        test_info={"passed": False, "target_path": "test_calc.py"},
    )
    bugs = kg.get_nodes_by_type("bug")
    assert len(bugs) == 1
    bug_id = bugs[0]["id"]

    # 1. Debugging complete WITHOUT run_tests -> NO RESOLVES edge
    kg.record_sdlc_event(
        session_key="s_dbg",
        stage_key="debugging",
        agent_name="Debugging Agent",
        status="complete",
        summary="Claimed fixed without running tests",
        test_info=None,
    )
    dbg_id = sdlc_node_id("debug_finding", "s_dbg")
    assert kg.get_outgoing(dbg_id, relation="RESOLVES") == []
    assert kg.get_node(dbg_id)["metadata"]["verified"] is False
    assert kg.get_node(bug_id)["metadata"]["status"] == "open"

    # 3. Failed test evidence -> STILL NO RESOLVES edge
    kg.record_sdlc_event(
        session_key="s_dbg",
        stage_key="debugging",
        agent_name="Debugging Agent",
        status="complete",
        summary="Tried fix",
        test_info={"passed": False, "target_path": "test_calc.py"},
    )
    assert kg.get_outgoing(dbg_id, relation="RESOLVES") == []
    assert kg.get_node(bug_id)["metadata"]["status"] == "open"

    # 2. Successful test evidence -> creates RESOLVES edge and marks bug resolved
    kg.record_sdlc_event(
        session_key="s_dbg",
        stage_key="debugging",
        agent_name="Debugging Agent",
        status="complete",
        summary="Verified fix",
        test_info={"passed": True, "target_path": "test_calc.py"},
    )
    resolves = kg.get_outgoing(dbg_id, relation="RESOLVES")
    assert len(resolves) == 1 and resolves[0]["target_id"] == bug_id
    assert kg.get_node(dbg_id)["metadata"]["verified"] is True
    assert kg.get_node(bug_id)["metadata"]["status"] == "resolved"


def test_reg_4_5_6_testing_without_run_tests_and_no_unrelated_files(tmp_path):
    (tmp_path / "unrelated.py").write_text("def other(): pass\n", encoding="utf-8")
    (tmp_path / "calc.py").write_text("def add(a, b): return a - b\n", encoding="utf-8")
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    ctx = ProjectContext(initial_prompt="Test calc")
    ctx.clarified_stages = ["requirements", "design", "coding", "testing", "debugging", "documentation"]
    ctx.stage_statuses["requirements"] = "completed"
    ctx.stage_approvals["requirements"] = "approved"
    ctx.stage_statuses["design"] = "completed"
    ctx.stage_approvals["design"] = "approved"
    ctx.stage_statuses["coding"] = "completed"
    ctx.reviewed_stages = ["requirements", "design", "coding"]
    ctx.discovery_report = {"relevant_files": [{"path": "unrelated.py"}]}

    # 4. Testing completes WITHOUT calling run_tests -> no test_case / test_result fabricated
    with patch.object(
        factory.testing_agent,
        "run_agentic_testing",
        return_value=AgentResult(status="complete", output="Looks good"),
    ):
        factory.run_until_pause(ctx)
    kg = KnowledgeGraph(tmp_path)
    assert kg.get_nodes_by_type("test_result") == []
    assert kg.get_nodes_by_type("test_case") == []

    # 5 & 6. Actual failed run_tests -> records failure without attaching unrelated.py
    ctx.stage_statuses["testing"] = "waiting"
    with (
        patch.object(
            factory.testing_agent,
            "run_agentic_testing",
            return_value=AgentResult(
                status="handoff",
                target_stage="debugging",
                reason="test_add failed",
                tool_trace=[{"tool_name": "run_tests", "arguments": {"target_path": "test_calc.py"}, "ok": True, "output_preview": '{"passed":false}'}],
            ),
        ),
        patch.object(
            factory.debugging_agent,
            "run_agentic_debugging",
            return_value=AgentResult(status="failed", reason="Stop"),
        ),
    ):
        try:
            factory.run_until_pause(ctx)
        except RuntimeError:
            pass

    bugs = kg.get_nodes_by_type("bug")
    assert len(bugs) == 1
    found_in = [e["target_id"] for e in kg.get_outgoing(bugs[0]["id"], relation="FOUND_IN")]
    assert file_node_id("unrelated.py") not in found_in


def test_reg_7_8_multiple_distinct_bugs_preserved_and_idempotent(tmp_path):
    kg = KnowledgeGraph(tmp_path)
    # 7 & 8. Two distinct bugs in one session are both preserved; repeating same failure is idempotent
    for _ in range(2):
        kg.record_sdlc_event(
            session_key="s_multi",
            stage_key="testing",
            agent_name="Testing Agent",
            status="handoff",
            summary="AssertionError in test_add",
            test_info={"passed": False, "target_path": "test_calc.py"},
        )
    kg.record_sdlc_event(
        session_key="s_multi",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="ZeroDivisionError in test_div",
        test_info={"passed": False, "target_path": "test_div.py"},
    )
    bugs = kg.get_nodes_by_type("bug")
    assert len(bugs) == 2


def test_reg_9_10_legacy_workflow_records_without_fabricating_tests(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=False)
    with (
        patch.object(factory.requirements_agent, "run", return_value="Legacy SRS"),
        patch.object(factory.design_agent, "run", return_value="Legacy Design"),
        patch.object(factory.coding_agent, "run", return_value="FILE: main.py\n```python\nprint(1)\n```"),
        patch.object(factory.testing_agent, "run", return_value="Suggested test cases"),
        patch.object(factory.debugging_agent, "run", return_value="No bugs found"),
        patch.object(factory.documentation_agent, "run", return_value="# Legacy Docs"),
    ):
        res = factory.build_software("Build legacy app")

    assert res["requirements"] == "Legacy SRS"
    kg = KnowledgeGraph(tmp_path)
    assert len(kg.get_nodes_by_type("requirement")) == 1
    assert len(kg.get_nodes_by_type("design_decision")) == 1
    assert len(kg.get_nodes_by_type("documentation")) == 1
    assert any(e["target_id"] == kg.get_nodes_by_type("requirement")[0]["id"] for e in kg.get_outgoing(file_node_id("main.py"), relation="IMPLEMENTS"))
    # 10. Legacy execution has no run_tests evidence -> no fabricated test_result
    assert kg.get_nodes_by_type("test_result") == []


def test_reg_11_12_identical_independent_prompts_isolated_and_same_exec_idempotent(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path))

    # 11. Two separate run_agent_task calls with identical prompts and session_id=None create 2 distinct records
    with patch.object(
        factory.requirements_agent,
        "run_agentic_requirements",
        side_effect=[
            AgentResult(status="complete", output="SRS Run 1"),
            AgentResult(status="complete", output="SRS Run 2"),
        ],
    ):
        factory.run_agent_task("requirements", "Build app")
        factory.run_agent_task("requirements", "Build app")

    kg = KnowledgeGraph(tmp_path)
    reqs = kg.get_nodes_by_type("requirement")
    assert len(reqs) == 2

    # 12. Repeated recording within the SAME ProjectContext execution_id does not duplicate
    shared_ctx = ProjectContext(initial_prompt="Build app")
    with patch.object(
        factory.requirements_agent,
        "run_agentic_requirements",
        return_value=AgentResult(status="complete", output="SRS Updated"),
    ):
        factory.run_agent_task("requirements", "Build app", project_context=shared_ctx)
        factory.run_agent_task("requirements", "Build app", project_context=shared_ctx)
    assert len(kg.get_nodes_by_type("requirement")) == 3  # only 1 added for shared_ctx


def test_reg_13_same_file_identical_summary_across_cycles_creates_distinct_bugs(tmp_path):
    kg = KnowledgeGraph(tmp_path)

    # Cycle 0 failure in test_calc.py
    kg.record_sdlc_event(
        session_key="session_99",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="Tests failed",
        test_info={"passed": False, "target_path": "test_calc.py"},
        event_key="cycle_0",
    )
    # Repeat exact same failure in cycle 0 -> idempotent update (still 1 bug)
    kg.record_sdlc_event(
        session_key="session_99",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="Tests failed",
        test_info={"passed": False, "target_path": "test_calc.py"},
        event_key="cycle_0",
    )
    # Cycle 1 failure in SAME file with IDENTICAL summary -> distinct bug node
    kg.record_sdlc_event(
        session_key="session_99",
        stage_key="testing",
        agent_name="Testing Agent",
        status="handoff",
        summary="Tests failed",
        test_info={"passed": False, "target_path": "test_calc.py"},
        event_key="cycle_1",
    )

    bugs = kg.get_nodes_by_type("bug")
    assert len(bugs) == 2
    assert {b["metadata"]["event_key"] for b in bugs} == {"cycle_0", "cycle_1"}
