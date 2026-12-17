from unittest.mock import patch
import pytest

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import RoutingError, SoftwareFactory
from backend.orchestrator.project_context import ProjectContext


def test_1_2_3_4_all_six_agents_independently_invokable_without_upstream(tmp_path):
    (tmp_path / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    factory = SoftwareFactory(workspace_path=str(tmp_path))

    # Stage names & agent names resolve correctly
    assert factory.resolve_stage_or_agent("requirements") == "requirements"
    assert factory.resolve_stage_or_agent("Requirements Agent") == "requirements"
    assert factory.resolve_stage_or_agent("DesignAgent") == "design"
    assert factory.resolve_stage_or_agent("Documentation Agent") == "documentation"

    with pytest.raises(RoutingError):
        factory.resolve_stage_or_agent("NonExistentAgent")

    # Invoke DocumentationAgent alone without any prior stage outputs; other agents must NOT run
    with (
        patch.object(factory.requirements_agent, "run_agentic_requirements", side_effect=AssertionError("Must not run")),
        patch.object(factory.design_agent, "run_agentic_design", side_effect=AssertionError("Must not run")),
        patch.object(factory.coding_agent, "run_agentic_coding", side_effect=AssertionError("Must not run")),
        patch.object(factory.testing_agent, "run_agentic_testing", side_effect=AssertionError("Must not run")),
        patch.object(factory.debugging_agent, "run_agentic_debugging", side_effect=AssertionError("Must not run")),
        patch.object(factory.documentation_agent, "run_agentic_documentation", return_value=AgentResult(status="complete", output="# Docs")) as doc_mock,
    ):
        res = factory.run_agent_task("Documentation Agent", "Document app.py")

    assert res.status == "complete"
    assert res.output == "# Docs"
    ctx_passed = doc_mock.call_args.kwargs["context"]
    assert ctx_passed["workspace_available"] is True
    assert ctx_passed["available_upstream_stages"] == []

    # Invoke each remaining agent independently
    with patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="SRS")):
        assert factory.run_agent_task("requirements", "Gather SRS").output == "SRS"
    with patch.object(factory.design_agent, "run_agentic_design", return_value=AgentResult(status="complete", output="Design")):
        assert factory.run_agent_task("Design Agent", "Design module").output == "Design"
    with patch.object(factory.coding_agent, "run_agentic_coding", return_value=AgentResult(status="complete", output="Code")):
        assert factory.run_agent_task("coding", "Implement feature").output == "Code"
    with patch.object(factory.testing_agent, "run_agentic_testing", return_value=AgentResult(status="complete", output="Tests OK")):
        assert factory.run_agent_task("TestingAgent", "Run tests").output == "Tests OK"
    with patch.object(factory.debugging_agent, "run_agentic_debugging", return_value=AgentResult(status="complete", output="Fixed")):
        assert factory.run_agent_task("debugging", "Fix bug").output == "Fixed"


def test_5_6_7_8_9_needs_input_handoff_no_auto_exec_failed_trace_and_context_preserved(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path))
    existing_ctx = ProjectContext(initial_prompt="Existing project")
    existing_ctx.stage_outputs["requirements"] = "Approved SRS"
    existing_ctx.stage_statuses["requirements"] = "completed"
    existing_ctx.stage_approvals["requirements"] = "approved"

    # 5. needs_input returned & trace updated
    with patch.object(
        factory.design_agent,
        "run_agentic_design",
        return_value=AgentResult(status="needs_input", questions=["SQLite or Postgres?"], reason="DB choice"),
    ):
        res_ni = factory.run_agent_task("design", "Design storage", project_context=existing_ctx)
    assert res_ni.status == "needs_input"
    assert existing_ctx.stage_outputs["requirements"] == "Approved SRS"
    assert existing_ctx.execution_trace[-1]["stage"] == "design"

    # 6. handoff returned WITHOUT automatically executing DebuggingAgent
    with (
        patch.object(
            factory.testing_agent,
            "run_agentic_testing",
            return_value=AgentResult(status="handoff", target_agent="Debugging Agent", target_stage="debugging", reason="Test failed"),
        ),
        patch.object(factory.debugging_agent, "run_agentic_debugging", side_effect=AssertionError("Must not auto-execute handoff")),
    ):
        res_ho = factory.run_agent_task("testing", "Verify tests", project_context=existing_ctx)
    assert res_ho.status == "handoff"
    assert res_ho.target_stage == "debugging"
    assert existing_ctx.handoff_context["target_stage"] == "debugging"

    # 7. failed handled safely
    with patch.object(
        factory.debugging_agent,
        "run_agentic_debugging",
        return_value=AgentResult(status="failed", reason="Cannot reproduce", error="no_repro"),
    ):
        res_fail = factory.run_agent_task("debugging", "Debug issue", project_context=existing_ctx)
    assert res_fail.status == "failed"
    assert existing_ctx.stage_statuses["debugging"] == "failed"
    assert existing_ctx.execution_trace[-1]["status"] == "failed"


def test_10_and_11_approval_gates_and_legacy_execution_preserved(tmp_path):
    factory_legacy = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=False)
    ctx = ProjectContext(initial_prompt="Build calculator")
    ctx.clarified_stages = ["requirements"]
    with patch.object(factory_legacy.requirements_agent, "run", return_value="Legacy SRS"):
        outcome = factory_legacy.run_until_pause(ctx)
    assert outcome == "awaiting_approval"
    assert ctx.pending_approval["stage"] == "requirements"
    assert ctx.stage_outputs["requirements"] == "Legacy SRS"
