import sys
from unittest.mock import patch

import devfactory_cli
from backend.agents.agent_result import AgentResult
from backend.orchestrator.project_context import ProjectContext
from frontend import history_store
from frontend.execution_manager import run_single_agent_task


def test_ui_execution_layer_preserves_context_and_history(tmp_path):
    db_file = tmp_path / "hist.db"
    history_store.init_db(db_path=db_file)
    sid = history_store.create_build_session(str(tmp_path), "Existing build", db_path=db_file)

    existing_ctx = ProjectContext(initial_prompt="Existing build")
    existing_ctx.stage_statuses["requirements"] = "completed"
    existing_ctx.stage_outputs["requirements"] = "Approved SRS"
    existing_ctx.execution_trace.append({"transition": 1, "stage": "requirements", "status": "complete"})

    with (
        patch("frontend.execution_manager.save_project_context") as mock_save,
        patch(
            "backend.agents.testing_agent.TestingAgent.run_agentic_testing",
            return_value=AgentResult(
                status="handoff",
                target_agent="Debugging Agent",
                target_stage="debugging",
                reason="test_x failed",
                tool_trace=[{"tool_name": "run_tests", "ok": True}],
            ),
        ),
        patch(
            "backend.agents.debugging_agent.DebuggingAgent.run_agentic_debugging",
            side_effect=AssertionError("Target agent must not auto-execute on handoff"),
        ),
    ):
        res, updated_ctx = run_single_agent_task(
            str(tmp_path),
            "testing",
            "Run existing tests",
            project_context=existing_ctx,
            session_id=sid,
        )

    assert res.status == "handoff"
    assert res.target_stage == "debugging"
    assert updated_ctx.stage_outputs["requirements"] == "Approved SRS"
    assert len(updated_ctx.execution_trace) == 2
    assert mock_save.call_count == 1


def test_cli_independent_agent_complete_handoff_needs_input_failed(tmp_path, capsys):
    # Complete
    with (
        patch.object(sys, "argv", ["devfactory_cli.py", "--workspace", str(tmp_path), "--agent", "documentation", "--idea", "Document repo"]),
        patch(
            "backend.agents.documentation_agent.DocumentationAgent.run_agentic_documentation",
            return_value=AgentResult(status="complete", output="# README", tool_trace=[{"tool_name": "list_workspace_files", "ok": True}]),
        ),
        patch(
            "backend.agents.coding_agent.CodingAgent.run_agentic_coding",
            side_effect=AssertionError("Other agents must not run"),
        ),
    ):
        devfactory_cli.main()
    out = capsys.readouterr().out
    assert "COMPLETE" in out
    assert "# README" in out
    assert "Tools executed: 1" in out

    # Handoff displayed without auto-executing target
    with (
        patch.object(sys, "argv", ["devfactory_cli.py", "--workspace", str(tmp_path), "--agent", "testing", "--idea", "Verify"]),
        patch(
            "backend.agents.testing_agent.TestingAgent.run_agentic_testing",
            return_value=AgentResult(status="handoff", target_agent="Debugging Agent", target_stage="debugging", reason="Failure in test_calc"),
        ),
        patch(
            "backend.agents.debugging_agent.DebuggingAgent.run_agentic_debugging",
            side_effect=AssertionError("Must not auto-execute handoff"),
        ),
    ):
        devfactory_cli.main()
    out_ho = capsys.readouterr().out
    assert "HANDOFF" in out_ho
    assert "Suggested handoff: Debugging Agent" in out_ho

    # needs_input & failed
    with (
        patch.object(sys, "argv", ["devfactory_cli.py", "--workspace", str(tmp_path), "--agent", "requirements", "--idea", "Build"]),
        patch(
            "backend.agents.requirements_agent.RequirementsAgent.run_agentic_requirements",
            return_value=AgentResult(status="needs_input", questions=["Which roles?"], reason="Missing roles"),
        ),
    ):
        devfactory_cli.main()
    out_ni = capsys.readouterr().out
    assert "NEEDS_INPUT" in out_ni
    assert "Which roles?" in out_ni

    with (
        patch.object(sys, "argv", ["devfactory_cli.py", "--workspace", str(tmp_path), "--agent", "coding", "--idea", "Fix"]),
        patch(
            "backend.agents.coding_agent.CodingAgent.run_agentic_coding",
            return_value=AgentResult(status="failed", reason="Max steps exceeded", error="max_steps_exceeded"),
        ),
    ):
        devfactory_cli.main()
    out_fail = capsys.readouterr().out
    assert "FAILED" in out_fail
    assert "Max steps exceeded" in out_fail
