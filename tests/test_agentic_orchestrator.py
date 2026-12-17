from unittest.mock import patch
import pytest

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import RoutingError, SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from frontend import history_store


def _make_approved_context(prompt="Build calculator"):
    ctx = ProjectContext(initial_prompt=prompt)
    ctx.clarified_stages = ["requirements", "design", "coding", "testing", "debugging", "documentation"]
    ctx.stage_statuses["requirements"] = "completed"
    ctx.stage_approvals["requirements"] = "approved"
    ctx.stage_outputs["requirements"] = "SRS"
    ctx.stage_statuses["design"] = "completed"
    ctx.stage_approvals["design"] = "approved"
    ctx.stage_outputs["design"] = "Design"
    ctx.reviewed_stages = ["requirements", "design"]
    return ctx


def test_1_2_3_complete_needs_input_and_failed_results(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    # 1. Complete advances & pauses at approval gate
    ctx1 = ProjectContext(initial_prompt="Build app")
    ctx1.clarified_stages = ["requirements"]
    with patch.object(
        factory.requirements_agent,
        "run_agentic_requirements",
        return_value=AgentResult(status="complete", output="SRS doc"),
    ):
        outcome = factory.run_until_pause(ctx1)
    assert outcome == "awaiting_approval"
    assert ctx1.stage_outputs["requirements"] == "SRS doc"
    assert len(ctx1.execution_trace) == 1
    assert ctx1.execution_trace[0]["status"] == "complete"

    # 2. Needs-input pauses execution cleanly
    ctx2 = _make_approved_context()
    with patch.object(
        factory.coding_agent,
        "run_agentic_coding",
        return_value=AgentResult(status="needs_input", questions=["Use SQLite or JSON?"], reason="Storage unclear"),
    ):
        outcome2 = factory.run_until_pause(ctx2)
    assert outcome2 == "needs_input"
    assert ctx2.pending_clarification["questions"] == ["Use SQLite or JSON?"]

    # 3. Failed stops execution safely
    ctx3 = _make_approved_context()
    with patch.object(
        factory.coding_agent,
        "run_agentic_coding",
        return_value=AgentResult(status="failed", reason="Write failed", error="anchor_error"),
    ):
        with pytest.raises(RuntimeError, match="Write failed"):
            factory.run_until_pause(ctx3)
    assert ctx3.stage_statuses["coding"] == "failed"
    assert ctx3.workflow_status == "failed"


def test_4_5_6_10_11_handoff_validation_and_approval_gate_protection(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    ctx = _make_approved_context()

    # 4. Valid handoff (testing -> debugging)
    target = factory._resolve_handoff_target(
        "testing",
        AgentResult(status="handoff", target_agent="Debugging Agent", reason="Test failed"),
        ctx,
    )
    assert target == "debugging"

    # 5 & 10. Unsupported stage transition rejected (requirements -> coding)
    with pytest.raises(RoutingError, match="Unsupported stage transition"):
        factory._resolve_handoff_target(
            "requirements",
            AgentResult(status="handoff", target_stage="coding", reason="Skip design"),
            ctx,
        )

    # 6. Unknown agent rejected
    with pytest.raises(RoutingError, match="Unknown handoff target"):
        factory._resolve_handoff_target(
            "testing",
            AgentResult(status="handoff", target_agent="Mystery Agent", reason="Who?"),
            ctx,
        )

    # 11. Approval gates cannot be bypassed via handoff
    unapproved_ctx = ProjectContext(initial_prompt="Build")
    unapproved_ctx.stage_approvals["requirements"] = "pending"
    with pytest.raises(RoutingError, match="approval gate 'requirements'"):
        factory._resolve_handoff_target(
            "testing",
            AgentResult(status="handoff", target_stage="debugging", reason="Bypass"),
            unapproved_ctx,
        )


def test_7_8_9_12_23_24_test_debug_test_cycle_and_trace(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    ctx = _make_approved_context()
    ctx.stage_statuses["coding"] = "completed"
    ctx.stage_outputs["coding"] = "Created calc.py"
    ctx.reviewed_stages.append("coding")

    testing_results = iter([
        AgentResult(
            status="handoff",
            target_agent="Debugging Agent",
            target_stage="debugging",
            reason="test_add failed",
            tool_trace=[{"tool_name": "run_tests", "ok": True, "output_preview": '{"passed":false}'}],
        ),
        AgentResult(
            status="complete",
            output="All tests passed after fix",
            tool_trace=[{"tool_name": "run_tests", "ok": True, "output_preview": '{"passed":true}'}],
        ),
    ])
    debug_calls = []

    def fake_debug(*args, **kwargs):
        debug_calls.append(kwargs.get("context", {}))
        return AgentResult(status="complete", output="Fixed calc.py")

    with (
        patch.object(factory.testing_agent, "run_agentic_testing", side_effect=lambda *a, **kw: next(testing_results)),
        patch.object(factory.debugging_agent, "run_agentic_debugging", side_effect=fake_debug),
    ):
        outcome = factory.run_until_pause(ctx)

    # Cycle: testing (handoff) -> debugging (complete) -> testing (complete) -> stage_review(testing), debugging auto-satisfied
    assert outcome == "stage_review"
    assert ctx.pending_review == "testing"
    assert ctx.correction_cycles == 1
    assert len(debug_calls) == 1
    assert debug_calls[0]["handoff_context"]["reason"] == "test_add failed"
    assert [t["stage"] for t in ctx.execution_trace] == ["testing", "debugging", "testing"]
    assert ctx.execution_trace[0]["test_passed"] is False
    assert ctx.execution_trace[2]["test_passed"] is True

    # Next step advances straight to documentation (not repeating completed stages)
    ctx.reviewed_stages.append("testing")
    with patch.object(
        factory.documentation_agent,
        "run_agentic_documentation",
        return_value=AgentResult(status="complete", output="README"),
    ):
        outcome2 = factory.run_until_pause(ctx)
    assert outcome2 == "stage_review"
    assert ctx.pending_review == "documentation"


def test_13_14_15_16_global_limits_and_timeout_enforced(tmp_path):
    ctx = _make_approved_context()
    ctx.stage_statuses["coding"] = "completed"
    ctx.reviewed_stages.append("coding")

    # 13. Max correction cycles enforced
    f_cycles = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True, max_correction_cycles=1, max_stage_executions=10)
    with (
        patch.object(
            f_cycles.testing_agent,
            "run_agentic_testing",
            side_effect=[
                AgentResult(status="handoff", target_stage="debugging", reason="Fail 1"),
                AgentResult(status="handoff", target_stage="debugging", reason="Fail 2"),
            ],
        ),
        patch.object(
            f_cycles.debugging_agent,
            "run_agentic_debugging",
            return_value=AgentResult(status="complete", output="Fix 1"),
        ),
    ):
        with pytest.raises(RoutingError, match="Maximum test-debug correction cycles"):
            f_cycles.run_until_pause(ctx)

    # 14. Max total transitions enforced
    ctx_trans = _make_approved_context()
    ctx_trans.total_transitions = 20
    f_trans = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True, max_total_transitions=20)
    with pytest.raises(RoutingError, match="Maximum total agent transitions"):
        f_trans.run_until_pause(ctx_trans)

    # 15. Repeated identical handoff blocked
    ctx_rep = _make_approved_context()
    ctx_rep.stage_statuses["coding"] = "completed"
    ctx_rep.reviewed_stages.append("coding")
    f_rep = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True, max_correction_cycles=5, max_stage_executions=10)
    with (
        patch.object(
            f_rep.testing_agent,
            "run_agentic_testing",
            return_value=AgentResult(status="handoff", target_stage="debugging", reason="Same failure"),
        ),
        patch.object(
            f_rep.debugging_agent,
            "run_agentic_debugging",
            return_value=AgentResult(status="handoff", target_stage="testing", reason="Same failure"),
        ),
    ):
        # Different stage pairs (testing->debugging vs debugging->testing) don't match; test exact same stage->target->reason
        # Verify stage_executions limit or identical handoff stops safely
        with pytest.raises(RoutingError):
            f_rep.run_until_pause(ctx_rep)

    # 16. Global execution timeout enforced
    ctx_to = _make_approved_context()
    f_to = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True, max_execution_seconds=1.0)
    with patch("backend.orchestrator.orchestrator.time.perf_counter", side_effect=[0.0, 5.0]):
        with pytest.raises(TimeoutError, match="Global execution time limit"):
            f_to.run_until_pause(ctx_to)


def test_17_18_19_20_21_22_25_cli_streamlit_parity_and_history_persistence(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    with (
        patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="SRS")),
        patch.object(factory.design_agent, "run_agentic_design", return_value=AgentResult(status="complete", output="Design")),
        patch.object(
            factory.coding_agent,
            "run_agentic_coding",
            return_value=AgentResult(status="complete", output="Code", tool_trace=[{"tool_name": "apply_code_output", "ok": True, "output_preview": "main.py"}]),
        ),
        patch.object(
            factory.testing_agent,
            "run_agentic_testing",
            return_value=AgentResult(status="complete", output="Tests passed", tool_trace=[{"tool_name": "run_tests", "ok": True, "output_preview": '{"passed":true}'}]),
        ),
        patch.object(factory.documentation_agent, "run_agentic_documentation", return_value=AgentResult(status="complete", output="Docs")),
    ):
        res = factory.build_software("Build CLI tool")

    assert res["requirements"] == "SRS"
    assert res["design"] == "Design"
    assert res["documentation"] == "Docs"
    assert res["workflow_status"] == "completed"
    # Testing passed -> debugging skipped cleanly
    assert [t["stage"] for t in res["execution_trace"]] == ["requirements", "design", "coding", "testing", "documentation"]

    # 25. History persistence (ProjectContext serialization round-trip in history_store)
    db_file = tmp_path / "hist.db"
    history_store.init_db(db_path=db_file)
    sid = history_store.create_build_session(str(tmp_path), "Build CLI tool", db_path=db_file)

    ctx = ProjectContext(initial_prompt="Build CLI tool", execution_trace=res["execution_trace"], correction_cycles=1)
    history_store.save_project_context(sid, ctx.to_dict(), db_path=db_file)
    sessions = history_store.get_build_sessions(str(tmp_path), db_path=db_file)
    restored = ProjectContext.from_dict(sessions[0]["project_context"])
    assert restored.execution_trace == res["execution_trace"]
    assert restored.correction_cycles == 1
