import pytest

from backend.agents.agent_result import AgentResult, VALID_AGENT_STATUSES


def test_all_four_supported_statuses():
    r_complete = AgentResult(status="complete", output="SRS ready")
    r_needs_input = AgentResult(status="needs_input", questions=["Which DB?"], reason="Missing DB choice")
    r_handoff = AgentResult(status="handoff", target_stage="coding", reason="Need fix applied")
    r_failed = AgentResult(status="failed", error="Timeout", reason="Groq timed out")

    assert r_complete.status == "complete"
    assert r_needs_input.status == "needs_input"
    assert r_handoff.status == "handoff"
    assert r_failed.status == "failed"
    assert set(VALID_AGENT_STATUSES) == {"complete", "needs_input", "handoff", "failed"}


def test_invalid_status_and_missing_required_status_fields_rejected():
    with pytest.raises(ValueError, match="Invalid AgentResult status"):
        AgentResult(status="unknown_status")

    with pytest.raises(ValueError, match="target_stage"):
        AgentResult(status="handoff", reason="No target")

    with pytest.raises(ValueError, match="questions"):
        AgentResult(status="needs_input")


def test_serialization_and_optional_fields():
    original = AgentResult(
        status="complete",
        output="Generated code",
        reason="All checks passed",
        tool_trace=[{"tool": "read_file_lines", "ok": True}],
        metadata={"steps": 2},
    )
    payload = original.to_dict()
    restored = AgentResult.from_dict(payload)
    assert restored == original
    assert payload["tool_trace"] == [{"tool": "read_file_lines", "ok": True}]
    assert payload["metadata"] == {"steps": 2}
    assert payload["error"] is None
