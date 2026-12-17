from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import httpx
import pytest
from groq import RateLimitError

from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services import llm_service
from backend.services.llm_service import (
    INPUT_TOKEN_BUDGET,
    LLMRateLimitError,
    estimate_messages_tokens,
    estimate_tokens,
)


def _make_rate_limit_error(msg="Error code: 429 - rate_limit_exceeded: Requested 8600, Limit 8000 TPM"):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    return RateLimitError(msg, response=resp, body={"error": {"message": msg}})


def test_token_budget_trims_oversized_prompt():
    sys_prompt = "You are an engineer."
    huge_user_prompt = "TASK: Build app\n" + ("x" * 35000) + "\nEND_MARKER"
    assert estimate_messages_tokens(sys_prompt, huge_user_prompt) > INPUT_TOKEN_BUDGET

    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    with patch.object(llm_service.client.chat.completions, "create", side_effect=fake_create):
        result = llm_service.generate_response(sys_prompt, huge_user_prompt)

    assert result == "ok"
    sent_user = captured["messages"][1]["content"]
    assert estimate_messages_tokens(sys_prompt, sent_user) <= INPUT_TOKEN_BUDGET
    assert "TASK: Build app" in sent_user
    assert "END_MARKER" in sent_user


def test_rate_limit_retries_with_backoff_and_context_reduction():
    sys_prompt = "System"
    user_prompt = "TASK: Build\n" + ("code_line\n" * 1800)
    sent_lengths = []
    calls = {"n": 0}

    def fake_create(**kwargs):
        calls["n"] += 1
        sent_lengths.append(len(kwargs["messages"][1]["content"]))
        if calls["n"] < 3:
            raise _make_rate_limit_error()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="recovered"))])

    with patch.object(llm_service.client.chat.completions, "create", side_effect=fake_create), \
         patch("backend.services.llm_service.time.sleep") as mock_sleep:
        res = llm_service.generate_response(sys_prompt, user_prompt)

    assert res == "recovered"
    assert calls["n"] == 3
    assert mock_sleep.call_count == 2
    assert sent_lengths[1] < sent_lengths[0]
    assert sent_lengths[2] < sent_lengths[1]


def test_rate_limit_exhausted_raises_clear_error():
    with patch.object(
        llm_service.client.chat.completions,
        "create",
        side_effect=_make_rate_limit_error(),
    ), patch("backend.services.llm_service.time.sleep"):
        with pytest.raises(LLMRateLimitError, match="TPM limit exceeded"):
            llm_service.generate_response("sys", "usr")


def test_project_context_summarizes_clarifications_and_compacts_outputs():
    ctx = ProjectContext(initial_prompt="Build a task manager")
    for i in range(7):
        ctx.record_clarification("requirements", [f"Q{i}"], f"Answer {i}")
    ctx.stage_outputs["requirements"] = "R" * 10000
    ctx.stage_outputs["design"] = "D" * 10000
    ctx.stage_outputs["coding"] = "C" * 12000
    ctx.stage_outputs["testing"] = "T" * 9000
    ctx.approved_decisions = ["Requirements approved"]

    coding_ctx = ctx.build_agent_context("coding")
    assert "extracted_project_info" not in coding_ctx
    assert len(coding_ctx["user_clarifications"]) == 4
    assert len(coding_ctx["earlier_clarifications_summary"]) == 3
    assert len(coding_ctx["requirements"]) <= 2200
    assert len(coding_ctx["design"]) <= 2600
    assert coding_ctx["approved_decisions"] == ["Requirements approved"]

    debug_ctx = ctx.build_agent_context("debugging")
    assert len(debug_ctx["code"]) <= 2600
    assert len(debug_ctx["testing"]) <= 1800


def test_orchestrator_preserves_completed_stages_on_rate_limit_exhaustion(tmp_path):
    ctx = ProjectContext(initial_prompt="Build app")
    ctx.stage_statuses["requirements"] = "completed"
    ctx.stage_approvals["requirements"] = "approved"
    ctx.stage_outputs["requirements"] = "SRS"
    ctx.stage_statuses["design"] = "completed"
    ctx.stage_approvals["design"] = "approved"
    ctx.stage_outputs["design"] = "Design"
    ctx.reviewed_stages = ["requirements", "design"]
    ctx.clarified_stages = ["requirements", "design", "coding"]

    factory = SoftwareFactory(workspace_path=str(tmp_path))
    with patch.object(
        llm_service.client.chat.completions,
        "create",
        side_effect=_make_rate_limit_error(),
    ), patch("backend.services.llm_service.time.sleep"):
        with pytest.raises(LLMRateLimitError):
            factory.run_until_pause(ctx)

    assert ctx.stage_statuses["requirements"] == "completed"
    assert ctx.stage_statuses["design"] == "completed"
    assert ctx.stage_statuses["coding"] == "failed"
    assert ctx.stage_outputs["requirements"] == "SRS"
    assert ctx.stage_outputs["design"] == "Design"
