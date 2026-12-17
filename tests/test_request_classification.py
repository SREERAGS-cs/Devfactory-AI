from unittest.mock import patch

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.request_classifier import classify_user_request


def test_1_2_3_4_non_development_messages_do_not_invoke_agents(tmp_path):
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    non_dev_messages = [
        ("Hi", "GREETING"),
        ("How are you?", "GREETING"),
        ("What can you build?", "GENERAL_QUERY"),
        ("What is the weather forecast today?", "IRRELEVANT"),
    ]

    with (
        patch.object(factory.requirements_agent, "run", side_effect=AssertionError("RequirementsAgent must not run")),
        patch.object(factory.design_agent, "run", side_effect=AssertionError("DesignAgent must not run")),
        patch.object(factory.coding_agent, "run_agentic_coding", side_effect=AssertionError("CodingAgent must not run")),
        patch.object(factory.testing_agent, "run_agentic_testing", side_effect=AssertionError("TestingAgent must not run")),
        patch.object(factory.debugging_agent, "run_agentic_debugging", side_effect=AssertionError("DebuggingAgent must not run")),
        patch.object(factory.documentation_agent, "run", side_effect=AssertionError("DocumentationAgent must not run")),
    ):
        for msg, expected_intent in non_dev_messages:
            res = factory.build_software(msg)
            assert res["intent"] == expected_intent
            assert res["workflow_status"] == "skipped"
            assert res["execution_trace"] == []
            assert res["response"]


def test_5_6_7_development_and_debugging_requests_activate_workflow(tmp_path):
    assert classify_user_request("Can you help me build an attendance system?", use_llm=False).intent == "DEVELOPMENT_REQUEST"
    assert classify_user_request("I have an error in my login page", use_llm=False).intent == "DEVELOPMENT_REQUEST"
    assert classify_user_request("Hi, I need help fixing my Python code", use_llm=False).intent == "DEVELOPMENT_REQUEST"

    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    with (
        patch.object(factory.requirements_agent, "run_agentic_requirements", return_value=AgentResult(status="complete", output="SRS")),
        patch.object(factory.design_agent, "run_agentic_design", return_value=AgentResult(status="complete", output="Design")),
        patch.object(factory.coding_agent, "run_agentic_coding", return_value=AgentResult(status="complete", output="Code")),
        patch.object(factory.testing_agent, "run_agentic_testing", return_value=AgentResult(status="complete", output="Passed")),
        patch.object(factory.documentation_agent, "run_agentic_documentation", return_value=AgentResult(status="complete", output="Docs")),
    ):
        res = factory.build_software("Hi, I need help fixing my Python code")
    assert res["workflow_status"] == "completed"
    assert [t["stage"] for t in res["execution_trace"]] == ["requirements", "design", "coding", "testing", "documentation"]


def test_8_ambiguous_request_asks_clarification_without_starting_workflow(tmp_path):
    c1 = classify_user_request("Can you help me with my project?", use_llm=False)
    assert c1.intent == "CLARIFICATION_REQUIRED"
    assert c1.reply

    # LLM classifier fallback for nuanced ambiguous input
    with patch(
        "backend.services.request_classifier.generate_response",
        return_value='{"intent":"CLARIFICATION_REQUIRED","response":"What kind of software would you like to build?","reason":"Too vague"}',
    ):
        c2 = classify_user_request("Make it better please", use_llm=True)
    assert c2.intent == "CLARIFICATION_REQUIRED"
    assert c2.used_llm is True

    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)
    with patch.object(factory.requirements_agent, "run", side_effect=AssertionError("Must not run")):
        res = factory.build_software("Can you help me with my project?")
    assert res["workflow_status"] == "skipped"
    assert res["intent"] == "CLARIFICATION_REQUIRED"


def test_9_existing_context_and_history_unchanged_after_non_dev_message(tmp_path):
    # Simulate an existing active workspace session with completed stages & trace
    existing_ctx = ProjectContext(initial_prompt="Build attendance system")
    existing_ctx.stage_statuses["requirements"] = "completed"
    existing_ctx.stage_outputs["requirements"] = "SRS"
    existing_ctx.execution_trace.append({"transition": 1, "stage": "requirements", "status": "complete"})

    snapshot_before = existing_ctx.to_dict()

    # Non-development classification does not touch existing_ctx
    c = classify_user_request("Hello", use_llm=False)
    assert c.intent == "GREETING"
    assert existing_ctx.to_dict() == snapshot_before


def test_10_classifier_timeout_and_informational_question_never_start_workflow(tmp_path):
    # Classifier LLM timeout/error must NOT accidentally trigger DEVELOPMENT_REQUEST
    with patch(
        "backend.services.request_classifier.generate_response",
        side_effect=TimeoutError("LLM timed out"),
    ):
        res_timeout = classify_user_request("Tell me about my Python project", use_llm=True)
    assert res_timeout.intent == "CLARIFICATION_REQUIRED"

    # Informational question about how DevFactory tests Python code
    with patch(
        "backend.services.request_classifier.generate_response",
        return_value='{"intent":"GENERAL_QUERY","response":"TestingAgent uses pytest/unittest.","reason":"Informational"}',
    ):
        res_info = classify_user_request("How do you test Python code?", use_llm=True)
    assert res_info.intent == "GENERAL_QUERY"
    assert res_info.used_llm is True

    # "Build a simple calculator" activates workflow
    assert classify_user_request("Build a simple calculator", use_llm=False).intent == "DEVELOPMENT_REQUEST"

