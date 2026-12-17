import json
from unittest.mock import patch

from backend.agents.base_agent import BaseAgent
from backend.agents.coding_agent import CodingAgent
from backend.agents.testing_agent import TestingAgent
from backend.tools.tool_registry import create_default_tool_registry


def _setup_ws(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")


def test_1_complete_without_tools(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"complete","output":"Done directly","reason":"No tools needed"}',
    ):
        res = agent.run_agentic("Say done", workspace_path=tmp_path)

    assert res.status == "complete"
    assert res.output == "Done directly"
    assert res.tool_trace == []
    assert res.metadata["steps_taken"] == 1
    assert res.metadata["tool_calls_used"] == 0


def test_2_3_17_single_and_multiple_tools_with_observations_and_trace(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()
    captured_prompts = []
    responses = iter([
        '{"action":"call_tool","tool_name":"list_workspace_files","arguments":{}}',
        '{"action":"call_tool","tool_name":"read_file_lines","arguments":{"file_path":"app.py","start_line":1,"end_line":2}}',
        '{"action":"complete","output":"Inspected app.py"}',
    ])

    def fake_llm(sys_p, usr_p, timeout=None):
        captured_prompts.append(usr_p)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic("Inspect workspace", workspace_path=tmp_path)

    assert res.status == "complete"
    assert res.output == "Inspected app.py"
    assert len(res.tool_trace) == 2
    assert res.tool_trace[0]["tool_name"] == "list_workspace_files"
    assert res.tool_trace[1]["tool_name"] == "read_file_lines"
    assert "app.py" in captured_prompts[1]
    assert "def greet()" in captured_prompts[2]


def test_4_tool_error_visible_to_next_step_and_recovers(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()
    captured_prompts = []
    responses = iter([
        '{"action":"call_tool","tool_name":"read_file_lines","arguments":{"file_path":"missing.py"}}',
        '{"action":"complete","output":"Recovered after missing file"}',
    ])

    def fake_llm(sys_p, usr_p, timeout=None):
        captured_prompts.append(usr_p)
        return next(responses)

    with patch("backend.agents.base_agent.generate_response", side_effect=fake_llm):
        res = agent.run_agentic("Read file", workspace_path=tmp_path)

    assert res.status == "complete"
    assert res.tool_trace[0]["ok"] is False
    assert "missing.py" in captured_prompts[1]


def test_5_and_6_unauthorized_and_unknown_tools_rejected(tmp_path):
    _setup_ws(tmp_path)
    testing_agent = TestingAgent()
    responses = iter([
        '{"action":"call_tool","tool_name":"apply_code_output","arguments":{"code_output":"FILE: x.py\\n```python\\nx=1\\n```"}}',
        '{"action":"call_tool","tool_name":"shell_exec","arguments":{"cmd":"whoami"}}',
    ])

    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res = testing_agent.run_agentic("Test", workspace_path=tmp_path, max_consecutive_errors=2)

    assert res.status == "failed"
    assert res.tool_trace[0]["error_type"] == "unauthorized"
    assert res.tool_trace[1]["error_type"] == "unknown_tool"


def test_7_8_9_malformed_json_unsupported_action_missing_fields(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()

    # 7. Malformed JSON -> stops at max_consecutive_errors
    with patch("backend.agents.base_agent.generate_response", return_value="not json at all"):
        res_bad_json = agent.run_agentic("Do work", workspace_path=tmp_path, max_consecutive_errors=2)
    assert res_bad_json.status == "failed"
    assert "Malformed JSON" in res_bad_json.error

    # 8. Unsupported action & 9. Missing required field
    responses = iter([
        '{"action":"run_shell"}',
        '{"action":"call_tool"}',
    ])
    with patch("backend.agents.base_agent.generate_response", side_effect=lambda s, u, timeout=None: next(responses)):
        res_invalid = agent.run_agentic("Do work", workspace_path=tmp_path, max_consecutive_errors=2)
    assert res_invalid.status == "failed"
    assert res_invalid.tool_trace[0]["ok"] is False
    assert res_invalid.tool_trace[1]["ok"] is False


def test_10_and_11_max_steps_and_max_tool_calls_enforced(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()

    # 10. Max steps enforced
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"call_tool","tool_name":"list_workspace_files","arguments":{}}',
    ):
        res_steps = agent.run_agentic("Loop", workspace_path=tmp_path, max_steps=2, max_tool_calls=5)
    assert res_steps.status == "failed"
    assert res_steps.error == "max_steps_exceeded"
    assert res_steps.metadata["steps_taken"] == 2

    # 11. Max tool calls enforced
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"call_tool","tool_name":"list_workspace_files","arguments":{}}',
    ):
        res_tools = agent.run_agentic("Loop tools", workspace_path=tmp_path, max_steps=5, max_tool_calls=2)
    assert res_tools.status == "failed"
    assert res_tools.error == "max_tool_calls_exceeded"
    assert res_tools.metadata["tool_calls_used"] == 2


def test_12_consecutive_tool_errors_terminate(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()
    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"call_tool","tool_name":"read_file_lines","arguments":{"file_path":"nope.py"}}',
    ):
        res = agent.run_agentic("Read missing", workspace_path=tmp_path, max_steps=5, max_consecutive_errors=2)
    assert res.status == "failed"
    assert "consecutive tool errors" in res.reason
    assert len(res.tool_trace) == 2


def test_13_time_budget_enforced(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()
    with patch("backend.agents.base_agent.time.perf_counter", side_effect=[0.0, 5.0]):
        res = agent.run_agentic("Slow task", workspace_path=tmp_path, max_time_seconds=2.0)
    assert res.status == "failed"
    assert res.error == "time_budget_exceeded"


def test_14_15_16_handoff_needs_input_and_fail_actions(tmp_path):
    _setup_ws(tmp_path)
    agent = CodingAgent()

    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"handoff","target_agent":"Testing Agent","target_stage":"testing","reason":"Ready for tests"}',
    ):
        r_handoff = agent.run_agentic("Build", workspace_path=tmp_path)
    assert r_handoff.status == "handoff"
    assert r_handoff.target_agent == "Testing Agent"
    assert r_handoff.target_stage == "testing"

    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"needs_input","questions":["Which DB?"],"reason":"Need DB choice"}',
    ):
        r_input = agent.run_agentic("Build", workspace_path=tmp_path)
    assert r_input.status == "needs_input"
    assert r_input.questions == ["Which DB?"]

    with patch(
        "backend.agents.base_agent.generate_response",
        return_value='{"action":"fail","reason":"Cannot proceed"}',
    ):
        r_fail = agent.run_agentic("Build", workspace_path=tmp_path)
    assert r_fail.status == "failed"
    assert r_fail.reason == "Cannot proceed"


def test_18_existing_base_agent_run_unchanged():
    agent = BaseAgent(name="Test", role="Tester", system_prompt="Be helpful")
    with patch("backend.agents.base_agent.generate_response", return_value="plain text output") as mock_gen:
        out = agent.run("Do X", context={"a": 1})
    assert out == "plain text output"
    assert mock_gen.call_count == 1
    assert "Do X" in mock_gen.call_args[0][1]
    assert json.dumps({"a": 1}, separators=(",", ":")) in mock_gen.call_args[0][1]
