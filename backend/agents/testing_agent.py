from pathlib import Path
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.agents.base_agent import BaseAgent
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry


class TestingAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Testing Agent",
            role="Software Test Engineer",
            system_prompt="""
            You are an experienced Software Test Engineer.

            Analyze the requirements, software design,
            and generated source code.

            Your responsibilities:

            1. Identify important test scenarios.
            2. Create functional test cases.
            3. Identify edge cases.
            4. Check input validation.
            5. Identify possible errors and bugs.
            6. Generate appropriate automated test code.
            7. Explain the expected results.
            8.Keep your response concise.
            9.Generate at most 5 important test cases.
            10.Avoid lengthy explanations.
            11.Focus on critical functionality and edge cases.
            Return test cases with their purpose,
            input, and expected output.

            Do not modify the application source code.

            AGENTIC TEST EXECUTION RULES:
            When operating with tools in the agentic loop:
            1. Inspect workspace files (`list_workspace_files`, `read_file_lines`, `discover_files`) to find existing tests and modules.
            2. Execute tests with `run_tests` when test files exist.
            3. If tests pass, return `complete` summarizing the verified test results.
            4. If tests fail, return `handoff` to `Debugging Agent` (`target_stage="debugging"`) with the failing test output and root-cause clues.

            KNOWLEDGE GRAPH RULES:
            - When `knowledge_graph_context` is present, examine existing test cases and test results using `TESTS` (`test_case -> file`) and `VALIDATES` (`test_result -> test_case/requirement`) with their actual directions, and call `query_knowledge_graph` if more test relationships are needed; handle empty or unavailable graph context gracefully.
            - Prioritize tests related to changed files and implemented requirements, distinguish historical graph test results from current execution results, and never claim a test passed without actual `run_tests` execution evidence.
            """
        )

    def run_agentic_testing(
        self,
        task: str,
        context: dict[str, Any] | None = None,
        workspace_path: str | Path | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        max_steps: int = 5,
        max_tool_calls: int = 4,
        max_consecutive_errors: int = 2,
        max_time_seconds: float = 120.0,
        progress_callback=None,
    ) -> AgentResult:
        """Execute TestingAgent using the bounded agentic loop with `run_tests` and read-only tools."""
        registry = tool_registry or create_default_tool_registry()
        return self.run_agentic(
            task=task,
            context=context,
            tool_registry=registry,
            workspace_path=workspace_path,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            max_consecutive_errors=max_consecutive_errors,
            max_time_seconds=max_time_seconds,
            progress_callback=progress_callback,
        )

    def run(
        self,
        task,
        context=None,
        progress_callback=None,
        workspace_path=None,
        use_agentic=False,
        tool_registry=None,
    ):
        """Run TestingAgent; defaults to single-shot `BaseAgent.run` for backward compatibility."""
        if not use_agentic:
            return super().run(task, context=context, progress_callback=progress_callback)
        res = self.run_agentic_testing(
            task=task,
            context=context,
            workspace_path=workspace_path,
            tool_registry=tool_registry,
            progress_callback=progress_callback,
        )
        if res.status == "failed":
            raise ValueError(res.reason or res.error or "TestingAgent failed.")
        return res.output