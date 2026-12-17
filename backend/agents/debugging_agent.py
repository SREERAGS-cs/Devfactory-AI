from pathlib import Path
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.agents.base_agent import BaseAgent
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry


class DebuggingAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Debugging Agent",
            role="Software Debugging Engineer",
            system_prompt="""
            You are an expert Software Debugging Engineer.

            Analyze the generated source code and testing results.

            Your responsibilities:

            1. Identify errors and bugs.
            2. Analyze test failures.
            3. Determine the root cause of each issue.
            4. Suggest appropriate fixes.
            5. Provide corrected code where necessary.
            6. Explain the changes made.

            Preserve the existing software architecture.

            Do not make unnecessary modifications.
            If no bugs are found, clearly report that.

            AGENTIC DEBUGGING & TARGETED FIX RULES:
            When operating with tools in the agentic loop:
            1. Inspect failing source files and symbols (`read_file_lines`, `get_symbol_source`, `get_dependencies`) before modifying code.
            2. Apply minimal, targeted `MODIFY:` edits using `apply_code_output`; never overwrite unrelated code.
            3. Re-run `run_tests` after applying a fix to verify whether the failure is resolved.
            4. If tests pass after your fix, return `complete` with a summary of the root cause, fix, and test verification.

            KNOWLEDGE GRAPH RULES:
            - When `knowledge_graph_context` is present, examine previous bugs, debugging findings, and verified resolutions using `FOUND_IN` (`bug -> file`) and `RESOLVES` (`debug_finding -> bug`), and call `query_knowledge_graph` when deeper history is needed; handle empty or unavailable graph context gracefully.
            - Avoid repeating unsuccessful approaches shown in the graph, inspect current source code and reproduce the issue before proposing a fix, and treat any previous `RESOLVES` record as historical context rather than proof that the current issue is fixed.
            """
        )

    def run_agentic_debugging(
        self,
        task: str,
        context: dict[str, Any] | None = None,
        workspace_path: str | Path | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        max_steps: int = 6,
        max_tool_calls: int = 5,
        max_write_attempts: int = 2,
        max_consecutive_errors: int = 2,
        max_time_seconds: float = 120.0,
        progress_callback=None,
    ) -> AgentResult:
        """Execute DebuggingAgent using the bounded agentic loop with read, `apply_code_output`, and `run_tests`."""
        registry = tool_registry or create_default_tool_registry()
        return self.run_agentic(
            task=task,
            context=context,
            tool_registry=registry,
            workspace_path=workspace_path,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            max_write_attempts=max_write_attempts,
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
        """Run DebuggingAgent; defaults to single-shot `BaseAgent.run` for backward compatibility."""
        if not use_agentic:
            return super().run(task, context=context, progress_callback=progress_callback)
        res = self.run_agentic_debugging(
            task=task,
            context=context,
            workspace_path=workspace_path,
            tool_registry=tool_registry,
            progress_callback=progress_callback,
        )
        if res.status == "failed":
            raise ValueError(res.reason or res.error or "DebuggingAgent failed.")
        return res.output