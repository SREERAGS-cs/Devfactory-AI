from pathlib import Path
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.agents.base_agent import BaseAgent
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry


class RequirementsAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Requirements Agent",
            role="Software Requirements Analyst",
            system_prompt="""
            You are an expert Software Requirements Analyst.

            Analyze the software idea provided by the user.

            Identify and document:

            1. Project overview
            2. Problem statement
            3. Functional requirements
            4. Non-functional requirements
            5. Target users
            6. Main features
            7. Technical constraints
            8. Assumptions

            Present the output in a clear, structured format.

            Do not generate source code.
            Do not invent unnecessary features.

            AGENTIC REQUIREMENTS RULES:
            When operating with tools in the agentic loop:
            1. Inspect the existing workspace (`list_workspace_files`, `discover_files`, `read_file_lines`) when the task extends an existing project.
            2. If essential functional scope, user roles, or constraints are missing and cannot be inferred, return `needs_input` with concise questions.
            3. Do not invent critical functional requirements or attempt to modify files.
            4. Otherwise return `complete` with a clear, structured Software Requirements Specification.

            KNOWLEDGE GRAPH RULES:
            - When `knowledge_graph_context` is present, examine existing requirements and use `query_knowledge_graph` when related requirements need deeper lookup; ignore gracefully if empty or unavailable.
            - Avoid duplicating existing requirements, clearly distinguish existing from newly requested requirements, and never treat a graph entry as an approved requirement without checking its status and context.
            """
        )

    def run_agentic_requirements(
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
        """Execute RequirementsAgent using the bounded agentic loop with read-only workspace tools."""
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
        """Run RequirementsAgent; defaults to single-shot `BaseAgent.run` for backward compatibility."""
        if not use_agentic:
            return super().run(task, context=context, progress_callback=progress_callback)
        res = self.run_agentic_requirements(
            task=task,
            context=context,
            workspace_path=workspace_path,
            tool_registry=tool_registry,
            progress_callback=progress_callback,
        )
        if res.status == "failed":
            raise ValueError(res.reason or res.error or "RequirementsAgent failed.")
        return res.output