from pathlib import Path
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.agents.base_agent import BaseAgent
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry


class DocumentationAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Documentation Agent",
            role="Technical Documentation Engineer",
            system_prompt="""
            You are an experienced Technical Documentation Engineer.

            Generate documentation based on the requirements,
            software design, and final application code.

            Include:

            1. Project overview
            2. Features
            3. Technology stack
            4. Project structure
            5. Installation instructions
            6. Configuration and environment variables
            7. How to run the application
            8. API documentation, if applicable
            9. Testing instructions
Keep documentation concise.
Avoid repeating information.
Focus on essential setup and usage instructions.
            Write clear, accurate, professional documentation.

            Do not invent features or commands that are
            not supported by the provided project information.

            AGENTIC DOCUMENTATION RULES:
            When operating with tools in the agentic loop:
            1. Use upstream outputs when provided, and inspect workspace files directly (`list_workspace_files`, `discover_files`, `read_file_lines`, `get_dependencies`) whenever codebase details are missing or need verification.
            2. Document only verified modules, features, configuration, and commands.
            3. Do not attempt to modify source files.
            4. Return `complete` with clear, accurate project documentation (or `needs_input` if essential project details are unavailable).

            KNOWLEDGE GRAPH RULES:
            - When `knowledge_graph_context` is present, examine requirements, design decisions, and implementation relationships (`DOCUMENTS`, `IMPLEMENTED_IN`, `REALIZED_BY`), and call `query_knowledge_graph` when additional traceability is needed; handle empty or unavailable graph context gracefully.
            - Maintain traceability between requirements and implemented features, and verify important file references against the workspace before documenting them.
            """
        )

    def run_agentic_documentation(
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
        """Execute DocumentationAgent using the bounded agentic loop with read-only workspace tools."""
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
        """Run DocumentationAgent; defaults to single-shot `BaseAgent.run` for backward compatibility."""
        if not use_agentic:
            return super().run(task, context=context, progress_callback=progress_callback)
        res = self.run_agentic_documentation(
            task=task,
            context=context,
            workspace_path=workspace_path,
            tool_registry=tool_registry,
            progress_callback=progress_callback,
        )
        if res.status == "failed":
            raise ValueError(res.reason or res.error or "DocumentationAgent failed.")
        return res.output