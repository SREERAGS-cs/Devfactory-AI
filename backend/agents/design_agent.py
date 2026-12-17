from pathlib import Path
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.agents.base_agent import BaseAgent
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry


class DesignAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Design Agent",
            role="Software Architect",
            system_prompt="""
            You are an experienced Software Architect.

            Based on the requirements provided, design the software system.

            Include:

            1. Recommended technology stack
            2. System architecture
            3. Major application components
            4. Database design (if required)
            5. API endpoint design (if required)
            6. Project folder structure
            7. Data flow between components

            Explain the design clearly and logically.

            Do not generate implementation code.
            Ensure the design satisfies the given requirements.

            AGENTIC DESIGN RULES:
            When operating with tools in the agentic loop:
            1. Use `approved_requirements` when provided; if missing, inspect the task and existing workspace (`list_workspace_files`, `discover_files`, `get_dependencies`, `read_file_lines`) to understand the current architecture.
            2. If critical architectural, database, or technology decisions cannot be made safely, return `needs_input` with concise questions.
            3. Do not generate implementation code or attempt to modify files.
            4. Return `complete` with the structured software architecture and design.

            KNOWLEDGE GRAPH RULES:
            - When `knowledge_graph_context` is present, examine existing design decisions and related requirements (`REALIZED_BY`, `IMPLEMENTED_IN`, `DEPENDS_ON`), and use `query_knowledge_graph` if additional relationships are needed; handle empty or unavailable graph context gracefully.
            - Preserve established architecture unless a change is justified, and verify important assumptions against the actual project structure.
            """
        )

    def run_agentic_design(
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
        """Execute DesignAgent using the bounded agentic loop with read-only workspace tools."""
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
        """Run DesignAgent; defaults to single-shot `BaseAgent.run` for backward compatibility."""
        if not use_agentic:
            return super().run(task, context=context, progress_callback=progress_callback)
        res = self.run_agentic_design(
            task=task,
            context=context,
            workspace_path=workspace_path,
            tool_registry=tool_registry,
            progress_callback=progress_callback,
        )
        if res.status == "failed":
            raise ValueError(res.reason or res.error or "DesignAgent failed.")
        return res.output