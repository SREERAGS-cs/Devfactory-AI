from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from backend.services.dependency_graph import build_module_dependency_graph
from backend.services.knowledge_graph import KnowledgeGraph
from backend.services.repository_discovery import RepositoryInspector, discover_relevant_files
from backend.services.test_runner import run_workspace_tests
from backend.tools.code_extractor import extract_and_save_files
from backend.tools.file_manager import _resolve_workspace_target

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
    "any": lambda v: True,
}

READ_ONLY_TOOL_NAMES = frozenset({
    "discover_files",
    "read_file_lines",
    "get_symbol_source",
    "get_dependencies",
    "list_workspace_files",
    "query_knowledge_graph",
})

DEFAULT_AGENT_PERMISSIONS: dict[str, frozenset[str]] = {
    "Requirements Agent": READ_ONLY_TOOL_NAMES,
    "Design Agent": READ_ONLY_TOOL_NAMES,
    "Coding Agent": READ_ONLY_TOOL_NAMES | frozenset({"apply_code_output"}),
    "Testing Agent": READ_ONLY_TOOL_NAMES | frozenset({"run_tests"}),
    "Debugging Agent": READ_ONLY_TOOL_NAMES | frozenset({"run_tests", "apply_code_output"}),
    "Documentation Agent": READ_ONLY_TOOL_NAMES,
}


@dataclass(frozen=True)
class ToolArgument:
    name: str
    arg_type: str = "str"
    required: bool = True
    default: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.arg_type not in _TYPE_CHECKS:
            raise ValueError(f"Unsupported ToolArgument type '{self.arg_type}' for '{self.name}'.")


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    handler: Callable[..., Any]
    arguments: tuple[ToolArgument, ...] = ()
    is_write: bool = False

    def schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "is_write": self.is_write,
            "arguments": {
                arg.name: {
                    "type": arg.arg_type,
                    "required": arg.required,
                    "default": arg.default,
                    "description": arg.description,
                }
                for arg in self.arguments
            },
        }


@dataclass
class ToolExecutionResult:
    ok: bool
    tool_name: str
    output: Any = None
    error: str | None = None
    error_type: str | None = None  # "unknown_tool", "unauthorized", "invalid_arguments", "execution_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool_name": self.tool_name,
            "output": self.output,
            "error": self.error,
            "error_type": self.error_type,
        }


class ToolRegistry:
    """Permission-controlled registry for safe agent tool execution."""

    def __init__(self, agent_permissions: dict[str, frozenset[str] | set[str]] | None = None):
        self._tools: dict[str, ToolDefinition] = {}
        perms_src = agent_permissions if agent_permissions is not None else DEFAULT_AGENT_PERMISSIONS
        self._permissions: dict[str, frozenset[str]] = {
            agent: frozenset(allowed)
            for agent, allowed in perms_src.items()
        }

    def register(self, tool: ToolDefinition) -> None:
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name must not be empty.")
        self._tools[tool.name] = tool

    def get_tool(self, tool_name: str) -> ToolDefinition | None:
        return self._tools.get(tool_name)

    def list_tools_for_agent(self, agent_name: str) -> list[dict[str, Any]]:
        allowed = self._permissions.get(agent_name, frozenset())
        return [
            self._tools[name].schema_dict()
            for name in sorted(allowed)
            if name in self._tools
        ]

    def is_authorized(self, agent_name: str, tool_name: str) -> bool:
        if not agent_name or agent_name not in self._permissions:
            return False
        return tool_name in self._permissions[agent_name]

    def _validate_arguments(self, tool: ToolDefinition, raw_args: Any) -> dict[str, Any]:
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            raise ValueError("Tool arguments must be a dictionary.")

        arg_specs = {arg.name: arg for arg in tool.arguments}
        unknown_keys = sorted(set(raw_args.keys()) - set(arg_specs.keys()))
        if unknown_keys:
            raise ValueError(f"Unknown argument(s) for '{tool.name}': {unknown_keys}")

        validated: dict[str, Any] = {}
        for name, spec in arg_specs.items():
            if name in raw_args and raw_args[name] is not None:
                val = raw_args[name]
                if not _TYPE_CHECKS[spec.arg_type](val):
                    raise ValueError(
                        f"Argument '{name}' for '{tool.name}' must be of type '{spec.arg_type}'."
                    )
                validated[name] = val
            elif spec.required:
                raise ValueError(f"Missing required argument '{name}' for '{tool.name}'.")
            else:
                validated[name] = spec.default
        return validated

    def execute(
        self,
        tool_name: str,
        *,
        agent_name: str,
        workspace_path: str | Path,
        arguments: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"Unknown tool '{tool_name}'.",
                error_type="unknown_tool",
            )

        if not self.is_authorized(agent_name, tool_name):
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"Agent '{agent_name}' is not authorized to execute '{tool_name}'.",
                error_type="unauthorized",
            )

        try:
            validated_args = self._validate_arguments(tool, arguments)
        except ValueError as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=str(exc),
                error_type="invalid_arguments",
            )

        try:
            ws_root = Path(workspace_path).resolve()
            if not ws_root.exists() or not ws_root.is_dir():
                raise ValueError(f"Invalid workspace directory: {workspace_path}")
            output = tool.handler(workspace_path=ws_root, **validated_args)
            return ToolExecutionResult(ok=True, tool_name=tool_name, output=output)
        except Exception as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=str(exc),
                error_type="execution_error",
            )


# --- Safe Tool Handlers (reusing existing repository & file-management services) ---

def _tool_discover_files(
    workspace_path: Path,
    query: str,
    max_files: int = 5,
    max_dependency_depth: int = 2,
) -> dict[str, Any]:
    report = discover_relevant_files(
        workspace_path=workspace_path,
        feature_query=query,
        max_files=max(1, min(int(max_files), 10)),
        max_dependency_depth=max(0, min(int(max_dependency_depth), 3)),
    )
    return {
        "strategy": report.get("strategy"),
        "strategy_reason": report.get("strategy_reason"),
        "relevant_files": report.get("relevant_files", []),
        "relevant_symbols": report.get("relevant_symbols", []),
        "dependencies": report.get("dependencies", {}),
    }


def _tool_list_workspace_files(workspace_path: Path, limit: int = 100) -> list[str]:
    inv = RepositoryInspector().inspect(workspace_path)
    capped = max(1, min(int(limit), 500))
    return [rec.rel_path for rec in inv.files[:capped]]


def _tool_read_file_lines(
    workspace_path: Path,
    file_path: str,
    start_line: int = 1,
    end_line: int = 120,
) -> dict[str, Any]:
    _, target = _resolve_workspace_target(file_path, workspace_path=workspace_path)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"File not found in workspace: {file_path}")

    s_line = max(1, int(start_line))
    e_line = max(s_line, min(int(end_line), s_line + 199))
    raw = target.read_bytes()
    if b"\x00" in raw[:2048]:
        raise ValueError(f"Cannot read binary file '{file_path}'.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")

    lines = text.splitlines()
    total_lines = len(lines)
    sliced = lines[s_line - 1 : min(e_line, total_lines)]
    return {
        "file_path": str(target.relative_to(workspace_path)).replace("\\", "/"),
        "start_line": s_line,
        "end_line": min(e_line, total_lines),
        "total_lines": total_lines,
        "content": "\n".join(sliced),
    }


def _tool_get_symbol_source(
    workspace_path: Path,
    file_path: str,
    symbol_name: str,
) -> dict[str, Any]:
    _, target = _resolve_workspace_target(file_path, workspace_path=workspace_path)
    rel_norm = str(target.relative_to(workspace_path)).replace("\\", "/")
    inv = RepositoryInspector().inspect(workspace_path)
    rec = next((f for f in inv.files if f.rel_path == rel_norm), None)
    if rec is None:
        raise FileNotFoundError(f"Indexed source file not found: {file_path}")

    sym = next((s for s in rec.symbols if s.name == symbol_name), None)
    if sym is None:
        raise ValueError(f"Symbol '{symbol_name}' not found in '{rel_norm}'.")

    return {
        "file_path": sym.file_path,
        "name": sym.name,
        "kind": sym.kind,
        "start_line": sym.start_line,
        "end_line": sym.end_line,
        "docstring": sym.docstring,
        "source": sym.get_source(),
    }


def _tool_get_dependencies(workspace_path: Path, file_path: str) -> dict[str, Any]:
    _, target = _resolve_workspace_target(file_path, workspace_path=workspace_path)
    rel_norm = str(target.relative_to(workspace_path)).replace("\\", "/")
    inv = RepositoryInspector().inspect(workspace_path)
    if not any(f.rel_path == rel_norm for f in inv.files):
        raise FileNotFoundError(f"Indexed source file not found: {file_path}")

    graph = build_module_dependency_graph(inv.files)
    relevant_cycles = [c for c in graph.circular_imports if rel_norm in c]
    return {
        "file_path": rel_norm,
        "internal_dependencies": graph.get_forward(rel_norm),
        "reverse_dependents": graph.get_reverse(rel_norm),
        "circular_imports": relevant_cycles,
        "external_imports": graph.external_imports.get(rel_norm, []),
        "stdlib_imports": graph.stdlib_imports.get(rel_norm, []),
        "unresolved_imports": graph.unresolved_imports.get(rel_norm, []),
    }


def _tool_run_tests(
    workspace_path: Path,
    target_path: str | None = None,
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    return run_workspace_tests(
        workspace_path=workspace_path,
        target_path=target_path,
        timeout_seconds=float(timeout_seconds),
    )


def _tool_query_knowledge_graph(
    workspace_path: Path,
    node_id: str | None = None,
    query: str | None = None,
    node_types: list | None = None,
    relations: list | None = None,
    direction: str = "both",
    max_depth: int = 2,
    max_nodes: int = 25,
    max_edges: int = 50,
) -> dict[str, Any]:
    kg = KnowledgeGraph(workspace_path)
    safe_dir = direction if direction in ("in", "out", "both") else "both"
    return kg.query(
        node_id=node_id,
        query=query,
        node_types=node_types,
        relations=relations,
        direction=safe_dir,
        max_depth=max(0, min(int(max_depth), 3)),
        max_nodes=max(1, min(int(max_nodes), 50)),
        max_edges=max(1, min(int(max_edges), 100)),
    )


def _tool_apply_code_output(
    workspace_path: Path,
    code_output: str,
    incomplete_files: list[str] | None = None,
    use_discovery: bool = True,
) -> list[str]:
    discovery_report = None
    inc_set = set(incomplete_files or [])
    if use_discovery:
        discovery_report = discover_relevant_files(workspace_path, code_output[:500])
        inc_set |= {
            rf["path"]
            for rf in discovery_report.get("relevant_files", [])
            if not rf.get("is_complete", False)
        }
    return extract_and_save_files(
        code_output,
        workspace_path=workspace_path,
        incomplete_files=inc_set,
        discovery_report=discovery_report,
    )


def create_default_tool_registry(
    agent_permissions: dict[str, frozenset[str] | set[str]] | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with DevFactory's safe read and write tools."""
    registry = ToolRegistry(agent_permissions=agent_permissions)
    registry.register(
        ToolDefinition(
            name="discover_files",
            description="Search the workspace for relevant files, AST symbols, and dependencies.",
            handler=_tool_discover_files,
            arguments=(
                ToolArgument("query", "str", required=True, description="Feature or symbol query."),
                ToolArgument("max_files", "int", required=False, default=5),
                ToolArgument("max_dependency_depth", "int", required=False, default=2),
            ),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="list_workspace_files",
            description="List indexed source file paths in the active workspace.",
            handler=_tool_list_workspace_files,
            arguments=(ToolArgument("limit", "int", required=False, default=100),),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="read_file_lines",
            description="Read a bounded range of lines from a workspace file.",
            handler=_tool_read_file_lines,
            arguments=(
                ToolArgument("file_path", "str", required=True),
                ToolArgument("start_line", "int", required=False, default=1),
                ToolArgument("end_line", "int", required=False, default=120),
            ),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_symbol_source",
            description="Retrieve the exact AST source body for a function, class, or method.",
            handler=_tool_get_symbol_source,
            arguments=(
                ToolArgument("file_path", "str", required=True),
                ToolArgument("symbol_name", "str", required=True),
            ),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_dependencies",
            description="Get internal forward dependencies, reverse dependents, and cycles for a Python file.",
            handler=_tool_get_dependencies,
            arguments=(ToolArgument("file_path", "str", required=True),),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="run_tests",
            description="Run workspace Python tests safely with a bounded timeout.",
            handler=_tool_run_tests,
            arguments=(
                ToolArgument("target_path", "str", required=False, default=None, description="Optional workspace-relative test file or directory."),
                ToolArgument("timeout_seconds", "int", required=False, default=30),
            ),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="query_knowledge_graph",
            description="Query the workspace Knowledge Graph for relationships across files, symbols, requirements, tests, and bugs (metadata only, no source code).",
            handler=_tool_query_knowledge_graph,
            arguments=(
                ToolArgument("node_id", "str", required=False, default=None),
                ToolArgument("query", "str", required=False, default=None),
                ToolArgument("node_types", "list", required=False, default=None),
                ToolArgument("relations", "list", required=False, default=None),
                ToolArgument("direction", "str", required=False, default="both"),
                ToolArgument("max_depth", "int", required=False, default=2),
                ToolArgument("max_nodes", "int", required=False, default=25),
                ToolArgument("max_edges", "int", required=False, default=50),
            ),
            is_write=False,
        )
    )
    registry.register(
        ToolDefinition(
            name="apply_code_output",
            description="Extract and safely apply CREATE/FILE/MODIFY code blocks to the workspace.",
            handler=_tool_apply_code_output,
            arguments=(
                ToolArgument("code_output", "str", required=True),
                ToolArgument("incomplete_files", "list", required=False, default=None),
                ToolArgument("use_discovery", "bool", required=False, default=True),
            ),
            is_write=True,
        )
    )
    return registry
