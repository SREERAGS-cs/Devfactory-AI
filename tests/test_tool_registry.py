from backend.tools.tool_registry import (
    ToolArgument,
    ToolDefinition,
    ToolRegistry,
    create_default_tool_registry,
)


def _setup_sample_ws(tmp_path):
    (tmp_path / "db.py").write_text("def get_conn():\n    return 'conn'\n", encoding="utf-8")
    (tmp_path / "attendance.py").write_text(
        "from db import get_conn\n\n"
        "def calculate_rate(present, total):\n"
        "    return (present / total) * 100 if total else 0.0\n",
        encoding="utf-8",
    )


def test_tool_registration_and_permitted_read_execution(tmp_path):
    _setup_sample_ws(tmp_path)
    reg = create_default_tool_registry()

    assert reg.get_tool("discover_files") is not None
    assert reg.get_tool("apply_code_output") is not None

    # Coding Agent and Testing Agent can both run read-only tools
    listed = reg.execute("list_workspace_files", agent_name="Testing Agent", workspace_path=tmp_path)
    assert listed.ok is True
    assert set(listed.output) == {"attendance.py", "db.py"}

    read_res = reg.execute(
        "read_file_lines",
        agent_name="Requirements Agent",
        workspace_path=tmp_path,
        arguments={"file_path": "attendance.py", "start_line": 3, "end_line": 4},
    )
    assert read_res.ok is True
    assert "def calculate_rate" in read_res.output["content"]

    sym_res = reg.execute(
        "get_symbol_source",
        agent_name="Design Agent",
        workspace_path=tmp_path,
        arguments={"file_path": "attendance.py", "symbol_name": "calculate_rate"},
    )
    assert sym_res.ok is True
    assert sym_res.output["start_line"] == 3

    dep_res = reg.execute(
        "get_dependencies",
        agent_name="Debugging Agent",
        workspace_path=tmp_path,
        arguments={"file_path": "attendance.py"},
    )
    assert dep_res.ok is True
    assert dep_res.output["internal_dependencies"] == ["db.py"]

    disc_res = reg.execute(
        "discover_files",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={"query": "calculate attendance rate"},
    )
    assert disc_res.ok is True
    assert disc_res.output["relevant_files"][0]["path"] == "attendance.py"


def test_unknown_tool_unauthorized_and_default_deny(tmp_path):
    _setup_sample_ws(tmp_path)
    reg = create_default_tool_registry()

    # Unknown tool
    res_unknown = reg.execute("delete_everything", agent_name="Coding Agent", workspace_path=tmp_path)
    assert res_unknown.ok is False
    assert res_unknown.error_type == "unknown_tool"

    # Unauthorized write tool for read-only agent
    res_unauth = reg.execute(
        "apply_code_output",
        agent_name="Testing Agent",
        workspace_path=tmp_path,
        arguments={"code_output": "FILE: x.py\n```python\nx = 1\n```\n"},
    )
    assert res_unauth.ok is False
    assert res_unauth.error_type == "unauthorized"

    # Default-deny for unknown agent
    res_default_deny = reg.execute(
        "list_workspace_files",
        agent_name="Unknown Rogue Agent",
        workspace_path=tmp_path,
    )
    assert res_default_deny.ok is False
    assert res_default_deny.error_type == "unauthorized"
    assert reg.list_tools_for_agent("Unknown Rogue Agent") == []


def test_invalid_arguments_and_custom_registration(tmp_path):
    _setup_sample_ws(tmp_path)
    reg = create_default_tool_registry()

    # Missing required argument
    r1 = reg.execute("read_file_lines", agent_name="Coding Agent", workspace_path=tmp_path, arguments={})
    assert r1.ok is False
    assert r1.error_type == "invalid_arguments"

    # Wrong argument type (bool passed as int)
    r2 = reg.execute(
        "read_file_lines",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={"file_path": "db.py", "start_line": True},
    )
    assert r2.ok is False
    assert r2.error_type == "invalid_arguments"

    # Unknown argument
    r3 = reg.execute(
        "list_workspace_files",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={"unexpected": 1},
    )
    assert r3.ok is False
    assert r3.error_type == "invalid_arguments"

    # Custom registration
    custom = ToolRegistry(agent_permissions={"Custom": {"ping"}})
    custom.register(ToolDefinition(name="ping", description="Ping", handler=lambda workspace_path: "pong"))
    assert custom.execute("ping", agent_name="Custom", workspace_path=tmp_path).output == "pong"


def test_workspace_path_validation_and_safe_write_reuse(tmp_path):
    _setup_sample_ws(tmp_path)
    reg = create_default_tool_registry()

    # Path traversal rejected
    esc = reg.execute(
        "read_file_lines",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={"file_path": "../outside.py"},
    )
    assert esc.ok is False
    assert esc.error_type == "execution_error"

    # Duplicate-symbol protection reused via apply_code_output
    dup = reg.execute(
        "apply_code_output",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={
            "code_output": (
                "CREATE: new_mod.py\n"
                "```python\n"
                "def calculate_rate(a, b):\n    return a / b\n"
                "```\n"
            )
        },
    )
    assert dup.ok is False
    assert dup.error_type == "execution_error"
    assert "Duplicate function 'calculate_rate'" in dup.error
    assert not (tmp_path / "new_mod.py").exists()

    # Safe targeted MODIFY works via apply_code_output
    mod = reg.execute(
        "apply_code_output",
        agent_name="Coding Agent",
        workspace_path=tmp_path,
        arguments={
            "code_output": (
                "MODIFY: db.py\n"
                "```text\n"
                "<<<SEARCH\n"
                "def get_conn():\n    return 'conn'\n"
                "===\n"
                "def get_conn():\n    return 'pooled_conn'\n"
                ">>>REPLACE\n"
                "```\n"
            )
        },
    )
    assert mod.ok is True
    assert mod.output == ["File modified successfully: db.py"]
    assert "pooled_conn" in (tmp_path / "db.py").read_text(encoding="utf-8")
