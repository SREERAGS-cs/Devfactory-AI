import json
from datetime import datetime
from pathlib import Path
import streamlit as st

from backend.orchestrator.project_context import ProjectContext
from frontend.history_store import (
    get_build_sessions,
    get_chat_history,
    is_session_locked,
    save_project_context,
    session_to_results_dict,
)

AGENTS = [
    {
        "key": "requirements",
        "name": "Requirements",
        "full_name": "Requirements Analysis Agent",
        "description": "Translates your idea into structured functional and technical specifications.",
        "icon": "📋",
    },
    {
        "key": "design",
        "name": "Design",
        "full_name": "Software Design Agent",
        "description": "Architects system modules, data models, and component interfaces.",
        "icon": "📐",
    },
    {
        "key": "coding",
        "name": "Coding",
        "full_name": "Coding Agent",
        "description": "Generates production source code and writes files to your workspace.",
        "icon": "⚡",
    },
    {
        "key": "testing",
        "name": "Testing",
        "full_name": "Testing Agent",
        "description": "Designs targeted unit and integration test cases for the codebase.",
        "icon": "🧪",
    },
    {
        "key": "debugging",
        "name": "Debugging",
        "full_name": "Debugging Agent",
        "description": "Audits generated code and test plans to identify defects and edge cases.",
        "icon": "🔍",
    },
    {
        "key": "documentation",
        "name": "Documentation",
        "full_name": "Documentation Agent",
        "description": "Produces concise developer documentation and usage guides.",
        "icon": "📘",
    },
]

RECENT_WORKSPACES_FILE = Path.home() / ".devfactory_ai" / "recent_workspaces.json"
MAX_RECENT_WORKSPACES = 6
IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}


def default_agent_statuses():
    return {agent["key"]: "waiting" for agent in AGENTS}


def get_effective_statuses(ws_session):
    """Single source of truth for 6-agent statuses."""
    if not ws_session:
        return default_agent_statuses()
    ctx = ws_session.get("project_context")
    if ctx is not None:
        return ctx.stage_statuses
    return ws_session.get("agent_statuses") or default_agent_statuses()


def init_session_state():
    defaults = {
        "current_workspace": None,
        "active_nav": "Overview",
        "workspace_sessions": {},
        "is_building": False,
        "picker_error": None,
        "selected_file_rel": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _hydrate_workspace_session(ws_path):
    statuses = default_agent_statuses()
    chat_history = get_chat_history(ws_path)
    build_sessions = get_build_sessions(ws_path)
    latest = build_sessions[0] if build_sessions else None

    raw_ctx = latest.get("project_context") if latest else None
    project_context = ProjectContext.from_dict(raw_ctx) if raw_ctx else None

    interrupted_stage = None
    locked = bool(latest and is_session_locked(ws_path, latest["id"]))

    if latest and latest.get("stage_statuses"):
        for k, v in latest["stage_statuses"].items():
            if k in statuses:
                if v == "running" and not locked:
                    statuses[k] = "interrupted"
                    interrupted_stage = k
                else:
                    statuses[k] = v

    if project_context and not locked:
        changed = False
        for k, v in list(project_context.stage_statuses.items()):
            if v == "running":
                project_context.stage_statuses[k] = "interrupted"
                interrupted_stage = interrupted_stage or k
                changed = True
        if changed:
            project_context.workflow_status = "interrupted"
            err_note = f"Execution was interrupted during {interrupted_stage.title()}."
            save_project_context(
                latest["id"],
                project_context.to_dict(),
                status="interrupted",
                error_message=err_note,
            )
            build_sessions = get_build_sessions(ws_path)
            latest = build_sessions[0] if build_sessions else latest

    review_stage = "requirements"
    initial_view = "chat"
    if project_context:
        if project_context.pending_approval:
            review_stage = project_context.pending_approval.get("stage", "requirements")
            initial_view = "review"
        elif project_context.pending_review:
            review_stage = project_context.pending_review
            initial_view = "review"
        elif project_context.stage_outputs:
            for k in reversed(["requirements", "design", "coding", "testing", "debugging", "documentation"]):
                if k in project_context.stage_outputs:
                    review_stage = k
                    break

    return {
        "chat_history": chat_history,
        "agent_statuses": statuses,
        "agent_outputs": dict(project_context.stage_outputs) if project_context else {},
        "active_agent": project_context.current_stage if project_context and project_context.current_stage != "completed" else None,
        "last_results": session_to_results_dict(latest) if latest else None,
        "last_error": latest.get("error_message") if latest else None,
        "last_prompt": latest.get("project_request") if latest else None,
        "build_sessions": build_sessions,
        "selected_session_id": latest["id"] if latest else None,
        "project_context": project_context,
        "active_output_tab": review_stage,
        "ai_factory_view": initial_view,
        "review_stage": review_stage,
        "live_phase_message": None,
        "live_elapsed_sec": None,
    }


def get_workspace_session(workspace_path=None):
    ws = workspace_path or st.session_state.get("current_workspace")
    if not ws:
        return None
    resolved = str(Path(ws).resolve())
    sessions = st.session_state.setdefault("workspace_sessions", {})
    if resolved not in sessions:
        sessions[resolved] = _hydrate_workspace_session(resolved)
    return sessions[resolved]


def refresh_workspace_history(workspace_path=None):
    ws = workspace_path or st.session_state.get("current_workspace")
    if not ws:
        return None
    resolved = str(Path(ws).resolve())
    ws_session = get_workspace_session(resolved)
    ws_session["chat_history"] = get_chat_history(resolved)
    ws_session["build_sessions"] = get_build_sessions(resolved)
    return ws_session


def reset_workflow_state(ws_session):
    ws_session["agent_statuses"] = default_agent_statuses()
    ws_session["agent_outputs"] = {}
    ws_session["active_agent"] = None
    ws_session["last_error"] = None
    ws_session["live_phase_message"] = None
    ws_session["live_elapsed_sec"] = None
    ws_session["_last_event_seq"] = 0


def load_recent_workspaces():
    if not RECENT_WORKSPACES_FILE.exists():
        return []
    try:
        data = json.loads(RECENT_WORKSPACES_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        valid = []
        for item in data:
            p = Path(item.get("path", ""))
            if p.exists() and p.is_dir():
                valid.append(
                    {
                        "name": item.get("name") or p.name,
                        "path": str(p.resolve()),
                        "last_opened": item.get("last_opened", ""),
                    }
                )
        return valid[:MAX_RECENT_WORKSPACES]
    except Exception:
        return []


def save_recent_workspace(workspace_path):
    resolved = str(Path(workspace_path).resolve())
    name = Path(resolved).name or resolved
    existing = [w for w in load_recent_workspaces() if w["path"] != resolved]
    entry = {
        "name": name,
        "path": resolved,
        "last_opened": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    updated = [entry] + existing
    RECENT_WORKSPACES_FILE.parent.mkdir(parents=True, exist_ok=True)
    RECENT_WORKSPACES_FILE.write_text(
        json.dumps(updated[:MAX_RECENT_WORKSPACES], indent=2),
        encoding="utf-8",
    )


def select_workspace(workspace_path):
    resolved = str(Path(workspace_path).resolve())
    st.session_state["current_workspace"] = resolved
    st.session_state["active_nav"] = "Overview"
    st.session_state["selected_file_rel"] = None
    st.session_state.pop("selected_file_radio", None)
    st.session_state["picker_error"] = None
    get_workspace_session(resolved)
    save_recent_workspace(resolved)


def list_workspace_files(workspace_path):
    root = Path(workspace_path)
    if not root.exists() or not root.is_dir():
        return []
    files = []
    for path in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path.relative_to(root))
    return files


def get_workspace_info(workspace_path):
    root = Path(workspace_path)
    if not root.exists() or not root.is_dir():
        return {"exists": False, "file_count": 0, "extensions": [], "last_modified": "N/A"}

    files = list_workspace_files(root)
    exts = sorted({f.suffix.lower() for f in files if f.suffix})[:5]
    latest_mtime = root.stat().st_mtime
    for rel in files:
        try:
            mtime = (root / rel).stat().st_mtime
            if mtime > latest_mtime:
                latest_mtime = mtime
        except OSError:
            pass

    return {
        "exists": True,
        "file_count": len(files),
        "extensions": exts,
        "last_modified": datetime.fromtimestamp(latest_mtime).strftime("%b %d, %Y %H:%M"),
    }
