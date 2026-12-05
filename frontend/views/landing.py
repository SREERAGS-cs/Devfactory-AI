import html
from pathlib import Path
import streamlit as st

from frontend.state import (
    get_workspace_info,
    load_recent_workspaces,
    select_workspace,
)
from frontend.styles import LOGO_SVG, render_html
from frontend.workspace_picker import create_workspace_folder, pick_folder_native


def render_landing_screen():
    render_html(
        f"""
        <div style="padding: 0.25rem 0 1.25rem 0;">
            <div class="df-brand-row" style="margin-bottom: 1.5rem;">
                {LOGO_SVG}
                <div>
                    <p class="df-brand-title">DevFactory AI</p>
                    <p class="df-brand-sub">Agentic Software Development Ecosystem</p>
                </div>
            </div>
            <div class="df-hero-badge">⚡ 6 Specialized SDLC Agents</div>
            <h1 class="df-hero-title">Build software with an autonomous engineering team.</h1>
            <p class="df-hero-desc">
                Select an existing project folder or create a new isolated workspace.
                Requirements, Architecture, Coding, Testing, Debugging, and Documentation agents
                collaborate directly inside your chosen directory.
            </p>
        </div>
        """
    )

    if st.session_state.get("picker_error"):
        st.warning(st.session_state["picker_error"])
        st.session_state["picker_error"] = None

    col_create, col_open = st.columns(2, gap="large")

    with col_create:
        _render_create_workspace_card()

    with col_open:
        _render_open_workspace_card()

    render_html("<div style='height: 1.25rem;'></div>")
    _render_recent_workspaces()


def _render_create_workspace_card():
    if "create_parent_input" not in st.session_state:
        st.session_state["create_parent_input"] = st.session_state.get("create_parent_dir") or ""
    if st.session_state.get("pending_create_parent"):
        st.session_state["create_parent_input"] = st.session_state.pop("pending_create_parent")

    with st.container(border=True):
        st.subheader("✨ Create New Workspace")
        st.caption("Create a new project folder inside any directory on your computer.")

        p_col1, p_col2 = st.columns([0.74, 0.26], vertical_alignment="bottom")
        with p_col1:
            parent_dir = st.text_input(
                "Parent Directory",
                key="create_parent_input",
                placeholder="Select with Browse or paste a parent directory path...",
            )
        with p_col2:
            if st.button("Browse", key="browse_create_parent", use_container_width=True):
                picked, err = pick_folder_native(parent_dir)
                if err:
                    st.session_state["picker_error"] = err
                elif picked:
                    st.session_state["create_parent_dir"] = picked
                    st.session_state["pending_create_parent"] = picked
                    st.rerun()

        ws_name = st.text_input(
            "New Workspace / Folder Name",
            key="create_ws_name_input",
            placeholder="e.g. Question-Paper-Setting-System",
        )

        if ws_name.strip() and parent_dir.strip():
            preview = str(Path(parent_dir.strip()).expanduser() / ws_name.strip())
            st.caption(f"**Target Path Preview:** `{preview}`")
        else:
            st.caption("**Target Path Preview:** Enter a parent directory and folder name.")

        if st.button(
            "Create Workspace",
            type="primary",
            key="btn_create_ws",
            use_container_width=True,
        ):
            try:
                created_path = create_workspace_folder(parent_dir, ws_name)
                select_workspace(created_path)
                st.rerun()
            except FileExistsError as exc:
                st.warning(str(exc))
            except (ValueError, PermissionError, OSError) as exc:
                st.error(str(exc))


def _render_open_workspace_card():
    if "open_ws_input" not in st.session_state:
        st.session_state["open_ws_input"] = st.session_state.get("open_ws_path", "")
    elif st.session_state.get("open_ws_path"):
        st.session_state["open_ws_input"] = st.session_state["open_ws_path"]
    default_open = st.session_state.get("open_ws_path") or ""
    with st.container(border=True):
        st.subheader("📂 Open Existing Workspace")
        st.caption("Connect DevFactory AI to an existing project directory on your machine.")

        o_col1, o_col2 = st.columns([0.74, 0.26], vertical_alignment="bottom")
        with o_col1:
            existing_path = st.text_input(
    "Workspace Folder Path",
    key="open_ws_input",
    placeholder="Select with Browse or paste a folder path...",
)
        with o_col2:
            if st.button("Browse", key="browse_existing_ws", use_container_width=True):
                picked, err = pick_folder_native(existing_path or str(Path.cwd()))
                if err:
                    st.session_state["picker_error"] = err
                elif picked:
                    st.session_state["open_ws_path"] = picked
                    st.rerun()

        if existing_path.strip():
            info = get_workspace_info(existing_path.strip())
            if info["exists"]:
                exts = ", ".join(info["extensions"]) if info["extensions"] else "No files yet"
                st.caption(f"Ready • {info['file_count']} files • {exts} • Updated {info['last_modified']}")
            else:
                st.caption("Folder does not exist yet. Verify the path or use Browse.")
        else:
            st.caption("Choose any local folder to inspect or extend with DevFactory AI.")

        if st.button(
            "Open Workspace",
            type="primary",
            key="btn_open_ws",
            use_container_width=True,
        ):
            target = Path(existing_path.strip()).expanduser()
            if not existing_path.strip() or not target.exists() or not target.is_dir():
                st.error("Please select a valid existing directory.")
            else:
                select_workspace(str(target.resolve()))
                st.rerun()


def _render_recent_workspaces():
    recents = load_recent_workspaces()
    st.markdown("#### Recent Workspaces")

    if not recents:
        with st.container(border=True):
            st.caption("No recent workspaces yet. Create or open a folder above to get started.")
        return

    cols = st.columns(3, gap="medium")
    for idx, ws in enumerate(recents):
        info = get_workspace_info(ws["path"])
        exts = " • ".join(info["extensions"][:3]) if info["extensions"] else "Empty"
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"**📁 {ws['name']}**")
                render_html(
                    f'<div class="df-ws-path" style="margin-bottom: 0.45rem;">{html.escape(ws["path"])}</div>'
                    f'<div style="font-size: 0.78rem; color: #94A3B8; margin-bottom: 0.5rem;">'
                    f'{info["file_count"]} files • {html.escape(exts)}</div>'
                )
                if st.button("Open", key=f"open_recent_{idx}", use_container_width=True):
                    select_workspace(ws["path"])
                    st.rerun()
