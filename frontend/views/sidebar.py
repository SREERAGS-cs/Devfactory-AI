import html
from pathlib import Path
import streamlit as st

from frontend.state import AGENTS, get_effective_statuses, get_workspace_session
from frontend.styles import LOGO_SVG, render_html

NAV_ITEMS = [
    ("Overview", "🏠"),
    ("AI Factory", "⚡"),
    ("Generated Files", "📁"),
    ("Execution Results", "📊"),
    ("History", "🕘"),
]

STATUS_LABELS = {
    "waiting": "Waiting",
    "running": "Running",
    "needs_input": "Needs Input",
    "awaiting_approval": "Review",
    "interrupted": "Interrupted",
    "completed": "Done",
    "failed": "Failed",
}


def render_sidebar():
    ws_path = st.session_state.get("current_workspace")
    ws_name = Path(ws_path).name if ws_path else "None"
    ws_session = get_workspace_session(ws_path)
    statuses = get_effective_statuses(ws_session)

    with st.sidebar:
        render_html(
            f"""
            <div class="df-brand-row" style="margin-bottom: 0.35rem;">
                {LOGO_SVG}
                <div>
                    <p class="df-brand-title">DevFactory AI</p>
                    <p class="df-brand-sub">SDLC Orchestrator</p>
                </div>
            </div>
            <div class="df-ws-box">
                <div class="df-ws-label">Active Workspace</div>
                <div class="df-ws-name">📁 {html.escape(ws_name)}</div>
                <div class="df-ws-path">{html.escape(str(ws_path or ''))}</div>
            </div>
            """
        )

        if st.button("← Back to Workspaces", key="btn_switch_ws", use_container_width=True):
            st.session_state["current_workspace"] = None
            st.session_state["active_nav"] = "Overview"
            st.rerun()

        st.caption("NAVIGATION")
        active_nav = st.session_state.get("active_nav", "Overview")
        for label, icon in NAV_ITEMS:
            btn_type = "primary" if active_nav == label else "secondary"
            if st.button(f"{icon}  {label}", key=f"nav_{label}", type=btn_type, use_container_width=True):
                st.session_state["active_nav"] = label
                st.rerun()

        render_html("<div style='height: 0.5rem;'></div>")
        st.caption("AGENT PIPELINE")

        rows_html = []
        for agent in AGENTS:
            status = statuses.get(agent["key"], "waiting")
            status_text = STATUS_LABELS.get(status, "Waiting")
            rows_html.append(
                f'<div class="df-sidebar-agent">'
                f'<span>{agent["icon"]} {html.escape(agent["name"])}</span>'
                f'<span style="display:inline-flex;align-items:center;gap:0.4rem;font-size:0.74rem;color:#94A3B8;">'
                f'{status_text}<span class="df-dot {status}"></span>'
                f'</span></div>'
            )
        render_html("".join(rows_html))
