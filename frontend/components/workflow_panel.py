import html
import streamlit as st

from frontend.state import AGENTS, get_effective_statuses
from frontend.styles import render_html

STATUS_TEXT = {
    "waiting": "Waiting",
    "running": "Running",
    "needs_input": "Input",
    "awaiting_approval": "Review",
    "interrupted": "Interrupted",
    "completed": "Done",
    "failed": "Failed",
}


def render_workflow_panel(ws_session, container=None):
    """Render a compact, non-overflowing 6-agent live execution panel."""
    target = container if container is not None else st
    statuses = get_effective_statuses(ws_session)
    active_key = ws_session.get("active_agent")
    last_error = ws_session.get("last_error")

    completed_count = sum(1 for a in AGENTS if statuses.get(a["key"]) == "completed")
    active_meta = next((a for a in AGENTS if a["key"] == active_key), None) if active_key else None

    if active_meta:
        active_status = STATUS_TEXT.get(statuses.get(active_key, "waiting"), "Waiting")
        phase_msg = ws_session.get("live_phase_message")
        elapsed = ws_session.get("live_elapsed_sec")
        if statuses.get(active_key) == "running" and phase_msg:
            elapsed_txt = f" ({elapsed:.1f}s)" if elapsed is not None else ""
            summary_line = f"{active_meta['icon']} {html.escape(phase_msg)}{elapsed_txt}"
        else:
            summary_line = f"{active_meta['icon']} {html.escape(active_meta['name'])} • {active_status}"
    elif completed_count == len(AGENTS):
        summary_line = "✅ All 6 completed"
    else:
        summary_line = f"{completed_count}/{len(AGENTS)} completed"

    rows_html = []
    for agent in AGENTS:
        status = statuses.get(agent["key"], "waiting")
        badge = STATUS_TEXT.get(status, "Waiting")
        rows_html.append(
            f'<div class="df-agent-row {status}">'
            f'<div style="display:flex;align-items:center;gap:0.42rem;min-width:0;overflow:hidden;">'
            f'<span style="font-size:0.82rem;flex-shrink:0;">{agent["icon"]}</span>'
            f'<span style="font-size:0.78rem;font-weight:600;color:#F1F5F9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{html.escape(agent["name"])}</span>'
            f'</div>'
            f'<span style="display:inline-flex;align-items:center;gap:0.32rem;font-size:0.7rem;font-weight:600;color:#CBD5E1;flex-shrink:0;">'
            f'{badge}<span class="df-dot {status}"></span>'
            f'</span>'
            f'</div>'
        )

    with target.container(border=True):
        ctx = ws_session.get("project_context") if ws_session else None
        sid = ws_session.get("selected_session_id") if ws_session else None
        source = "project_context.stage_statuses" if ctx is not None else "ws_session.agent_statuses"
        failed_stage = next((a["key"] for a in AGENTS if statuses.get(a["key"]) == "failed"), None)
        render_stage = active_key or failed_stage or (ctx.last_completed_stage if ctx else None)
        if render_stage and render_stage in statuses:
            print(
                f"[UI RENDER] [session={sid}] source={source} "
                f"{render_stage.title()} status = {statuses.get(render_stage)} "
                f"coding={statuses.get('coding')}",
                flush=True,
            )
        render_html(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.25rem;">'
            f'<span style="font-size:0.84rem;font-weight:600;color:#F1F5F9;">Live Execution</span>'
            f'<span style="font-size:0.72rem;color:#94A3B8;">{completed_count}/{len(AGENTS)}</span>'
            f'</div>'
            f'<div style="font-size:0.74rem;color:#94A3B8;margin-bottom:0.55rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{summary_line}</div>'
            f'{"".join(rows_html)}'
        )
        if last_error and any(v == "failed" for v in statuses.values()):
            st.error(last_error)

        disc = ctx.discovery_report if ctx else None
        if disc and statuses.get("coding") in ("running", "completed", "failed"):
            rel_files = disc.get("relevant_files", [])
            strat = "Modify Existing" if disc.get("strategy") == "modify_existing" else "Create New"
            st.caption(
                f"🔍 Discovery: {disc.get('analyzed_files_count', 0)} inspected • "
                f"{len(rel_files)} relevant ({strat})"
            )
            for rf in rel_files[:3]:
                st.caption(f"• `{rf['path']}` — {', '.join(rf.get('reasons', [])[:2])}")

        trace = getattr(ctx, "execution_trace", None) or []
        cycles = getattr(ctx, "correction_cycles", 0) or 0
        handoff = getattr(ctx, "handoff_context", None)
        if trace or cycles or handoff:
            if cycles:
                st.caption(f"🔁 Test/Debug Correction Cycles: {cycles}")
            if handoff and statuses.get(handoff.get("target_stage")) == "running":
                st.caption(
                    f"↪ Handoff: {handoff.get('from_agent')} → {str(handoff.get('target_stage', '')).title()}"
                )
            with st.expander(f"Execution Trace ({len(trace)})", expanded=False):
                for entry in trace[-6:]:
                    test_flag = ""
                    if entry.get("test_passed") is True:
                        test_flag = " • tests: pass"
                    elif entry.get("test_passed") is False:
                        test_flag = " • tests: fail"
                    handoff_txt = f" → {entry['handoff_to']}" if entry.get("handoff_to") else ""
                    st.caption(
                        f"#{entry.get('transition')} {str(entry.get('stage', '')).title()} "
                        f"[{entry.get('status')}{handoff_txt}] • {entry.get('tool_calls', 0)} tools{test_flag}"
                    )
