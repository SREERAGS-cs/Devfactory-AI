import html
from pathlib import Path
import streamlit as st

from backend.orchestrator.project_context import ProjectContext, REVIEW_TITLES, STAGE_ORDER
from backend.services.request_classifier import classify_user_request
from frontend.components.workflow_panel import render_workflow_panel
from frontend.execution_manager import (
    drain_worker_events,
    is_worker_active,
    run_single_agent_task,
    start_pipeline_worker,
)
from frontend.history_store import (
    add_chat_message,
    create_build_session,
    save_project_context,
    session_to_results_dict,
)
from frontend.state import (
    AGENTS,
    get_effective_statuses,
    get_workspace_info,
    get_workspace_session,
    list_workspace_files,
    refresh_workspace_history,
    reset_workflow_state,
)
from frontend.styles import render_html

LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".json": "json",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".sh": "bash",
    ".txt": "text",
}


def render_main_interface():
    ws_path = st.session_state.get("current_workspace")
    ws_session = get_workspace_session(ws_path)
    active_nav = st.session_state.get("active_nav", "Overview")

    if active_nav == "Overview":
        _render_overview(ws_path, ws_session)
    elif active_nav == "AI Factory":
        _render_ai_factory(ws_path, ws_session)
    elif active_nav == "Generated Files":
        _render_generated_files(ws_path)
    elif active_nav == "Execution Results":
        _render_execution_results(ws_session)
    elif active_nav == "History":
        _render_history(ws_path, ws_session)


def _render_overview(ws_path, ws_session):
    ws_name = Path(ws_path).name
    info = get_workspace_info(ws_path)
    completed_count = sum(1 for v in ws_session["agent_statuses"].values() if v == "completed")

    render_html(
        f"""
        <div style="margin-bottom: 1rem;">
            <div class="df-hero-badge">Workspace Overview</div>
            <h2 style="margin: 0 0 0.25rem 0; font-weight: 700; color: #F1F5F9;">{html.escape(ws_name)}</h2>
            <div class="df-ws-path">{html.escape(ws_path)}</div>
        </div>
        """
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            render_html(
                f'<div class="df-stat-value">{info["file_count"]}</div>'
                f'<div class="df-stat-label">Workspace Files</div>'
            )
    with c2:
        with st.container(border=True):
            render_html(
                f'<div class="df-stat-value">{completed_count} / {len(AGENTS)}</div>'
                f'<div class="df-stat-label">Agents Completed (Last Run)</div>'
            )
    with c3:
        with st.container(border=True):
            render_html(
                f'<div class="df-stat-value" style="font-size: 1.1rem; padding-top: 0.25rem;">{html.escape(info["last_modified"])}</div>'
                f'<div class="df-stat-label">Last Modified</div>'
            )

    render_html("<div style='height: 1rem;'></div>")
    st.subheader("Specialized SDLC Agents")

    cols = st.columns(3, gap="medium")
    for idx, agent in enumerate(AGENTS):
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"**{agent['icon']} {agent['full_name']}**")
                st.caption(agent["description"])

    render_html("<div style='height: 0.5rem;'></div>")
    if st.button("Open AI Factory", type="primary", key="overview_to_factory"):
        st.session_state["active_nav"] = "AI Factory"
        st.rerun()

    render_html("<div style='height: 1rem;'></div>")
    st.subheader("Recent Activity")
    sessions = ws_session.get("build_sessions", [])
    if not sessions:
        with st.container(border=True):
            st.caption("No build activity recorded for this workspace yet.")
    else:
        for sess in sessions[:5]:
            status_icon = "✅" if sess["status"] == "completed" else ("❌" if sess["status"] == "failed" else "⏳")
            with st.container(border=True):
                st.markdown(f"**{status_icon} {sess['project_request'][:120]}**")
                st.caption(f"Session #{sess['id']} • Status: {sess['status'].title()} • Started: {sess['started_at']}")


STARTER_PROMPTS = [
    (
        "📋 CLI Task Manager",
        "Build a CLI task manager in Python with JSON persistence, priority tags, and unit tests.",
    ),
    (
        "🎓 Student Gradebook",
        "Create a student gradebook module in Python with GPA calculation, validation, and reporting.",
    ),
    (
        "🔗 URL Shortener",
        "Build a URL shortener service in Python with in-memory storage, collision handling, and pytest suite.",
    ),
]


STAGE_TAB_LABELS = {
    "requirements": "📋 Req",
    "design": "📐 Design",
    "coding": "⚡ Code",
    "testing": "🧪 Test",
    "debugging": "🔍 Debug",
    "documentation": "📘 Docs",
}


def _compute_execution_badge(ws_session):
    statuses = get_effective_statuses(ws_session)
    ctx = ws_session.get("project_context")
    if any(v == "running" for v in statuses.values()):
        return "Running", "running"
    if any(v == "interrupted" for v in statuses.values()):
        return "Interrupted", "interrupted"
    if any(v == "failed" for v in statuses.values()):
        return "Failed", "failed"
    if any(v == "needs_input" for v in statuses.values()):
        return "Awaiting Input", "needs_input"
    if ctx and ctx.pending_approval:
        return "Awaiting Approval", "awaiting_approval"
    if ctx and ctx.pending_review:
        return "Stage Review", "awaiting_approval"
    if all(statuses.get(a["key"]) == "completed" for a in AGENTS):
        return "Completed", "completed"
    return "Idle", "waiting"


def _apply_pipeline_outcome(ws_path, ws_session, outcome):
    refresh_workspace_history(ws_path)
    ws_session["live_phase_message"] = None
    ws_session["live_elapsed_sec"] = None
    ws_session["active_agent"] = None
    project_context = ws_session.get("project_context")

    if outcome == "needs_input":
        ws_session["ai_factory_view"] = "chat"
    elif outcome == "awaiting_approval" and project_context and project_context.pending_approval:
        ws_session["review_stage"] = project_context.pending_approval["stage"]
        ws_session["ai_factory_view"] = "review"
    elif outcome == "stage_review" and project_context and project_context.pending_review:
        ws_session["review_stage"] = project_context.pending_review
        ws_session["ai_factory_view"] = "review"
    elif outcome == "completed" and project_context:
        ws_session["ai_factory_view"] = "chat"
        results_dict = dict(project_context.stage_outputs)
        if "coding" in results_dict:
            results_dict["code"] = results_dict["coding"]
        results_dict["created_files"] = list(project_context.created_files)
        ws_session["last_results"] = results_dict
    elif outcome == "failed":
        ws_session["ai_factory_view"] = "chat"


@st.fragment(run_every=0.5)
def _render_live_execution_fragment(ws_path, ws_session):
    _, outcome = drain_worker_events(ws_path, ws_session)
    render_workflow_panel(ws_session)
    if outcome is not None:
        _apply_pipeline_outcome(ws_path, ws_session, outcome)
        st.rerun(scope="app")


def _render_ai_factory(ws_path, ws_session):
    _, pending_outcome = drain_worker_events(ws_path, ws_session)
    if pending_outcome is not None:
        _apply_pipeline_outcome(ws_path, ws_session, pending_outcome)
        st.rerun()

    project_context = ws_session.get("project_context")
    sid = ws_session.get("selected_session_id")
    worker_running = is_worker_active(ws_path, sid)

    if ws_session.get("ai_factory_view", "chat") == "review" and not worker_running:
        _render_full_screen_stage_review(ws_path, ws_session, project_context)
        return

    ws_name = Path(ws_path).name
    badge_text, badge_cls = _compute_execution_badge(ws_session)
    project_label = (
        ws_session.get("last_prompt")[:56] + "..."
        if ws_session.get("last_prompt") and len(ws_session["last_prompt"]) > 56
        else (ws_session.get("last_prompt") or ws_name)
    )

    # Compact Top Header
    has_pending_review = bool(
        project_context and (project_context.pending_approval or project_context.pending_review)
    )
    if has_pending_review:
        h_col1, h_rev, h_col2 = st.columns([0.68, 0.17, 0.15], vertical_alignment="center")
    else:
        h_col1, h_col2 = st.columns([0.85, 0.15], vertical_alignment="center")

    with h_col1:
        render_html(
            f'<div class="df-ide-header" style="margin-bottom:0;">'
            f'<div class="df-ide-title-group">'
            f'<span class="df-ide-title">⚡ {html.escape(project_label)}</span>'
            f'<span class="df-ide-ws">📁 {html.escape(ws_name)}</span>'
            f'</div>'
            f'<span class="df-pill {badge_cls}">{badge_text}</span>'
            f'</div>'
        )
    if has_pending_review:
        rev_stage = (
            project_context.pending_approval["stage"]
            if project_context.pending_approval
            else project_context.pending_review
        )
        with h_rev:
            if st.button("Open Review →", type="primary", key="btn_open_pending_review", use_container_width=True):
                ws_session["review_stage"] = rev_stage
                ws_session["ai_factory_view"] = "review"
                st.rerun()
    with h_col2:
        if st.button("+ New Build", key="btn_new_build_ide", use_container_width=True):
            reset_workflow_state(ws_session)
            ws_session["project_context"] = None
            ws_session["last_prompt"] = None
            ws_session["ai_factory_view"] = "chat"
            ws_session["review_stage"] = "requirements"
            st.rerun()

    render_html("<div style='height: 0.35rem;'></div>")

    # Chat-First Layout: 75% Chat | 25% Compact Live Execution
    col_chat, col_exec = st.columns([0.75, 0.25], gap="medium")

    with col_exec:
        if worker_running:
            _render_live_execution_fragment(ws_path, ws_session)
        else:
            pipeline_placeholder = st.empty()
            render_workflow_panel(ws_session, container=pipeline_placeholder)

    with col_chat:
        _render_conversation_panel(ws_path, ws_session, project_context, worker_running=worker_running)
        if not worker_running:
            _render_single_agent_panel(ws_path, ws_session, project_context)


def _render_single_agent_panel(ws_path, ws_session, project_context):
    with st.expander("🎯 Run Single Agent Independently", expanded=False):
        agent_options = {a["key"]: f"{a['icon']} {a['name']}" for a in AGENTS}
        selected_key = st.selectbox(
            "Select Agent",
            options=list(agent_options.keys()),
            format_func=lambda k: agent_options[k],
            key="single_agent_select",
        )
        single_task = st.text_input(
            "Task Description",
            key="single_agent_task_input",
            placeholder="e.g., Run tests for attendance.py, or document this repository...",
        )
        if st.button("Run Selected Agent", key="btn_run_single_agent", use_container_width=True):
            if not single_task.strip():
                st.warning("Please enter a task description.")
            else:
                sid = ws_session.get("selected_session_id")
                res, updated_ctx = run_single_agent_task(
                    ws_path,
                    selected_key,
                    single_task.strip(),
                    project_context=project_context,
                    session_id=sid,
                )
                ws_session["project_context"] = updated_ctx
                ws_session["last_single_agent_result"] = res.to_dict()
                ws_session["last_single_agent_stage"] = selected_key
                add_chat_message(ws_path, "user", f"[{agent_options[selected_key]}] {single_task.strip()}", session_id=sid)
                summary_msg = res.output or res.reason or res.error or f"Completed with status: {res.status}"
                add_chat_message(ws_path, "assistant", f"**{agent_options[selected_key]} ({res.status}):**\n\n{summary_msg}", session_id=sid)
                refresh_workspace_history(ws_path)
                st.rerun()

        last_res = ws_session.get("last_single_agent_result")
        if last_res:
            status = last_res.get("status")
            st.caption(f"Last independent run status: `{status}`")
            if status == "needs_input" and last_res.get("questions"):
                st.info("Clarification needed:\n" + "\n".join(f"- {q}" for q in last_res["questions"]))
            elif status == "failed":
                st.error(last_res.get("reason") or last_res.get("error") or "Agent failed.")
            elif status == "handoff":
                target = last_res.get("target_stage") or last_res.get("target_agent")
                st.warning(f"Suggested handoff to **{target}**: {last_res.get('reason', '')}")
                if target and st.button(f"Run Suggested Agent ({target})", key="btn_run_handoff_target"):
                    sid = ws_session.get("selected_session_id")
                    h_res, updated_ctx = run_single_agent_task(
                        ws_path,
                        target,
                        last_res.get("reason") or "Continue from handoff",
                        project_context=ws_session.get("project_context"),
                        session_id=sid,
                    )
                    ws_session["project_context"] = updated_ctx
                    ws_session["last_single_agent_result"] = h_res.to_dict()
                    refresh_workspace_history(ws_path)
                    st.rerun()
            trace = last_res.get("tool_trace") or []
            if trace:
                st.caption(f"Tools executed ({len(trace)}): " + ", ".join(t.get("tool_name", "?") for t in trace))


def _render_conversation_panel(ws_path, ws_session, project_context, worker_running=False):
    chat_history = ws_session["chat_history"]

    if st.session_state.pop("clear_ai_factory_prompt", False):
        st.session_state["ai_factory_prompt_input"] = ""
    if st.session_state.get("pending_ai_factory_prompt"):
        st.session_state["ai_factory_prompt_input"] = st.session_state.pop("pending_ai_factory_prompt")

    if not chat_history:
        with st.container(border=True):
            render_html('<div class="df-hero-badge">Ready to Build</div>')
            st.markdown("#### What would you like DevFactory AI to engineer?")
            st.caption("Describe your software idea below, or pick a starter prompt:")
            p_cols = st.columns(3, gap="small")
            for idx, (label, prompt_text) in enumerate(STARTER_PROMPTS):
                with p_cols[idx]:
                    if st.button(label, key=f"starter_prompt_{idx}", use_container_width=True):
                        st.session_state["pending_ai_factory_prompt"] = prompt_text
                        st.rerun()
    else:
        with st.container(height=385, border=True):
            for msg in chat_history:
                role = "user" if msg["role"] == "user" else "assistant"
                with st.chat_message(role):
                    if msg.get("created_at"):
                        st.caption(msg["created_at"])
                    st.markdown(msg["content"])

    # Clarification mode: answer directly in the conversation composer
    if project_context and project_context.pending_clarification:
        clar = project_context.pending_clarification
        session_id = ws_session.get("selected_session_id")
        with st.container(border=True):
            st.markdown(f"**❓ Clarification Needed ({clar['stage'].title()} Stage)**")
            for i, q in enumerate(clar["questions"], 1):
                st.caption(f"{i}. {q}")
            answer = st.text_area(
                "Your Answer",
                key="clarification_answer_input",
                placeholder="Type your answer to continue...",
                height=82,
                label_visibility="collapsed",
            )
            c1, c2 = st.columns(2, gap="small")
            with c1:
                if st.button("Send Answer ⚡", type="primary", key="btn_submit_clarification", use_container_width=True):
                    if not answer.strip():
                        st.warning("Please enter an answer or click 'Use Defaults'.")
                        return
                    project_context.record_clarification(clar["stage"], clar["questions"], answer)
                    add_chat_message(ws_path, "user", answer.strip(), session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with c2:
                if st.button("Use Defaults", key="btn_skip_clarification", use_container_width=True):
                    default_ans = "Proceed with suggested engineering defaults."
                    project_context.record_clarification(clar["stage"], clar["questions"], default_ans)
                    add_chat_message(ws_path, "user", default_ans, session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
        return

    # Interrupted / Failed session recovery banner
    resume_summary = project_context.get_resume_summary() if project_context else None
    is_resumable = bool(
        resume_summary
        and resume_summary["resume_stage"] is not None
        and resume_summary["resume_state"] in ("interrupted", "failed")
        and not (project_context.pending_clarification or project_context.pending_approval or project_context.pending_review)
    )
    if is_resumable:
        r_stage = resume_summary["resume_stage"]
        r_state = resume_summary["resume_state"]
        completed_list = resume_summary["completed_stages"]
        done_txt = (
            f" {', '.join(completed_list)} {'has' if len(completed_list) == 1 else 'have'} already been completed."
            if completed_list
            else ""
        )
        session_id = ws_session.get("selected_session_id")
        with st.container(border=True):
            st.warning(
                f"Your previous build was **{r_state}** during **{r_stage.title()}**.{done_txt}"
            )
            r_col1, r_col2 = st.columns([0.55, 0.45], gap="small")
            with r_col1:
                if st.button(
                    f"▶ Continue from {r_stage.title()} ⚡",
                    type="primary",
                    key="btn_resume_build",
                    use_container_width=True,
                ):
                    project_context.prepare_resume()
                    add_chat_message(ws_path, "user", f"Continue build from {r_stage.title()}.", session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with r_col2:
                if st.button("Start New Build", key="btn_start_fresh_build", use_container_width=True):
                    reset_workflow_state(ws_session)
                    ws_session["project_context"] = None
                    ws_session["last_prompt"] = None
                    ws_session["ai_factory_view"] = "chat"
                    st.rerun()

    if worker_running:
        st.info("⏳ Agent execution is in progress. Live Execution updates automatically.")
        return

    # Standard message / new build composer
    has_active_review = bool(project_context and (project_context.pending_approval or project_context.pending_review))
    placeholder_text = (
        "Add instructions or context for the current project..."
        if has_active_review
        else "Describe your software project idea, features, language, or constraints..."
    )
    btn_label = "Send Instruction ⚡" if has_active_review else "Start Building ⚡"

    with st.container(border=True):
        project_idea = st.text_area(
            "Project Idea",
            key="ai_factory_prompt_input",
            placeholder=placeholder_text,
            height=74,
            label_visibility="collapsed",
        )
        c_hint, c_btn = st.columns([0.66, 0.34], vertical_alignment="center")
        with c_hint:
            st.caption(f"Target workspace: `{Path(ws_path).name}`")
        with c_btn:
            submitted = st.button(
                btn_label,
                type="primary",
                key="btn_start_building",
                use_container_width=True,
            )

    if submitted:
        idea = project_idea.strip()
        if not idea:
            st.warning("Please enter a message before submitting.")
            return

        st.session_state["clear_ai_factory_prompt"] = True

        # If a build is currently paused for review and user sends extra instructions in chat
        if has_active_review:
            session_id = ws_session.get("selected_session_id")
            project_context.clarifications.append(
                {
                    "stage": project_context.current_stage,
                    "questions": ["Additional user instruction"],
                    "answer": idea,
                    "timestamp": "",
                }
            )
            add_chat_message(ws_path, "user", idea, session_id=session_id)
            add_chat_message(
                ws_path,
                "assistant",
                "Noted — I've added your instructions to the shared project context. Open the pending review when ready.",
                session_id=session_id,
            )
            save_project_context(session_id, project_context.to_dict(), status="running")
            refresh_workspace_history(ws_path)
            st.rerun()

        # If user types 'continue' or 'resume' while an interrupted/failed build is active
        if is_resumable and idea.lower() in ("continue", "resume", "continue build", "resume build"):
            session_id = ws_session.get("selected_session_id")
            r_stage = resume_summary["resume_stage"]
            project_context.prepare_resume()
            add_chat_message(ws_path, "user", idea, session_id=session_id)
            save_project_context(session_id, project_context.to_dict(), status="running")
            refresh_workspace_history(ws_path)
            _start_background_execution(ws_path, ws_session, session_id, project_context)
            return

        # Classify request before starting a new software development workflow
        classification = classify_user_request(idea)
        if classification.intent != "DEVELOPMENT_REQUEST":
            active_sid = ws_session.get("selected_session_id")
            add_chat_message(ws_path, "user", idea, session_id=active_sid)
            add_chat_message(ws_path, "assistant", classification.reply, session_id=active_sid)
            refresh_workspace_history(ws_path)
            st.rerun()
            return

        ws_session["last_prompt"] = idea
        ws_session["review_stage"] = "requirements"
        reset_workflow_state(ws_session)
        project_context = ProjectContext(initial_prompt=idea)
        ws_session["project_context"] = project_context

        session_id = create_build_session(
            ws_path,
            idea,
            initial_statuses=project_context.stage_statuses,
        )
        ws_session["selected_session_id"] = session_id
        add_chat_message(ws_path, "user", idea, session_id=session_id)
        save_project_context(session_id, project_context.to_dict(), status="running")
        refresh_workspace_history(ws_path)
        _start_background_execution(ws_path, ws_session, session_id, project_context)


def _render_full_screen_stage_review(ws_path, ws_session, project_context):
    stage = ws_session.get("review_stage", "requirements")
    if stage not in STAGE_ORDER:
        stage = "requirements"
    stage_meta = next(a for a in AGENTS if a["key"] == stage)
    statuses = get_effective_statuses(ws_session)
    stage_status = statuses.get(stage, "waiting")
    review_title = REVIEW_TITLES.get(stage, stage.title())

    status_map = {
        "waiting": ("Waiting", "waiting"),
        "running": ("Running", "running"),
        "needs_input": ("Awaiting Input", "needs_input"),
        "awaiting_approval": ("Awaiting Approval", "awaiting_approval"),
        "completed": ("Completed", "completed"),
        "failed": ("Failed", "failed"),
    }
    st_label, st_cls = status_map.get(stage_status, ("Completed", "completed"))

    # Top bar: Back to Chat + Stage Title + Agent Name + Status
    b_col, t_col = st.columns([0.18, 0.82], vertical_alignment="center")
    with b_col:
        if st.button("← Back to Chat", key="btn_back_to_chat", use_container_width=True):
            ws_session["ai_factory_view"] = "chat"
            st.rerun()
    with t_col:
        render_html(
            f'<div class="df-ide-header" style="margin-bottom:0;">'
            f'<div class="df-ide-title-group">'
            f'<span class="df-ide-title">{stage_meta["icon"]} {html.escape(review_title)}</span>'
            f'<span class="df-ide-ws">{html.escape(stage_meta["full_name"])}</span>'
            f'</div>'
            f'<span class="df-pill {st_cls}">{st_label}</span>'
            f'</div>'
        )

    render_html("<div style='height: 0.45rem;'></div>")

    # Stage switcher row
    tab_cols = st.columns(6, gap="small")
    for idx, agent in enumerate(AGENTS):
        key = agent["key"]
        with tab_cols[idx]:
            btn_type = "primary" if stage == key else "secondary"
            if st.button(STAGE_TAB_LABELS[key], key=f"stage_review_tab_{key}", type=btn_type, use_container_width=True):
                ws_session["review_stage"] = key
                st.rerun()

    # Resolve deliverable
    outputs_map = {}
    created_files = []
    if project_context:
        outputs_map = project_context.stage_outputs
        created_files = project_context.created_files
    elif ws_session.get("last_results"):
        lr = ws_session["last_results"]
        outputs_map = {
            "requirements": lr.get("requirements"),
            "design": lr.get("design"),
            "coding": lr.get("code") or lr.get("coding"),
            "testing": lr.get("testing"),
            "debugging": lr.get("debugging"),
            "documentation": lr.get("documentation"),
        }
        created_files = lr.get("created_files", [])

    deliverable = outputs_map.get(stage)
    pending_appr = project_context.pending_approval if project_context else None
    pending_rev = project_context.pending_review if project_context else None
    is_approval_gate = bool(pending_appr and pending_appr.get("stage") == stage)
    is_continuation_gate = bool(pending_rev == stage)

    if is_approval_gate:
        render_html(
            f'<div class="df-approval-banner">'
            f'🛡️ <strong>Approval Required:</strong> Inspect the {html.escape(review_title)} below. '
            f'Approve to advance to the next stage, or request changes.'
            f'</div>'
        )

    # Full-screen independently scrollable deliverable area
    with st.container(height=470, border=True):
        if stage_status == "failed":
            st.error(ws_session.get("last_error") or f"{stage_meta['full_name']} failed.")
            if deliverable:
                st.markdown(deliverable)
        elif deliverable:
            if stage == "coding":
                disc = project_context.discovery_report if project_context else None
                if disc:
                    strat_label = "Modify Existing" if disc.get("strategy") == "modify_existing" else "Create New"
                    st.markdown(
                        f"**🔍 Repository Discovery:** Inspected `{disc.get('analyzed_files_count', 0)}` files "
                        f"• Strategy: `{strat_label}`"
                    )
                    if disc.get("relevant_files"):
                        for rf in disc["relevant_files"]:
                            st.caption(f"• `{rf['path']}` (score={rf['score']}): {', '.join(rf.get('reasons', []))}")
                    applied = disc.get("applied_changes") or {}
                    if applied.get("modified"):
                        st.info(f"Modified existing files: {', '.join(applied['modified'])}")
                    if applied.get("created"):
                        st.success(f"Created new files: {', '.join(applied['created'])}")
                if created_files:
                    st.markdown("**Generated Workspace Files:**")
                    for f in created_files:
                        st.success(f)
                if disc or created_files:
                    st.divider()
            st.markdown(deliverable)
        else:
            st.info(f"No deliverable generated yet for {stage_meta['full_name']}.")

    # Contextual review controls
    session_id = ws_session.get("selected_session_id")

    if is_approval_gate:
        with st.container(border=True):
            mod_feedback = st.text_area(
                "Feedback / Requested Changes (optional)",
                key="approval_mod_input",
                placeholder="Optional: describe any changes needed before approving...",
                height=72,
                label_visibility="collapsed",
            )
            c1, c2, c3 = st.columns([0.4, 0.35, 0.25], gap="small")
            with c1:
                if st.button("Approve & Continue ⚡", type="primary", key="btn_approve_stage", use_container_width=True):
                    project_context.approve_stage(stage)
                    add_chat_message(ws_path, "user", f"Approved {review_title}.", session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with c2:
                if st.button("Request Changes", key="btn_request_mods", use_container_width=True):
                    if not mod_feedback.strip():
                        st.warning("Enter feedback above before requesting changes.")
                        return
                    project_context.request_stage_modification(stage, mod_feedback)
                    add_chat_message(ws_path, "user", f"Requested changes to {review_title}: {mod_feedback.strip()}", session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with c3:
                if st.button("Back to Chat", key="btn_review_back_bottom", use_container_width=True):
                    ws_session["ai_factory_view"] = "chat"
                    st.rerun()

    elif is_continuation_gate:
        with st.container(border=True):
            mod_feedback = st.text_area(
                "Additional Instructions or Changes (optional)",
                key="review_feedback_input",
                placeholder="Optional: request changes to this stage before continuing...",
                height=72,
                label_visibility="collapsed",
            )
            cont_label = "Finish Build ⚡" if stage == "documentation" else "Continue to Next Stage ⚡"
            c1, c2, c3 = st.columns([0.4, 0.35, 0.25], gap="small")
            with c1:
                if st.button(cont_label, type="primary", key="btn_continue_stage", use_container_width=True):
                    project_context.acknowledge_stage_review(stage)
                    add_chat_message(ws_path, "user", f"Reviewed {review_title} and continued.", session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with c2:
                if st.button("Request Changes", key="btn_request_mods", use_container_width=True):
                    if not mod_feedback.strip():
                        st.warning("Enter feedback above before requesting changes.")
                        return
                    project_context.request_stage_modification(stage, mod_feedback)
                    add_chat_message(ws_path, "user", f"Requested changes to {review_title}: {mod_feedback.strip()}", session_id=session_id)
                    save_project_context(session_id, project_context.to_dict(), status="running")
                    refresh_workspace_history(ws_path)
                    _start_background_execution(ws_path, ws_session, session_id, project_context)
            with c3:
                if st.button("Back to Chat", key="btn_review_back_bottom", use_container_width=True):
                    ws_session["ai_factory_view"] = "chat"
                    st.rerun()


def _start_background_execution(ws_path, ws_session, session_id, project_context):
    ws_session["_last_event_seq"] = 0
    started = start_pipeline_worker(ws_path, session_id, project_context)
    if not started:
        st.warning("This build session is already running. Please wait for it to finish.")
        return
    ws_session["ai_factory_view"] = "chat"
    st.rerun()


def _render_generated_files(ws_path):
    st.subheader("Generated Files")
    st.caption("Browse and inspect files inside your isolated workspace.")

    files = list_workspace_files(ws_path)
    if not files:
        st.info("No files found in this workspace yet. Run a build in AI Factory to generate code.")
        return

    rel_strings = [str(f).replace("\\", "/") for f in files]
    col_list, col_view = st.columns([0.32, 0.68], gap="large")

    with col_list:
        with st.container(border=True):
            selected = st.radio(
                "Workspace Files",
                options=rel_strings,
                key="selected_file_radio",
            )

    with col_view:
        if selected:
            target = (Path(ws_path).resolve() / selected).resolve()
            root = Path(ws_path).resolve()
            if target != root and root not in target.parents:
                st.error("Invalid file path.")
                return
            try:
                content = target.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
                return

            lang = LANG_BY_EXT.get(target.suffix.lower(), "text")
            h_col1, h_col2 = st.columns([0.75, 0.25], vertical_alignment="center")
            with h_col1:
                st.markdown(f"**`{selected}`** ({target.stat().st_size} bytes)")
            with h_col2:
                st.download_button(
                    "Download",
                    data=content,
                    file_name=target.name,
                    mime="text/plain",
                    use_container_width=True,
                )
            st.code(content, language=lang)


def _render_execution_results(ws_session):
    st.subheader("Execution Results")
    st.caption("Detailed outputs from SoftwareFactory build sessions in this workspace.")

    sessions = ws_session.get("build_sessions", [])
    selected_session = None
    if sessions:
        session_ids = [s["id"] for s in sessions]
        default_id = ws_session.get("selected_session_id")
        default_idx = session_ids.index(default_id) if default_id in session_ids else 0
        labels = {
            s["id"]: f"Session #{s['id']} • {s['status'].title()} • {s['started_at']} — {s['project_request'][:60]}"
            for s in sessions
        }
        chosen_id = st.selectbox(
            "Build Session",
            options=session_ids,
            index=default_idx,
            format_func=lambda sid: labels[sid],
            key="exec_results_session_select",
        )
        ws_session["selected_session_id"] = chosen_id
        selected_session = next((s for s in sessions if s["id"] == chosen_id), None)
        if selected_session and selected_session.get("status") == "failed" and selected_session.get("error_message"):
            st.error(f"Session #{selected_session['id']} failed: {selected_session['error_message']}")
        results = session_to_results_dict(selected_session)
    else:
        results = ws_session.get("last_results")

    if not results:
        if ws_session.get("last_error") and not sessions:
            st.error(f"Last run failed: {ws_session['last_error']}")
        else:
            st.info("No execution outputs recorded for this session yet. Start a build in AI Factory to see agent outputs.")
        return

    tab_names = [
        "Requirements",
        "Design",
        "Code",
        "Created Files",
        "Testing",
        "Debugging",
        "Documentation",
    ]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.markdown(results.get("requirements") or "_No output_")
    with tabs[1]:
        st.markdown(results.get("design") or "_No output_")
    with tabs[2]:
        st.markdown(results.get("code") or "_No output_")
    with tabs[3]:
        created = results.get("created_files", [])
        if created:
            for item in created:
                st.success(item)
        else:
            st.info("No files recorded.")
    with tabs[4]:
        st.markdown(results.get("testing") or "_No output_")
    with tabs[5]:
        st.markdown(results.get("debugging") or "_No output_")
    with tabs[6]:
        st.markdown(results.get("documentation") or "_No output_")


def _render_history(ws_path, ws_session):
    st.subheader("Workspace History")
    st.caption(f"Persistent build sessions and conversation history for `{Path(ws_path).name}`.")

    sessions = ws_session.get("build_sessions", [])
    st.markdown("#### Build Sessions")
    if not sessions:
        with st.container(border=True):
            st.info("No build sessions recorded for this workspace yet.")
    else:
        for sess in sessions:
            status = sess["status"]
            icon = "✅" if status == "completed" else ("❌" if status == "failed" else "⏳")
            with st.container(border=True):
                c1, c2 = st.columns([0.78, 0.22], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{icon} Session #{sess['id']} — {sess['project_request']}**")
                    meta = f"Status: `{status.upper()}` • Started: {sess['started_at']}"
                    if sess.get("completed_at"):
                        meta += f" • Finished: {sess['completed_at']}"
                    st.caption(meta)
                    if sess.get("error_message"):
                        st.error(sess["error_message"])
                with c2:
                    if st.button("Inspect Outputs", key=f"hist_inspect_{sess['id']}", use_container_width=True):
                        ws_session["selected_session_id"] = sess["id"]
                        st.session_state["active_nav"] = "Execution Results"
                        st.rerun()

    render_html("<div style='height: 0.75rem;'></div>")
    st.markdown("#### Conversation Log")
    chat_history = ws_session.get("chat_history", [])
    if not chat_history:
        with st.container(border=True):
            st.caption("No conversation messages recorded for this workspace yet.")
    else:
        for msg in chat_history:
            role_label = "You" if msg["role"] == "user" else "DevFactory AI"
            with st.container(border=True):
                st.caption(f"{role_label} • {msg.get('created_at', '')}")
                st.markdown(msg["content"])
