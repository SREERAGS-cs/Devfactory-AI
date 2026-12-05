import streamlit as st

LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 38 38" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="dfGrad" x1="0" y1="0" x2="38" y2="38" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#3B82F6"/><stop offset="100%" stop-color="#8B5CF6"/>'
    '</linearGradient></defs>'
    '<rect x="1.5" y="1.5" width="35" height="35" rx="10" fill="#0F172A" stroke="url(#dfGrad)" stroke-width="1.6"/>'
    '<path d="M12 14L17 19L12 24" stroke="#60A5FA" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M19 24H26" stroke="#A78BFA" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="25" cy="14" r="2.2" fill="#3B82F6"/>'
    '</svg>'
)


def render_html(markup: str) -> None:
    """Render raw HTML reliably without CommonMark turning indented lines into code blocks."""
    st.html(markup)


def inject_custom_css() -> None:
    st.html(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #080C14;
    --bg-secondary: #0E1422;
    --bg-card: #111827;
    --bg-card-hover: #162033;
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-accent: rgba(99, 102, 241, 0.45);
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --accent-blue: #3B82F6;
    --accent-violet: #8B5CF6;
    --status-waiting: #64748B;
    --status-running: #3B82F6;
    --status-completed: #10B981;
    --status-failed: #EF4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background: radial-gradient(circle at 15% 0%, rgba(59, 130, 246, 0.10), transparent 38%),
                radial-gradient(circle at 85% 5%, rgba(139, 92, 246, 0.10), transparent 36%),
                var(--bg-primary);
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(8, 12, 20, 0.78);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border-subtle);
}

/* Main container spacing */
.main .block-container {
    padding-top: 1.15rem;
    padding-bottom: 0.9rem;
    max-width: 1280px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary);
    border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
    padding-bottom: 1.5rem;
}

/* Native bordered containers styled as premium cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(17, 24, 39, 0.96) 0%, rgba(15, 23, 42, 0.96) 100%);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.5rem !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--border-accent) !important;
}

/* Custom pure-HTML display cards */
.df-card {
    background: linear-gradient(180deg, rgba(17, 24, 39, 0.96) 0%, rgba(15, 23, 42, 0.96) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.df-brand-row {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.df-brand-title {
    font-size: 1.22rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.2;
}

.df-brand-sub {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin: 0.1rem 0 0 0;
}

.df-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.34);
    margin-bottom: 0.9rem;
}

.df-hero-title {
    font-size: 2.25rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 0.65rem 0;
    line-height: 1.18;
}

.df-hero-desc {
    font-size: 1rem;
    color: var(--text-secondary);
    max-width: 720px;
    line-height: 1.65;
    margin: 0 0 0.25rem 0;
}

.df-ws-box {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    margin: 0.75rem 0 1rem 0;
}

.df-ws-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.2rem;
}

.df-ws-name {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.2rem;
    word-break: break-word;
}

.df-ws-path {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-secondary);
    word-break: break-all;
    line-height: 1.35;
}

/* Workflow pipeline rows */
.df-agent-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    width: 100%;
    box-sizing: border-box;
    padding: 0.48rem 0.6rem;
    border-radius: 9px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid var(--border-subtle);
    margin-bottom: 0.4rem;
    overflow: hidden;
}

.df-agent-row.running {
    border-color: rgba(59, 130, 246, 0.65);
    background: rgba(59, 130, 246, 0.12);
    box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.2);
}

.df-agent-row.completed {
    border-color: rgba(16, 185, 129, 0.35);
}

.df-agent-row.failed {
    border-color: rgba(239, 68, 68, 0.5);
    background: rgba(239, 68, 68, 0.10);
}

.df-agent-left {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.df-agent-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text-primary);
}

.df-pill {
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.df-pill.waiting {
    color: #94A3B8;
    background: rgba(100, 116, 139, 0.18);
}

.df-pill.running {
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.24);
}

.df-pill.completed {
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.20);
}

.df-pill.failed {
    color: #FCA5A5;
    background: rgba(239, 68, 68, 0.22);
}

.df-pill.needs_input, .df-pill.awaiting_approval {
    color: #FCD34D;
    background: rgba(245, 158, 11, 0.20);
}

.df-pill.interrupted {
    color: #FDBA74;
    background: rgba(249, 115, 22, 0.22);
}

/* Sidebar mini agent indicator */
.df-sidebar-agent {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.32rem 0.45rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
    border-radius: 6px;
}

.df-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

.df-dot.waiting { background: var(--status-waiting); }
.df-dot.running { background: var(--status-running); box-shadow: 0 0 8px var(--status-running); }
.df-dot.completed { background: var(--status-completed); }
.df-dot.failed { background: var(--status-failed); }
.df-dot.needs_input, .df-dot.awaiting_approval { background: #F59E0B; box-shadow: 0 0 8px rgba(245, 158, 11, 0.6); }
.df-dot.interrupted { background: #F97316; box-shadow: 0 0 8px rgba(249, 115, 22, 0.6); }

/* Buttons */
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    border-radius: 10px;
    font-weight: 500;
    border: 1px solid var(--border-subtle);
    transition: all 0.18s ease;
}

.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #3B82F6 0%, #7C3AED 100%);
    border: none;
    color: #FFFFFF;
    box-shadow: 0 4px 14px rgba(59, 130, 246, 0.30);
}

.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
    background-color: #0B1120 !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 1px var(--accent-blue) !important;
}

code, pre {
    font-family: 'JetBrains Mono', monospace !important;
}

.df-stat-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}

.df-stat-label {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.25rem;
}

/* Chat messages & composer */
div[data-testid="stChatMessage"] {
    background: rgba(17, 24, 39, 0.88);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
}

div[data-testid="InputInstructions"] {
    display: none !important;
}

.df-chat-meta {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 500;
    color: #CBD5E1;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--border-subtle);
}

/* Compact IDE Top Header */
.df-ide-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.65rem 1rem;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    margin-bottom: 0.75rem;
}

.df-ide-title-group {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}

.df-ide-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
}

.df-ide-ws {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-secondary);
    background: rgba(30, 41, 59, 0.75);
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    border: 1px solid var(--border-subtle);
}

/* Horizontal 6-Agent Execution Pipeline */
.df-pipeline-wrap {
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.9rem;
}

.df-pipeline-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.6rem;
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.df-pipeline-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.55rem;
}

@media (max-width: 1100px) {
    .df-pipeline-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

@media (max-width: 680px) {
    .df-pipeline-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.df-step {
    background: rgba(17, 24, 39, 0.92);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.55rem 0.65rem;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}

.df-step.running {
    border-color: rgba(59, 130, 246, 0.75);
    background: rgba(59, 130, 246, 0.14);
    box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25);
}

.df-step.needs_input, .df-step.awaiting_approval {
    border-color: rgba(245, 158, 11, 0.7);
    background: rgba(245, 158, 11, 0.11);
}

.df-step.completed {
    border-color: rgba(16, 185, 129, 0.42);
    background: rgba(16, 185, 129, 0.06);
}

.df-step.failed {
    border-color: rgba(239, 68, 68, 0.6);
    background: rgba(239, 68, 68, 0.10);
}

.df-step-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.35rem;
}

.df-step-num {
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--text-muted);
}

.df-step-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.df-approval-banner {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.42);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.65rem;
    font-size: 0.84rem;
    color: #FDE68A;
}

.df-panel-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 0.35rem 0;
}
</style>
        """
    )
