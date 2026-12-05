import streamlit as st

from frontend.state import init_session_state
from frontend.styles import inject_custom_css
from frontend.views.landing import render_landing_screen
from frontend.views.main_interface import render_main_interface
from frontend.views.sidebar import render_sidebar


def main():
    st.set_page_config(
        page_title="DevFactory AI — Agentic Software Development",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_session_state()

    if not st.session_state.get("current_workspace"):
        render_landing_screen()
    else:
        render_sidebar()
        render_main_interface()


if __name__ == "__main__":
    main()
