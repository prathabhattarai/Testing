"""RoadGuard AI - main Streamlit entry point.

Run with:  streamlit run app.py

Premium dark multi-page dashboard. Page 1 is the Dashboard; navigation is
wired with ``st.navigation`` so every page shares one themed app.
"""

from __future__ import annotations

import streamlit as st

import config
from src.database import init_db
from src.ui import apply_theme

# --------------------------------------------------------------------------
# Global page config + theme + database init
# --------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{config.APP_NAME} – Road Damage Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_directories()
init_db()  # create SQLite tables automatically on startup
apply_theme()

# --------------------------------------------------------------------------
# Sidebar branding + navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="rg-brand"><span class="rg-brand-mark">'
        f'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linecap="round"><path d="M5 22 9 2m10 20L15 2"/>'
        f'<path d="M12 5v2m0 4v2m0 4v2"/></svg></span>'
        f'<span class="rg-brand-name">{config.APP_NAME}</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(config.APP_TAGLINE)
    st.divider()

PAGES = [
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Detect_Road_Damage.py", title="Detect Road Damage", icon=":material/image_search:"),
    st.Page("pages/3_Reports.py", title="Reports Management", icon=":material/assignment:"),
    st.Page("pages/4_Map_View.py", title="Interactive Damage Map", icon=":material/map:"),
    st.Page("pages/5_Model_Performance.py", title="Model Performance", icon=":material/analytics:"),
    st.Page("pages/6_About.py", title="About / Documentation", icon=":material/info:"),
]

page = st.navigation(PAGES)
page.run()

with st.sidebar:
    st.divider()
    st.caption(f"v{config.APP_VERSION} · RoadGuard AI")
