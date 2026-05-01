"""Diamond Projections — Streamlit entry point.

Multi-page app driven by ``st.navigation`` so we can label each page
explicitly (Welcome / Rankings / Organizations / Methodology) instead
of relying on the auto-discovered ``pages/`` filename labels. Welcome
is the default landing.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Diamond Projections",
    page_icon="⚾",
    layout="wide",
)

welcome      = st.Page("pages/welcome.py",
                       title="Welcome",      icon="👋", default=True)
rankings     = st.Page("pages/rankings.py",
                       title="Rankings",     icon="📊")
organizations = st.Page("pages/organizations.py",
                        title="Organizations", icon="🏟️")
methodology  = st.Page("pages/methodology.py",
                       title="Methodology",  icon="📐")

pg = st.navigation([welcome, rankings, organizations, methodology])
pg.run()
