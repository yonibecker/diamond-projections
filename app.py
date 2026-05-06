"""Diamond Projections — Streamlit entry point.

Multi-page app driven by ``st.navigation`` so we can label each page
explicitly (Welcome / Rankings / Organizations / Methodology) instead
of relying on the auto-discovered ``pages/`` filename labels. Welcome
is the default landing.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

_FAVICON = Path(__file__).parent / "data" / "images" / "logo" / "favicon_64.png"
st.set_page_config(
    page_title="Diamond Projections",
    page_icon=str(_FAVICON) if _FAVICON.exists() else "⚾",
    layout="wide",
)


# Bootstrap the SQLite DB from the most recent GitHub release if it's
# missing locally — Streamlit Cloud sees a checkout without
# ``data/diamond.db`` (gitignored, 60MB+, churns on each refresh).
# Local dev hits the fast path: file already there, no download.
import sys

# ``src/`` is on the path when run via ``streamlit run app.py`` from
# the repo root because of the ``Streamlit secrets`` mechanism in
# ``pages/`` doing relative imports. Make it explicit so first-run on
# Streamlit Cloud doesn't ImportError before the bootstrap runs.
sys.path.insert(0, str(Path(__file__).parent / "src"))
try:
    from diamond_projections.db_bootstrap import ensure_db
    with st.spinner("Bootstrapping database…"):
        ensure_db()
except Exception as exc:  # noqa: BLE001
    st.error(
        f"Could not bootstrap the database: {exc}\n\n"
        "If you're running locally, make sure `data/diamond.db` exists "
        "or that `GITHUB_TOKEN` is set so the bootstrap can pull the "
        "latest snapshot."
    )
    st.stop()


def _refresh_stamp_age_days() -> float | None:
    """Days since ``data/refresh_stamp.txt`` was last written, or None
    if the file is missing.

    Tier 6B #9 — surfaces silent-cron failure. The launchd job writes
    this stamp on every successful refresh; if it falls behind, the
    daily ingest is broken and we want to know without waiting for a
    user to notice the cards are stale.
    """
    stamp = Path(__file__).parent / "data" / "refresh_stamp.txt"
    if not stamp.exists():
        return None
    try:
        mtime = datetime.fromtimestamp(stamp.stat().st_mtime)
        return (datetime.now() - mtime).total_seconds() / 86400.0
    except OSError:
        return None


_age = _refresh_stamp_age_days()
if _age is None:
    st.sidebar.warning(
        "Data refresh hasn't run yet. "
        "Daily ingest writes `data/refresh_stamp.txt`; until that "
        "shows up, current-year stats may be missing."
    )
elif _age > 7:
    st.sidebar.warning(
        f"Data is {_age:.0f} days stale "
        f"(last refresh stamp written {_age:.1f} days ago). "
        "Check `launchctl list | grep diamond` and `data/logs/`."
    )

welcome      = st.Page("pages/welcome.py",
                       title="Welcome",      icon="👋", default=True)
rankings     = st.Page("pages/rankings.py",
                       title="Rankings",     icon="📊")
top100       = st.Page("pages/top100.py",
                       title="Top 100",      icon="💯")
organizations = st.Page("pages/organizations.py",
                        title="Organizations", icon="🏟️")
draft        = st.Page("pages/draft.py",
                       title="Draft",        icon="📋")
methodology  = st.Page("pages/methodology.py",
                       title="Methodology",  icon="📐")

pg = st.navigation([welcome, rankings, top100,
                    organizations, draft, methodology])
pg.run()
