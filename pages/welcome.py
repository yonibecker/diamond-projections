"""Welcome — landing page. Brief overview, what's available, how to read
the projections honestly.
"""

from __future__ import annotations

# Ensure ``src/`` is on sys.path. Streamlit Cloud routes direct URLs
# (/welcome, /top100, ...) via the legacy MPA-v1 path, which bypasses
# app.py's sys.path setup. Without this guard pages hit
# ModuleNotFoundError on diamond_projections.
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

# Same MPA-v1-bypass story for the DB bootstrap: app.py's ensure_db()
# call doesn't run when a user hits /welcome directly. Idempotent.
try:
    from diamond_projections.db_bootstrap import ensure_db
    ensure_db()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not bootstrap the database: {exc}")
    st.stop()

import pandas as pd

from diamond_projections.app_data import load_prospects_cached
from diamond_projections.config import MODEL_VERSION


def main() -> None:
    df = load_prospects_cached()
    n_total = len(df)
    n_rookie = int(df["is_rookie_eligible"].fillna(False).sum())
    n_strict = int(df["is_strict_prospect"].fillna(False).sum())
    n_hitters = int((df["player_type"] == "hitter").sum())
    n_pitchers = int((df["player_type"] == "pitcher").sum())
    cur_year = int(pd.to_numeric(df["year"], errors="coerce").max())

    st.title("Diamond Projections")
    st.caption(
        "Translating minor-league stats to MLB outcomes via "
        "k-nearest-neighbors comps at each developmental stage."
    )

    # Headline stats row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Prospects in pool", f"{n_total:,}")
    c2.metric(
        "Rookie-eligible", f"{n_rookie:,}",
        help=(
            "MLB rookie rule: ≤130 MLB PAs (hitters) / ≤50 MLB IPs "
            "(pitchers). The 45-day active-roster cap isn't applied."
        ),
    )
    c3.metric(
        "Actual prospects", f"{n_strict:,}",
        help=(
            "Stricter cut: ≤50 PA / ≤20 IP — drops prospects who've "
            "already had more than a brief MLB callup."
        ),
    )
    # Compact "X.Xk / Y.Yk" — the comma-separated form ("4,502 / 4,413")
    # overflows the 5-column metric tile and renders as "4,448/4,…".
    def _kfmt(n: int) -> str:
        return f"{n / 1000:.1f}k" if n >= 1000 else str(n)
    c4.metric("Hitters / Pitchers",
              f"{_kfmt(n_hitters)} / {_kfmt(n_pitchers)}")
    c5.metric(f"{cur_year} snapshot",
              f"Model {MODEL_VERSION}",
              help=(
                  "Walk-forward (as_of=2018, holdout drafts 2014-2018): "
                  "P(MLBer) AUC 0.724 hitter / 0.699 pitcher; "
                  "P(Star) AUC 0.916 hitter / 0.847 pitcher. "
                  "Read the Methodology page for the full evaluation."
              ))

    st.divider()

    # Three pages explainer
    st.subheader("What's on each page")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("### 📊 Rankings")
        st.markdown(
            f"Browse the **{n_rookie:,}** rookie-eligible prospects (or "
            "narrow to the stricter ≤50 PA / ≤20 IP cut from the sidebar). "
            "Click any row to see that player's prospect card with live, "
            "sortable comps + year-by-year stats. Pin 2-4 rows to compare "
            "side-by-side. Sidebar filters cover scope, quality (min "
            "P(MLBer)/Star), and the usual level/position/dev stage."
        )
    with cols[1]:
        st.markdown("### 🏟️ Organizations")
        st.markdown(
            "Farm-system rankings for all 30 MLB orgs — total projected "
            "WAR, P(MLBer)/P(Star) averages, count by tier, top 3 prospects "
            "per team. Filterable by player type / level / position group; "
            "individual orgs can be drilled into for the full roster."
        )
    with cols[2]:
        st.markdown("### 📐 Methodology")
        st.markdown(
            "How MiLBe is fit (network method, park-neutralization, "
            "survivorship balancing), how the comp model produces tier "
            "probabilities, the cohort-cap on Star thresholds, and the "
            "honest walk-forward AUCs. Read this before quoting any "
            "specific probability."
        )

    st.divider()

    # How to read the numbers
    st.subheader("How to read the projections")
    st.markdown(
        """
- **P(MLBer)** = calibrated probability the prospect ends up with 2+ career
  fWAR and 500+ PA (200+ IP for pitchers). Calibrated against the
  2014-2018 holdout — a 60% means roughly 60% of similar historical comps
  cleared the bar.
- **P(Star)** = P(All-Star) + P(Elite) — top ~15% career fWAR/PA rate
  among MLBers. Calibrated. Star probabilities are typically 0-25%; they
  do not look like they should because the bar is genuinely high.
- **Projected career / peak WAR** = comp-weighted mean across the top
  ~30 historical comps. NOT conditioned on making MLB — for an unlikely
  prospect, the comp-pool mean is mostly weighted toward bust outcomes
  near zero, with a long tail of high-WAR comps.
- **Headline** ("Likely Elite", "Possible Starter", etc.) = cumulative-
  probability call. We pick the highest tier whose cumulative probability
  crosses its threshold, so a prospect with 8% Elite + 18% All-Star + 30%
  Starter reads as "Probable Starter" (P ≥ Starter = 56%), not "Probable
  Bust".

If you're staring at one number, you're using it wrong. The **comp list**
is the model's actual output; the headline is just a summary.
"""
    )

    st.caption(
        "Project structure, design log, and unvarnished history of every "
        "shipped change live in the repo's CLAUDE.md."
    )


main()
