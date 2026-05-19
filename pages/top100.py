"""Top 100 — side-by-side comparison of MLB Pipeline's official Top 100
prospects list and our model's Top 100.

The MLB Pipeline list is the industry's consensus pro-prospect ranking
(updated weekly-ish during the season). Our list re-ranks the same
rookie-eligible population using the comp model. The page surfaces
where the two agree, where they diverge, and lets the user drill into
specific players.

Implementation note: the MLB list is fetched live from the same MLB.com
GraphQL endpoint ``pipeline_ingest`` already uses for the draft scraper
(slug ``sel-pr-<year>-top100``). No DB persistence — a 1-hour Streamlit
cache keeps the data fresh enough without round-tripping through the
ingest pipeline.
"""

from __future__ import annotations

# Ensure ``src/`` is on sys.path before importing diamond_projections.
# Streamlit Cloud sometimes routes direct URLs (/top100, /rankings, ...)
# via the legacy MPA-v1 path, which bypasses app.py and its sys.path
# setup. Without this, ``ModuleNotFoundError: diamond_projections``.
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

# Same MPA-v1-bypass story for the DB bootstrap: app.py's ensure_db()
# call doesn't run when a user hits /top100 directly. Idempotent.
try:
    from diamond_projections.db_bootstrap import ensure_db
    ensure_db()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not bootstrap the database: {exc}")
    st.stop()

import pandas as pd
from sqlalchemy import select

from diamond_projections.app_data import (
    load_mlb_pipeline_top100_cached,
    load_prospects_cached,
)
from diamond_projections.db import Session
from diamond_projections.models import Player

# How deep into each list to compare. 100 matches MLB Pipeline's
# canonical name; deeper than that and the comparison gets noisy
# (their tail rankings are barely meaningful, so are ours).
_TOP_N = 100

# Default board year. The page exposes a year selector for prior boards
# (MLB Pipeline keeps them around — sel-pr-2024-top100, etc.) but
# 2026 is what the model is currently calibrated to project.
_DEFAULT_YEAR = 2026


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _player_id_to_mlb_id() -> dict[int, int]:
    """``Player.id`` → ``Player.mlb_id`` for the join. Cached because
    the prospects table joins through this for every page render."""
    sess = Session()
    try:
        rows = sess.execute(
            select(Player.id, Player.mlb_id).where(
                Player.mlb_id.isnot(None)
            )
        ).all()
    finally:
        sess.close()
    return {pid: int(mid) for pid, mid in rows}


def _our_top_n(n: int = _TOP_N) -> pd.DataFrame:
    """Re-rank rookie-eligible prospects by ``upside`` (the model's
    headline) and return the top ``n`` with an ``mlb_id`` column for
    the join. Mirrors MLB Pipeline's "still-a-prospect" filter so the
    two lists are directly comparable."""
    df = load_prospects_cached()
    df = df[df["is_rookie_eligible"]].copy()
    df = df.sort_values("upside", ascending=False).reset_index(drop=True)
    df["our_rank"] = df.index + 1
    df = df.head(n)

    pid_to_mlbid = _player_id_to_mlb_id()
    df["mlb_id"] = df["player_id"].map(pid_to_mlbid)
    return df


def _build_comparison(year: int) -> pd.DataFrame:
    """Outer-join of the two top-100 lists on ``mlb_id``.

    Returns one row per player that appears in EITHER list, with:
      - ``mlb_id``, ``name``
      - ``mlb_rank`` (1-100 or NaN if not on MLB list)
      - ``our_rank`` (1-100 or NaN if not on our list)
      - ``rank_delta`` (mlb_rank - our_rank; positive = we rank higher)
      - ``in_both`` (bool)
      - ``p_mlber``, ``p_star``, ``headline``, ``role_tier``
        (model attributes for ours; NaN/empty if MLB-only).
    """
    mlb = load_mlb_pipeline_top100_cached(year).copy()
    mlb = mlb.rename(columns={"rank": "mlb_rank", "name": "name_mlb",
                              "position": "position_mlb"})

    ours = _our_top_n()
    our_cols = ["mlb_id", "our_rank", "name", "player_type",
                "p_mlber", "p_star", "upside", "headline",
                "role_tier", "headline_tier", "org", "latest_level",
                "position_group", "display_position"]
    ours_slim = ours[[c for c in our_cols if c in ours.columns]].copy()
    ours_slim = ours_slim.rename(columns={"name": "name_ours"})

    merged = mlb.merge(ours_slim, on="mlb_id", how="outer")
    merged["name"] = merged["name_mlb"].fillna(merged["name_ours"])
    merged["in_mlb"] = merged["mlb_rank"].notna()
    merged["in_ours"] = merged["our_rank"].notna()
    merged["in_both"] = merged["in_mlb"] & merged["in_ours"]

    # Use 101 as "off the list" sentinel for delta math so a player
    # ranked #1 by us / unranked by MLB shows a gain of 100 (capped),
    # not NaN. Matches the visual convention on the scatter plot.
    mlb_for_delta = merged["mlb_rank"].fillna(_TOP_N + 1)
    our_for_delta = merged["our_rank"].fillna(_TOP_N + 1)
    merged["rank_delta"] = mlb_for_delta - our_for_delta
    return merged


# Hardcoded — only the 2026 official Top 100 is in scope. Prior-year
# boards aren't useful for the live comparison since the model always
# projects against the current DB.
year = 2026

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Top 100 — Diamond vs. MLB Pipeline")
st.caption(
    f"How our model's Top {_TOP_N} compares to MLB Pipeline's official "
    f"Top {_TOP_N} for {year}. Both lists are restricted to players who "
    "were rookie-eligible at the time the rankings were computed; we "
    "re-rank our prospects after that filter to make the two lists "
    "directly comparable."
)

with st.spinner("Building comparison…"):
    cmp_df = _build_comparison(year)

if cmp_df.empty:
    st.warning(
        f"MLB Pipeline returned no Top {_TOP_N} for {year}. The endpoint "
        f"is still ``sel-pr-{year}-top100``; if the page just hasn't been "
        "published yet, try last year. (The structured selection often "
        "lags the prose article by a few weeks at the start of a season.)"
    )
    st.stop()


# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------
in_both = int(cmp_df["in_both"].sum())
mlb_only = int((cmp_df["in_mlb"] & ~cmp_df["in_ours"]).sum())
ours_only = int((~cmp_df["in_mlb"] & cmp_df["in_ours"]).sum())

# Spearman rank correlation on the overlap — the standard "how
# similar are these two ordered lists" number.
overlap = cmp_df[cmp_df["in_both"]]
if len(overlap) >= 3:
    rho = overlap[["mlb_rank", "our_rank"]].corr(method="spearman").iloc[0, 1]
    rho_str = f"{rho:.2f}"
else:
    rho_str = "—"

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    f"In both Top {_TOP_N}", f"{in_both} / {_TOP_N}",
    help="Players that appear on both the MLB Pipeline list and ours.",
)
m2.metric(
    "On MLB only", mlb_only,
    help="Pipeline ranks them; we don't have them in our Top 100.",
)
m3.metric(
    "On ours only", ours_only,
    help="We rank them; they're not on MLB's Top 100.",
)
m4.metric(
    "Spearman ρ (overlap)", rho_str,
    help="Rank correlation across players that appear on both lists. "
         "1.0 = identical order, 0 = no relationship, −1 = inverted.",
)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _format_rank(v) -> str:
    if pd.isna(v):
        return "—"
    return f"#{int(v)}"


tab_side, tab_bars, tab_diff, tab_combined = st.tabs(
    ["Side-by-side", "Rank delta", "Disagreements", "Combined table"],
)

with tab_side:
    left, right = st.columns(2)
    with left:
        st.subheader(f"MLB Pipeline Top {_TOP_N}")
        m_show = (
            cmp_df[cmp_df["in_mlb"]]
            .sort_values("mlb_rank")
            .copy()
        )
        m_show["our"] = m_show["our_rank"].map(_format_rank)
        m_show["mlb_rank"] = m_show["mlb_rank"].astype(int)
        st.dataframe(
            m_show[["mlb_rank", "name", "position_mlb", "our"]].rename(
                columns={
                    "mlb_rank": "MLB #",
                    "name": "Player",
                    "position_mlb": "Pos",
                    "our": "Our #",
                }
            ),
            hide_index=True,
            use_container_width=True,
            height=720,
        )
    with right:
        st.subheader(f"Diamond Top {_TOP_N}")
        o_show = (
            cmp_df[cmp_df["in_ours"]]
            .sort_values("our_rank")
            .copy()
        )
        o_show["mlb"] = o_show["mlb_rank"].map(_format_rank)
        o_show["our_rank"] = o_show["our_rank"].astype(int)
        o_show["p_mlber"] = (o_show["p_mlber"] * 100).round(0)
        st.dataframe(
            o_show[["our_rank", "name", "display_position",
                    "p_mlber", "headline", "mlb"]].rename(
                columns={
                    "our_rank": "Our #",
                    "name": "Player",
                    "display_position": "Pos",
                    "p_mlber": "P(MLBer) %",
                    "headline": "Projection",
                    "mlb": "MLB #",
                }
            ),
            hide_index=True,
            use_container_width=True,
            height=720,
        )

with tab_bars:
    import altair as alt

    pts_df = cmp_df[cmp_df["in_mlb"] | cmp_df["in_ours"]].copy()
    if pts_df.empty:
        st.info("No players to chart.")
    else:
        st.caption(
            "Each dot is one prospect. The **diagonal line** is "
            "perfect agreement (we rank them the same as MLB Pipeline). "
            "Dots **above** the line are players MLB ranks higher than "
            "we do; dots **below** are players we rank higher. Off-list "
            f"players are plotted at rank {_TOP_N + 1}."
        )
        pts_df["delta"] = pts_df["rank_delta"].astype(float)
        # Plot positions: off-list → _TOP_N + 1
        off = _TOP_N + 1
        pts_df["mlb_plot"] = pts_df["mlb_rank"].fillna(off).astype(float)
        pts_df["our_plot"] = pts_df["our_rank"].fillna(off).astype(float)
        pts_df["direction"] = pts_df["delta"].apply(
            lambda d: "We like more" if d > 0
            else ("MLB likes more" if d < 0 else "Agree")
        )
        pts_df["mlb_rank_disp"] = pts_df["mlb_rank"].map(_format_rank)
        pts_df["our_rank_disp"] = pts_df["our_rank"].map(_format_rank)
        # Magnitude of disagreement controls point size — bigger dots
        # surface the largest disagreements at a glance.
        pts_df["abs_delta"] = pts_df["delta"].abs()

        diag = pd.DataFrame({"x": [0, off], "y": [0, off]})
        diag_chart = (
            alt.Chart(diag)
            .mark_line(color="#666", strokeDash=[4, 4])
            .encode(x="x:Q", y="y:Q")
        )

        scatter = (
            alt.Chart(pts_df)
            .mark_circle(opacity=0.75)
            .encode(
                x=alt.X(
                    "mlb_plot:Q",
                    title="MLB Pipeline rank  →  off-list (right)",
                    scale=alt.Scale(domain=[0, off], reverse=False),
                    axis=alt.Axis(values=[1, 25, 50, 75, 100, off]),
                ),
                y=alt.Y(
                    "our_plot:Q",
                    title="Our rank  →  off-list (top)",
                    scale=alt.Scale(domain=[0, off], reverse=True),
                    axis=alt.Axis(values=[1, 25, 50, 75, 100, off]),
                ),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(
                        domain=["We like more", "Agree", "MLB likes more"],
                        range=["#5EEDB8", "#9AA7BE", "#FF6B7A"],
                    ),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                size=alt.Size(
                    "abs_delta:Q",
                    legend=None,
                    scale=alt.Scale(range=[30, 400]),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="Player"),
                    alt.Tooltip("mlb_rank_disp:N", title="MLB"),
                    alt.Tooltip("our_rank_disp:N", title="Ours"),
                    alt.Tooltip("delta:Q", title="Δ", format=".0f"),
                    alt.Tooltip("headline:N", title="Projection"),
                ],
            )
            .properties(height=560)
        )

        st.altair_chart(diag_chart + scatter, use_container_width=True)

with tab_diff:
    st.caption(
        "Players where the two lists disagree most. **We like more** "
        "than MLB does on the left (positive Δ); **MLB likes more** on "
        "the right (negative Δ). Δ is rank space; off-list players are "
        f"treated as rank {_TOP_N + 1}, so the table includes our "
        "exclusive picks too."
    )
    on_some_list = cmp_df[cmp_df["in_mlb"] | cmp_df["in_ours"]].copy()
    on_some_list["mlb_rank_disp"] = on_some_list["mlb_rank"].map(_format_rank)
    on_some_list["our_rank_disp"] = on_some_list["our_rank"].map(_format_rank)

    left, right = st.columns(2)

    with left:
        st.subheader("We like more")
        winners = (
            on_some_list.sort_values("rank_delta", ascending=False).head(15)
        )
        winners_show = winners[
            ["name", "mlb_rank_disp", "our_rank_disp",
             "rank_delta", "headline"]
        ].rename(columns={
            "name": "Player",
            "mlb_rank_disp": "MLB #",
            "our_rank_disp": "Our #",
            "rank_delta": "Δ",
            "headline": "Projection",
        })
        st.dataframe(winners_show, hide_index=True,
                     use_container_width=True, height=560)

    with right:
        st.subheader("MLB likes more")
        losers = (
            on_some_list.sort_values("rank_delta", ascending=True).head(15)
        )
        losers_show = losers[
            ["name", "mlb_rank_disp", "our_rank_disp",
             "rank_delta", "headline"]
        ].rename(columns={
            "name": "Player",
            "mlb_rank_disp": "MLB #",
            "our_rank_disp": "Our #",
            "rank_delta": "Δ",
            "headline": "Projection",
        })
        st.dataframe(losers_show, hide_index=True,
                     use_container_width=True, height=560)

with tab_combined:
    st.caption(
        "All players on either list, with both ranks side-by-side and "
        "the rank delta. Click a column header to sort."
    )
    show = cmp_df.copy()
    show["MLB #"] = show["mlb_rank"].map(_format_rank)
    show["Our #"] = show["our_rank"].map(_format_rank)
    show["P(MLBer) %"] = (show["p_mlber"] * 100).round(0)
    show["Δ"] = show["rank_delta"].round(0).astype("Int64")
    show = show.sort_values(
        ["in_both", "mlb_rank", "our_rank"],
        ascending=[False, True, True],
    )
    cols = ["MLB #", "Our #", "name", "Δ", "P(MLBer) %",
            "headline", "org", "latest_level", "position_mlb"]
    cols = [c for c in cols if c in show.columns]
    st.dataframe(
        show[cols].rename(columns={
            "name": "Player",
            "headline": "Projection",
            "org": "Org",
            "latest_level": "Level",
            "position_mlb": "Pos (MLB)",
        }),
        hide_index=True,
        use_container_width=True,
        height=720,
    )


# ---------------------------------------------------------------------------
# Footer / methodology link
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"MLB Pipeline list pulled live from `data-graph.mlb.com` "
    f"(slug `sel-pr-{year}-top100`); cached for 1 hour. Our list re-ranks "
    "rookie-eligible prospects (≤130 PA / ≤50 IP MLB time) by `upside` "
    "(see Methodology). Players appear on both lists when their MLB ID "
    "matches; the join is on `Player.mlb_id` so synthetic-id amateurs "
    "won't match — this view is pro prospects only."
)
