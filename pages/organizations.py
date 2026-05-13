"""Organizations — league-wide farm-system overview at the top, plus a
single-team drilldown below. Restricted to the 30 MLB orgs.

Sidebar carries the same scope/quality filters as the home page so the
farm-system rankings reflect the same definition of "actual prospect"
the user sees on the rankings home.
"""

from __future__ import annotations

# Ensure ``src/`` is on sys.path. Streamlit Cloud routes direct URLs
# via the legacy MPA-v1 path, bypassing app.py's sys.path setup.
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

# Same MPA-v1-bypass story for the DB bootstrap: app.py's ensure_db()
# call doesn't run when a user hits /organizations directly. Idempotent.
try:
    from diamond_projections.db_bootstrap import ensure_db
    ensure_db()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not bootstrap the database: {exc}")
    st.stop()

import pandas as pd

from diamond_projections.app_data import (
    ROOKIE_IP_LIMIT,
    ROOKIE_PA_LIMIT,
    STRICT_PROSPECT_IP_LIMIT,
    STRICT_PROSPECT_PA_LIMIT,
    YOUNG_IP_LIMIT,
    YOUNG_PA_LIMIT,
    build_prospects_table,
    mlb_org_names,
)
from diamond_projections.config import MODEL_VERSION

# Sidebar prospect-scope radio modes — kept verbatim in sync with the
# Rankings page so the two pages share one mental model. "All players"
# was dropped 2026-05-06 — prospects DB is hard-capped at YOUNG_PA/IP.
_SCOPE_ROOKIE = f"Rookie-eligible (≤{ROOKIE_PA_LIMIT} PA / ≤{ROOKIE_IP_LIMIT} IP)"
_SCOPE_STRICT = (
    f"Actual prospects (≤{STRICT_PROSPECT_PA_LIMIT} PA / "
    f"≤{STRICT_PROSPECT_IP_LIMIT} IP)"
)
_SCOPE_YOUNG = f"Young player (≤{YOUNG_PA_LIMIT} PA / ≤{YOUNG_IP_LIMIT} IP)"
_SCOPE_CUSTOM = "Custom thresholds"
_SCOPE_OPTIONS = [_SCOPE_ROOKIE, _SCOPE_STRICT, _SCOPE_YOUNG, _SCOPE_CUSTOM]


from diamond_projections.app_data import load_prospects_cached as _load_prospects  # noqa: E402


_TABLE_COLS = [
    "rank", "name", "player_type", "position_group", "latest_level",
    "latest_age", "dev_stage", "year",
    "p_mlber", "p_star", "p_elite", "headline",
    "projected_career_war", "projected_peak_war", "upside",
    "milbe_woba", "milbe_fip", "k_pct", "bb_pct",
    "milbe_factor_is_fallback",
]
_PCT_COLS = {"p_mlber", "p_star", "p_elite", "k_pct", "bb_pct"}
# WAR / upside / age — 1 decimal. wOBA — 3 decimals. FIP — 2 decimals.
# Keep aligned with rankings.py.
_ONE_DECIMAL_COLS = {"projected_career_war", "projected_peak_war", "upside"}
_TWO_DECIMAL_COLS = {"milbe_fip"}
_THREE_DECIMAL_COLS = {"milbe_woba"}

# Keys for sidebar widgets — used by the reset button.
_FILTER_KEYS: tuple[str, ...] = (
    "org_f_player_type", "org_f_prospect_scope",
    "org_f_pa_thresh", "org_f_ip_thresh", "org_f_hide_fallback",
    "org_f_min_p_mlber", "org_f_min_p_star",
    "org_f_levels", "org_f_positions",
)


def _column_config(visible: list[str]) -> dict:
    cfg: dict = {}
    for c in visible:
        if c in _PCT_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.1f%%")
        elif c in _ONE_DECIMAL_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.1f")
        elif c in _TWO_DECIMAL_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.2f")
        elif c in _THREE_DECIMAL_COLS:
            cfg[c] = st.column_config.NumberColumn(format="%.3f")
    return cfg


def _to_display(df: pd.DataFrame, visible: list[str]) -> pd.DataFrame:
    out = df[visible].copy()
    for c in visible:
        if c in _PCT_COLS and c in out.columns:
            out[c] = out[c] * 100.0
    return out


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _sidebar(df: pd.DataFrame) -> pd.DataFrame:
    """Render the sidebar and return a filter-applied DataFrame.

    These filters drive both the league-wide farm-system table AND the
    drilldown roster, so the user picks a definition of "actual prospect"
    once and it applies everywhere on the page.
    """
    sb = st.sidebar
    sb.title("Organizations")
    sb.caption("Filter the prospect pool used for farm-system aggregates "
               "and the drilldown roster.")

    if sb.button("Reset filters", width="stretch"):
        for key in _FILTER_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

    sb.subheader("Prospect scope")
    player_type = sb.radio(
        "Player type",
        options=["Both", "Hitters", "Pitchers"],
        horizontal=True, key="org_f_player_type",
    )
    scope = sb.radio(
        "Definition of prospect",
        options=_SCOPE_OPTIONS,
        index=_SCOPE_OPTIONS.index(_SCOPE_ROOKIE),
        key="org_f_prospect_scope",
        help=(
            "**Rookie-eligible** uses the MLB rule (>130 PA / >50 IP ends "
            "rookie status). **Actual prospects** is stricter (>50 PA / "
            ">20 IP). **Custom** lets you set your own PA/IP thresholds. "
            "Note: the official rule's 45-day active-roster cap isn't "
            "applied (DB doesn't track service days)."
        ),
    )
    if scope == _SCOPE_CUSTOM:
        pa_thresh = sb.slider(
            "Max MLB PAs (hitters)", min_value=0, max_value=500,
            value=ROOKIE_PA_LIMIT, step=10, key="org_f_pa_thresh",
        )
        ip_thresh = sb.slider(
            "Max MLB IPs (pitchers)", min_value=0, max_value=200,
            value=ROOKIE_IP_LIMIT, step=5, key="org_f_ip_thresh",
        )
    else:
        pa_thresh = ip_thresh = None
    hide_fallback = sb.checkbox(
        "Hide low-confidence MiLBe (fallback factor)",
        value=True, key="org_f_hide_fallback",
    )

    sb.subheader("Quality")
    min_p_mlber = sb.slider(
        "Min P(MLBer)", min_value=0, max_value=100, value=0, step=5,
        format="%d%%", key="org_f_min_p_mlber",
    )
    min_p_star = sb.slider(
        "Min P(Star)", min_value=0, max_value=100, value=0, step=5,
        format="%d%%", key="org_f_min_p_star",
    )

    sb.subheader("Player filters")
    with sb.expander("Level / position group", expanded=False):
        level_order = ["MLB", "AAA", "AA", "A+", "A", "Rookie", "College"]
        level_options = [lv for lv in level_order
                         if lv in df["latest_level"].dropna().unique().tolist()]
        levels = st.multiselect("Level", options=level_options,
                                default=level_options, key="org_f_levels")
        pos_order = ["C", "MI", "CI", "OF", "SP", "RP"]
        pos_options = [p for p in pos_order
                       if p in df["position_group"].dropna().unique().tolist()]
        positions = st.multiselect("Position group", options=pos_options,
                                   default=pos_options, key="org_f_positions")

    sb.subheader("About")
    sb.markdown(
        f"**Model {MODEL_VERSION}**\n\n"
        "Walk-forward MLBer AUC: **0.871** (hitter) · **0.887** (pitcher)\n\n"
        "Read the [Methodology](Methodology) page for the full numbers."
    )

    # Apply filters
    mask = pd.Series(True, index=df.index)
    if player_type == "Hitters":
        mask &= df["player_type"] == "hitter"
    elif player_type == "Pitchers":
        mask &= df["player_type"] == "pitcher"
    if scope == _SCOPE_ROOKIE:
        mask &= df["is_rookie_eligible"].fillna(False).astype(bool)
    elif scope == _SCOPE_STRICT:
        mask &= df["is_strict_prospect"].fillna(False).astype(bool)
    elif scope == _SCOPE_YOUNG:
        # No-op: prospects DB is already capped at YOUNG_PA/IP at build
        # time. Kept as an explicit option so the filter labels stay
        # in sync with the Rankings page.
        pass
    elif scope == _SCOPE_CUSTOM:
        h_mask = (df["player_type"] == "hitter") & (df["mlb_pa"] > pa_thresh)
        p_mask = (df["player_type"] == "pitcher") & (df["mlb_ip"] > ip_thresh)
        mask &= ~(h_mask | p_mask)
    if hide_fallback and "milbe_factor_is_fallback" in df.columns:
        mask &= ~df["milbe_factor_is_fallback"].fillna(False).astype(bool)
    if levels and len(levels) < len(level_options):
        mask &= df["latest_level"].isin(levels)
    if positions and len(positions) < len(pos_options):
        mask &= df["position_group"].isin(positions)
    if min_p_mlber > 0:
        mask &= df["p_mlber"].fillna(0) >= (min_p_mlber / 100.0)
    if min_p_star > 0:
        mask &= df["p_star"].fillna(0) >= (min_p_star / 100.0)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# League-wide farm-system table
# ---------------------------------------------------------------------------
def _farm_systems_table(df: pd.DataFrame, mlb_orgs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for org in mlb_orgs:
        roster = df[df["org"] == org]
        if roster.empty:
            rows.append({
                "Org": org, "# prospects": 0, "Total proj WAR": 0.0,
                "Avg P(MLBer)": 0.0, "Avg P(Star)": 0.0,
                "≥50% MLBer": 0, "≥50% Star": 0,
                "#1 prospect": "", "#2 prospect": "", "#3 prospect": "",
            })
            continue
        top = roster.sort_values("upside", ascending=False)
        top_names = top["name"].head(3).tolist()
        rows.append({
            "Org": org,
            "# prospects": len(roster),
            "Total proj WAR": float(roster["projected_career_war"].sum()),
            "Avg P(MLBer)": float(roster["p_mlber"].mean()) * 100.0,
            "Avg P(Star)": float(roster["p_star"].mean()) * 100.0,
            "≥50% MLBer": int((roster["p_mlber"] >= 0.50).sum()),
            "≥50% Star":  int((roster["p_star"] >= 0.50).sum()),
            "#1 prospect": top_names[0] if len(top_names) > 0 else "",
            "#2 prospect": top_names[1] if len(top_names) > 1 else "",
            "#3 prospect": top_names[2] if len(top_names) > 2 else "",
        })
    out = pd.DataFrame(rows)
    out = out.sort_values("Total proj WAR", ascending=False).reset_index(drop=True)
    out.insert(0, "Farm rank", out.index + 1)
    return out


# ---------------------------------------------------------------------------
# Single-team drilldown
# ---------------------------------------------------------------------------
def _aggregates(roster: pd.DataFrame) -> dict:
    if roster.empty:
        return {"count": 0}
    return {
        "count": len(roster),
        "total_projected_war": float(roster["projected_career_war"].sum()),
        "avg_p_mlber": float(roster["p_mlber"].mean()),
        "n_p_mlber_50_plus": int((roster["p_mlber"] >= 0.50).sum()),
        "n_p_star_50_plus": int((roster["p_star"] >= 0.50).sum()),
    }


def _format_aggregates(label: str, agg: dict) -> None:
    cols = st.columns(5)
    cols[0].metric(f"{label} prospects", f"{agg.get('count', 0):,}")
    cols[1].metric("Total projected WAR",
                   f"{agg.get('total_projected_war', 0):.0f}")
    cols[2].metric("Avg P(MLBer)",
                   f"{agg.get('avg_p_mlber', 0) * 100:.1f}%")
    cols[3].metric("≥50% P(MLBer)", f"{agg.get('n_p_mlber_50_plus', 0):,}")
    cols[4].metric("≥50% P(Star)",  f"{agg.get('n_p_star_50_plus', 0):,}")


def _render_org(roster: pd.DataFrame, org_name: str) -> None:
    if roster.empty:
        st.info(f"No prospects in `{org_name}` match the current sidebar filters.")
        return

    st.markdown(f"## {org_name}")
    _format_aggregates(org_name, _aggregates(roster))

    bd1, bd2 = st.columns(2)
    with bd1:
        st.markdown("**Headline tier distribution**")
        tiers = roster["headline_tier"].value_counts()
        if not tiers.empty:
            st.bar_chart(tiers, height=200)
    with bd2:
        st.markdown("**Level distribution**")
        levels = roster["latest_level"].value_counts()
        if not levels.empty:
            st.bar_chart(levels, height=200)

    st.markdown("**Roster** (sortable)")
    visible = [c for c in _TABLE_COLS if c in roster.columns]
    table = _to_display(roster.sort_values("upside", ascending=False), visible)
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config=_column_config(visible), height=440)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    df = _load_prospects()
    if df.empty:
        st.error("No prospects loaded — refresh the data pipeline.")
        return

    filtered = _sidebar(df)
    mlb_orgs = mlb_org_names()

    st.title("Organizations")
    st.caption(
        "League-wide farm-system rankings at the top, single-team drilldown "
        "below. Restricted to the 30 MLB orgs. Filters in the sidebar apply "
        "to both views."
    )

    # League-wide farm-systems table
    st.subheader("Farm-system rankings")
    if filtered.empty:
        st.warning("No prospects match the current sidebar filters.")
        return
    farm_df = _farm_systems_table(filtered, mlb_orgs)
    st.dataframe(
        farm_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Total proj WAR": st.column_config.NumberColumn(format="%.0f"),
            "Avg P(MLBer)":   st.column_config.NumberColumn(format="%.1f%%"),
            "Avg P(Star)":    st.column_config.NumberColumn(format="%.1f%%"),
        },
        height=540,
    )
    st.download_button(
        "Download farm-system CSV",
        data=farm_df.to_csv(index=False).encode("utf-8"),
        file_name="farm_systems.csv",
        mime="text/csv",
    )

    st.divider()

    # Single-team drilldown
    st.subheader("Drill into one org")
    c1, c2 = st.columns(2)
    with c1:
        org = st.selectbox("Org", options=mlb_orgs, index=0)
    with c2:
        compare_org = st.selectbox(
            "Compare with (optional)",
            options=["(none)"] + [o for o in mlb_orgs if o != org],
            index=0,
        )

    roster = filtered[filtered["org"] == org].copy()
    _render_org(roster, org)

    if compare_org != "(none)":
        st.divider()
        roster2 = filtered[filtered["org"] == compare_org].copy()
        _render_org(roster2, compare_org)


main()
