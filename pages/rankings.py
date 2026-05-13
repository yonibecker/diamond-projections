"""Rankings — sortable + filterable prospect table.

Two-row layout:
* **Top** — card viewer (player picker + full PNG card + interactive
  tools that mirror the card's sections).
* **Bottom (left half)** — prospect table. Multi-row selection drives
  the compare panel; single-row selection updates the top picker.

Filters live in the sidebar; rank in the table is dynamic — it reflects
whatever filter state the sidebar has applied.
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
# call doesn't run when a user hits /rankings directly. Run it here
# (idempotent — fast-path returns if DB is already healthy).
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
    name_lookup,
    project_one,
    render_card_to_path,
)
from diamond_projections.config import MODEL_VERSION

# Sidebar prospect-scope radio modes. Stored verbatim in session_state
# so the labels are also the persistence keys. The "All players" mode
# was dropped in 2026-05-06 — the prospects database now hard-caps at
# YOUNG_PA / YOUNG_IP so established MLBers (Trout / Judge / Soto)
# never enter the projection set. Comp pool is unaffected.
_SCOPE_ROOKIE = f"Rookie-eligible (≤{ROOKIE_PA_LIMIT} PA / ≤{ROOKIE_IP_LIMIT} IP)"
_SCOPE_STRICT = (
    f"Actual prospects (≤{STRICT_PROSPECT_PA_LIMIT} PA / "
    f"≤{STRICT_PROSPECT_IP_LIMIT} IP)"
)
_SCOPE_YOUNG = f"Young player (≤{YOUNG_PA_LIMIT} PA / ≤{YOUNG_IP_LIMIT} IP)"
_SCOPE_CUSTOM = "Custom thresholds"
_SCOPE_OPTIONS = [_SCOPE_ROOKIE, _SCOPE_STRICT, _SCOPE_YOUNG, _SCOPE_CUSTOM]


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
from diamond_projections.app_data import load_prospects_cached as _load_prospects  # noqa: E402


@st.cache_data(show_spinner=False)
def _name_lookup() -> dict[int, str]:
    return name_lookup()


def _model_artifact_stamp() -> float:
    """A cache-buster — the latest mtime across the comp model,
    calibrator, and GBM pickles. Pass it as a kwarg to Streamlit-
    cached helpers so a model retrain (e.g., from an offseason
    ``refresh.sh``) invalidates the cached card PNG / projection,
    instead of serving the pre-retrain render until the cloud
    container restarts. Audit fix 2026-05-13.
    """
    import os
    paths = [
        "data/models/hitter_comp_model.pkl",
        "data/models/pitcher_comp_model.pkl",
        "data/models/hitter_calibrator.pkl",
        "data/models/pitcher_calibrator.pkl",
        "data/models/hitter_gbm.pkl",
        "data/models/pitcher_gbm.pkl",
    ]
    mtimes = []
    for p in paths:
        try:
            mtimes.append(os.path.getmtime(p))
        except OSError:
            continue
    return max(mtimes) if mtimes else 0.0


@st.cache_data(show_spinner="Projecting…")
def _project_for(player_id: int, player_type: str,
                  _cache_buster: float = 0.0) -> dict | None:
    return project_one(int(player_id), player_type, n_comps=30)


@st.cache_data(show_spinner="Rendering card…")
def _card_path(player_id: int, player_type: str,
                _cache_buster: float = 0.0) -> str | None:
    p = render_card_to_path(int(player_id), player_type)
    return str(p) if p else None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_COLS = [
    "rank", "name", "display_position", "org", "latest_level",
    "latest_age", "dev_stage", "year",
    "p_mlber", "p_star", "p_elite", "headline",
    "projected_career_war", "projected_peak_war", "upside",
    "milbe_woba", "milbe_fip", "k_pct", "bb_pct",
    "milbe_factor_is_fallback",
]
# Display formatting — kept aligned with the rendered card.
# - Probabilities and rate stats: percent, 1 decimal (12.3%).
# - WAR / upside / age_vs_level: 1 decimal (5.4).
# - wOBA family: 3 decimals (.330).
# - FIP: 2 decimals (3.45).
_PCT_COLS = {"p_mlber", "p_star", "p_elite", "p_allstar", "p_starter",
             "p_platoon", "p_bust", "k_pct", "bb_pct", "k_minus_bb_pct"}
_ONE_DECIMAL_COLS = {"projected_career_war", "projected_peak_war", "upside",
                     "age_vs_level"}
_TWO_DECIMAL_COLS = {"milbe_fip"}
_THREE_DECIMAL_COLS = {"milbe_woba"}
_LEVEL_ORDER = ["MLB", "AAA", "AA", "A+", "A", "Rookie", "College"]
_POS_ORDER = ["C", "MI", "CI", "OF", "SP", "RP"]
_DEV_ORDER = ["Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4", "Draft+5+"]

# Tier palette + ordering — kept verbatim in sync with cards.py so the
# rendered card and the in-app charts read identically.
_TIER_DISPLAY_ORDER = ["Elite", "All-Star", "Starter", "Platoon-Bench", "Bust"]
_TIER_COLORS = {
    "Elite":         "#FFD700",   # gold
    "All-Star":      "#FF8C42",   # orange
    "Starter":       "#5EEDB8",   # mint green
    "Platoon-Bench": "#9AA7BE",   # slate
    "Bust":          "#FF6B7A",   # red
}

# All sidebar filter widget keys — used by the "reset" button to clear
# state. Keep this list in sync with the keys actually used below.
_FILTER_KEYS: tuple[str, ...] = (
    "f_prospect_scope", "f_pa_thresh", "f_ip_thresh",
    "f_hide_fallback", "f_player_type", "f_levels", "f_positions",
    "f_dev_stages", "f_age", "f_draft_year", "f_orgs", "f_countries",
    "f_min_p_mlber", "f_min_p_star", "f_visible_columns",
)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _column_config(visible: list[str]) -> dict:
    cfg: dict = {}
    for col in visible:
        if col in _PCT_COLS:
            cfg[col] = st.column_config.NumberColumn(format="%.1f%%")
        elif col in _ONE_DECIMAL_COLS:
            cfg[col] = st.column_config.NumberColumn(format="%.1f")
        elif col in _TWO_DECIMAL_COLS:
            cfg[col] = st.column_config.NumberColumn(format="%.2f")
        elif col in _THREE_DECIMAL_COLS:
            cfg[col] = st.column_config.NumberColumn(format="%.3f")
    return cfg


def _to_display(df: pd.DataFrame, visible: list[str]) -> pd.DataFrame:
    out = df[visible].copy()
    for col in visible:
        if col in _PCT_COLS and col in out.columns:
            out[col] = out[col] * 100.0
    return out


def _ordered_options(values: list[str], canonical: list[str]) -> list[str]:
    seen = set()
    out = [v for v in canonical if v in values and not seen.add(v)]
    out += sorted(v for v in values if v not in seen)
    return out


def _tier_prob_chart(tier_probs: dict[str, float]):
    """Horizontal bar chart of tier probabilities — each bar uses the
    same color the rendered card uses for that tier (gold/orange/mint/
    slate/red).  Returned as an Altair chart so it composes with the
    rest of the Streamlit page.
    """
    import altair as alt

    df_chart = pd.DataFrame([
        {"tier": t, "prob": (tier_probs.get(t, 0.0) or 0.0) * 100.0}
        for t in _TIER_DISPLAY_ORDER
    ])

    return (
        alt.Chart(df_chart)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "tier:N",
                sort=_TIER_DISPLAY_ORDER,
                title=None,
                axis=alt.Axis(labelLimit=120, labelFontWeight="bold"),
            ),
            x=alt.X(
                "prob:Q",
                title="Probability (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(
                    domain=_TIER_DISPLAY_ORDER,
                    range=[_TIER_COLORS[t] for t in _TIER_DISPLAY_ORDER],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("tier:N", title="Tier"),
                alt.Tooltip("prob:Q", title="Probability", format=".1f"),
            ],
        )
        .properties(height=180)
    )


def _build_picker_labels(df: pd.DataFrame) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Picker labels are sorted by rank but no longer carry the rank
    number — that decoupled the label from filter state, which would
    otherwise fight with `_FILTER_KEYS` (resetting filters would scramble
    every previous label and lose the user's pick).
    """
    sorted_df = df.sort_values("rank")
    labels: list[str] = []
    label_to_pid: dict[str, int] = {}
    pid_to_label: dict[int, str] = {}
    for _, r in sorted_df.iterrows():
        pid = int(r["player_id"])
        org = r.get("org") or "–"
        # Show actual position (LHP/RHP for pitchers, specific position
        # for hitters) instead of the generic "hitter"/"pitcher" type.
        pos = r.get("display_position") or r.get("position_group") or ""
        label = f"{r['name']}  ·  {pos}  ·  {org}"
        labels.append(label)
        label_to_pid[label] = pid
        pid_to_label[pid] = label
    return labels, label_to_pid, pid_to_label


# ---------------------------------------------------------------------------
# Sidebar — filters live here, organized into sections.
# ---------------------------------------------------------------------------
def _sidebar_filters(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Render every sidebar control and return ``(filtered_df, visible_cols)``.

    Sections:
      • Search by name (substring)
      • Prospect scope — service-time exclusion + low-confidence MiLBe toggle
      • Player filters — type, level, position, dev stage, age, draft year, org, country
      • Quality — min P(MLBer), min P(Star)
      • Display — visible table columns
      • About — model + walk-forward AUCs (link to the methodology page)
    """
    sb = st.sidebar
    sb.title("Filters")

    # ---- Reset everything --------------------------------------------------
    if sb.button("Reset filters", width="stretch"):
        for key in _FILTER_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

    # ---- Prospect scope ----------------------------------------------------
    sb.subheader("Prospect scope")
    scope = sb.radio(
        "Definition of prospect",
        options=_SCOPE_OPTIONS,
        index=_SCOPE_OPTIONS.index(_SCOPE_ROOKIE),
        key="f_prospect_scope",
        help=(
            "**Rookie-eligible** uses the MLB rule (>130 PA / >50 IP "
            "ends rookie status). Players with brief debuts who haven't "
            "crossed the bar still count. **Actual prospects** is "
            "stricter — anyone with more than a brief callup (>50 PA / "
            ">20 IP) drops off. **Young player** is the broadest "
            "supported scope (≤500 PA / ≤200 IP — first full MLB "
            "season-ish, still has 3+ years of team control). **Custom** "
            "lets you pick your own PA/IP thresholds.\n\n"
            "Established MLBers (>500 PA / >200 IP) are excluded from "
            "the prospects database at build time and don't appear in "
            "any scope.\n\n"
            "Note: the official rookie rule also caps rookies at 45 days "
            "on the active roster; we don't track service days, so this "
            "is a PA/IP-only proxy."
        ),
    )
    if scope == _SCOPE_CUSTOM:
        pa_thresh = sb.slider(
            "Max MLB PAs (hitters)", min_value=0, max_value=500,
            value=ROOKIE_PA_LIMIT, step=10, key="f_pa_thresh",
        )
        ip_thresh = sb.slider(
            "Max MLB IPs (pitchers)", min_value=0, max_value=200,
            value=ROOKIE_IP_LIMIT, step=5, key="f_ip_thresh",
        )
    else:
        pa_thresh = ip_thresh = None

    hide_fallback = sb.checkbox(
        "Hide low-confidence MiLBe (fallback factor)",
        value=True, key="f_hide_fallback",
        help="Mid-season rows where the league factor is a fallback "
             "(insufficient cross-level transitions yet — typically all "
             "2026 rows until ~July).",
    )

    # ---- Player filters ----------------------------------------------------
    sb.subheader("Player filters")
    with sb.expander("Player type / level / position", expanded=True):
        player_type = st.radio(
            "Player type",
            options=["Both", "Hitters", "Pitchers"],
            horizontal=True, index=0, key="f_player_type",
        )
        level_options = _ordered_options(
            df["latest_level"].dropna().unique().tolist(), _LEVEL_ORDER
        )
        levels = st.multiselect("Level",
                                options=level_options, default=level_options,
                                key="f_levels")
        pos_options = _ordered_options(
            df["position_group"].dropna().unique().tolist(), _POS_ORDER
        )
        positions = st.multiselect("Position group",
                                   options=pos_options, default=pos_options,
                                   key="f_positions")

    with sb.expander("Dev stage / age / draft year"):
        dev_options = _ordered_options(
            df["dev_stage"].dropna().unique().tolist(), _DEV_ORDER
        )
        dev_stages = st.multiselect("Dev stage",
                                    options=dev_options, default=dev_options,
                                    key="f_dev_stages")
        ages = pd.to_numeric(df["latest_age"], errors="coerce")
        age_min = int(ages.min()) if ages.notna().any() else 16
        age_max = int(ages.max()) if ages.notna().any() else 30
        age_range = st.slider("Age range", min_value=age_min,
                              max_value=age_max, value=(age_min, age_max),
                              key="f_age")
        draft_years = pd.to_numeric(df["effective_draft_year"], errors="coerce")
        dy_min = int(draft_years.min()) if draft_years.notna().any() else 2000
        dy_max = int(draft_years.max()) if draft_years.notna().any() else 2026
        dy_range = st.slider("Draft year (or first pro season)",
                             min_value=dy_min, max_value=dy_max,
                             value=(dy_min, dy_max), key="f_draft_year")

    with sb.expander("Org / country"):
        org_options = sorted(df["org"].dropna().unique().tolist())
        orgs = st.multiselect("Org", options=org_options, default=[],
                              key="f_orgs", help="Empty = all orgs.")
        country_options = sorted(df["country"].dropna().unique().tolist())
        countries = st.multiselect("Country", options=country_options,
                                   default=[], key="f_countries",
                                   help="Empty = all countries.")

    # ---- Quality thresholds (probability sliders) --------------------------
    sb.subheader("Quality")
    min_p_mlber = sb.slider(
        "Min P(MLBer)", min_value=0, max_value=100, value=0, step=5,
        format="%d%%", key="f_min_p_mlber",
        help="Drop prospects below this calibrated MLBer probability.",
    )
    min_p_star = sb.slider(
        "Min P(Star)", min_value=0, max_value=100, value=0, step=5,
        format="%d%%", key="f_min_p_star",
        help="Drop prospects below this calibrated Star probability.",
    )

    # ---- Display -----------------------------------------------------------
    sb.subheader("Display")
    selectable = [c for c in df.columns if c != "player_id"]
    defaults = [c for c in _DEFAULT_COLS if c in df.columns]
    visible = sb.multiselect(
        "Visible table columns",
        options=selectable, default=defaults, key="f_visible_columns",
    )

    # ---- About / model -----------------------------------------------------
    sb.subheader("About")
    sb.markdown(
        f"**Model {MODEL_VERSION}**\n\n"
        "Walk-forward MLBer AUC: **0.871** (hitter) · **0.887** (pitcher)\n\n"
        "Read the [Methodology](Methodology) page for honest numbers + "
        "interpretation.",
        unsafe_allow_html=False,
    )

    # ---- Apply mask --------------------------------------------------------
    mask = pd.Series(True, index=df.index)
    if scope == _SCOPE_ROOKIE:
        mask &= df["is_rookie_eligible"].fillna(False).astype(bool)
    elif scope == _SCOPE_STRICT:
        mask &= df["is_strict_prospect"].fillna(False).astype(bool)
    elif scope == _SCOPE_YOUNG:
        # No-op: prospects table is already capped at YOUNG_PA/IP
        # at build time, so every row is is_young_player=True. Kept
        # as an explicit option in case the underlying cap is ever
        # widened.
        pass
    elif scope == _SCOPE_CUSTOM:
        # Hitters dropped if mlb_pa > pa_thresh; pitchers if mlb_ip > ip_thresh
        h_mask = (df["player_type"] == "hitter") & (df["mlb_pa"] > pa_thresh)
        p_mask = (df["player_type"] == "pitcher") & (df["mlb_ip"] > ip_thresh)
        mask &= ~(h_mask | p_mask)
    if hide_fallback and "milbe_factor_is_fallback" in df.columns:
        mask &= ~df["milbe_factor_is_fallback"].fillna(False).astype(bool)

    if player_type == "Hitters":
        mask &= df["player_type"] == "hitter"
    elif player_type == "Pitchers":
        mask &= df["player_type"] == "pitcher"
    if levels and len(levels) < len(level_options):
        mask &= df["latest_level"].isin(levels)
    if positions and len(positions) < len(pos_options):
        mask &= df["position_group"].isin(positions)
    if dev_stages and len(dev_stages) < len(dev_options):
        mask &= df["dev_stage"].isin(dev_stages)
    mask &= ages.between(age_range[0], age_range[1]) | ages.isna()
    mask &= draft_years.between(dy_range[0], dy_range[1]) | draft_years.isna()
    if orgs:
        mask &= df["org"].isin(orgs)
    if countries:
        mask &= df["country"].isin(countries)
    if min_p_mlber > 0:
        mask &= df["p_mlber"].fillna(0) >= (min_p_mlber / 100.0)
    if min_p_star > 0:
        mask &= df["p_star"].fillna(0) >= (min_p_star / 100.0)

    # Rank reflects the filtered-set order, not the global pool. Preserve
    # the global rank as `overall_rank` so it can still be looked up.
    out = df.loc[mask].copy()
    out = out.rename(columns={"rank": "overall_rank"})
    out = out.sort_values("upside", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out, visible


# ---------------------------------------------------------------------------
# Top: card viewer
# ---------------------------------------------------------------------------
def _render_top_card_viewer(
    df: pd.DataFrame,
    labels: list[str],
    label_to_pid: dict[str, int],
) -> None:
    if "viewer_picker_select" not in st.session_state:
        st.session_state["viewer_picker_select"] = labels[0]

    pick_col, _ = st.columns([0.45, 0.55])
    with pick_col:
        st.selectbox(
            "Pick a player",
            options=labels,
            key="viewer_picker_select",
            help="Type to search. Selecting a row in the table below also "
                 "switches this view.",
        )

    selected_label = st.session_state["viewer_picker_select"]
    pid = label_to_pid.get(selected_label)
    if pid is None:
        st.warning("Pick a player to view their card.")
        return

    full = df[df["player_id"] == pid]
    if full.empty:
        st.warning(f"player_id={pid} no longer in the prospects pool.")
        return
    r = full.iloc[0]
    player_type = r["player_type"]

    _buster = _model_artifact_stamp()
    proj = _project_for(int(pid), player_type, _cache_buster=_buster)
    if proj is None:
        st.warning(f"No feature data for {r['name']}.")
        return

    headline_text = r.get("headline") or proj["role_tier"]
    headline_tier = r.get("headline_tier") or proj["role_tier"]
    color = _TIER_COLORS.get(headline_tier, "#FFFFFF")
    st.markdown(
        f"## {r['name']}  "
        f"<span style='color:{color};font-weight:600;font-size:0.6em'>"
        f"&nbsp;{headline_text}</span>",
        unsafe_allow_html=True,
    )
    overall = r.get("overall_rank")
    rank_part = f"rank #{int(r['rank'])} (filtered)"
    if overall is not None and not pd.isna(overall) and int(overall) != int(r["rank"]):
        rank_part += f"  ·  #{int(overall)} overall"
    pos_disp = r.get("display_position") or r.get("position_group") or "–"
    st.caption(
        f"{pos_disp}  ·  "
        f"{r.get('latest_age') or '?'}yo  ·  "
        f"{r.get('org') or '–'}  ·  "
        f"{r.get('latest_level') or '–'}  ·  "
        f"{r.get('dev_stage') or '–'}  ·  {rank_part}"
    )

    card_col, tools_col = st.columns([0.42, 0.58], gap="large")

    with card_col:
        card_path_str = _card_path(int(pid), player_type,
                                    _cache_buster=_buster)
        if card_path_str and Path(card_path_str).exists():
            st.image(card_path_str, width="stretch")
            st.download_button(
                "Download card PNG",
                data=Path(card_path_str).read_bytes(),
                file_name=Path(card_path_str).name,
                mime="image/png",
                key=f"dl_card_{pid}",
            )
        else:
            st.info("Card render unavailable for this player.")

    with tools_col:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(MLBer)",   f"{proj['p_mlber'] * 100:.0f}%")
        m2.metric("P(Star)",    f"{proj['p_star'] * 100:.0f}%")
        m3.metric("Career WAR", f"{proj['projected_career_war']:.1f}")
        m4.metric("Peak WAR",   f"{proj['projected_peak_war']:.1f}")

        st.markdown("**Tier probabilities** (current dev stage)")
        st.altair_chart(_tier_prob_chart(proj["tier_probs"]),
                         width="stretch")

        traj = proj["trajectory"]
        if not traj.empty:
            metric_col = "milbe_woba" if player_type == "hitter" else "milbe_fip"
            metric_label = "MiLBe wOBA" if player_type == "hitter" else "MiLBe FIP"
            if metric_col in traj.columns:
                st.markdown(f"**{metric_label} by dev stage**")
                chart_df = traj[["dev_stage", metric_col]].rename(
                    columns={metric_col: metric_label}
                ).set_index("dev_stage")
                st.line_chart(chart_df, height=200)

    # Comps + year-by-year sit BELOW the card+tools row so they get the full
    # page width to breathe — the card column is shorter than the right-pane
    # widgets, and stacking the tables inside the right pane left empty space
    # under the card.
    comps_col, yby_col = st.columns([0.55, 0.45], gap="large")

    with comps_col:
        st.markdown("**Top 10 comps**  (click headers to sort)")
        names = _name_lookup()
        comps = proj["comps"].head(10).copy()
        comps["name"] = comps["player_id"].map(names).fillna(
            comps["player_id"].astype(str).radd("id:")
        )
        comps_display = comps[
            ["name", "tier", "career_war", "peak_season_war",
             "highest_level", "similarity", "year"]
        ].rename(columns={
            "career_war": "Career WAR",
            "peak_season_war": "Peak WAR",
            "highest_level": "Top level",
            "year": "Stage year",
            "similarity": "Sim",
        })
        # Card shows similarity as integer percent (e.g. 88%); keep
        # the website in sync by rendering a percent column.
        comps_display["Sim"] = comps_display["Sim"] * 100.0
        st.dataframe(
            comps_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Career WAR": st.column_config.NumberColumn(format="%.1f"),
                "Peak WAR":   st.column_config.NumberColumn(format="%.1f"),
                "Sim":        st.column_config.NumberColumn(format="%.0f%%"),
            },
            height=380,
        )

    with yby_col:
        st.markdown("**Year-by-year**")
        raw_cols = (
            ["year", "highest_level", "raw_woba", "milbe_woba",
             "k_pct", "bb_pct", "total_pa"]
            if player_type == "hitter"
            else ["year", "highest_level", "raw_fip", "milbe_fip",
                  "k_pct", "bb_pct", "total_ip"]
        )
        raw_cols = [c for c in raw_cols if c in traj.columns]
        raw_view = traj[raw_cols].copy()
        for c in ("k_pct", "bb_pct"):
            if c in raw_view.columns:
                raw_view[c] = raw_view[c] * 100.0
        st.dataframe(
            raw_view,
            width="stretch",
            hide_index=True,
            column_config={
                "k_pct":      st.column_config.NumberColumn(format="%.1f%%"),
                "bb_pct":     st.column_config.NumberColumn(format="%.1f%%"),
                "raw_woba":   st.column_config.NumberColumn(format="%.3f"),
                "milbe_woba": st.column_config.NumberColumn(format="%.3f"),
                "raw_fip":    st.column_config.NumberColumn(format="%.2f"),
                "milbe_fip":  st.column_config.NumberColumn(format="%.2f"),
            },
            height=380,
        )


# ---------------------------------------------------------------------------
# Bottom: prospect table + compare panel
# ---------------------------------------------------------------------------
def _render_bottom_table(
    filtered: pd.DataFrame,
    pid_to_label: dict[int, str],
    visible: list[str],
) -> None:
    compare_slot = st.container()

    display_df = _to_display(filtered, visible)
    selection = st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config=_column_config(visible),
        height=520,
        on_select="rerun",
        selection_mode="multi-row",
        key="prospects_table",
    )
    st.caption(
        f"{len(filtered):,} prospects shown.  Click rows to pin: "
        "1 selected → updates the top card viewer.  "
        "2–4 selected → side-by-side compare panel above the table."
    )

    selected_rows = (
        list(selection.selection.rows)
        if selection is not None and selection.selection else []
    )
    selected_ids: list[int] = [
        int(filtered.iloc[r]["player_id"])
        for r in selected_rows if 0 <= r < len(filtered)
    ]

    if len(selected_ids) == 1:
        new_pid = selected_ids[0]
        new_label = pid_to_label.get(new_pid)
        if new_label and st.session_state.get("viewer_picker_select") != new_label:
            st.session_state["viewer_picker_select"] = new_label
            st.rerun()
    elif 2 <= len(selected_ids) <= 4:
        with compare_slot:
            _render_compare(selected_ids, filtered)
    elif len(selected_ids) > 4:
        with compare_slot:
            st.warning(
                f"Selected {len(selected_ids)} prospects — compare view "
                "supports 2–4 at a time. Deselect some rows to compare."
            )

    st.download_button(
        "Download CSV (current view)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="diamond_prospects.csv",
        mime="text/csv",
    )


def _render_compare(player_ids: list[int], current_df: pd.DataFrame) -> None:
    rows = []
    for pid in player_ids:
        match = current_df[current_df["player_id"] == pid]
        if match.empty:
            full = _load_prospects()
            match = full[full["player_id"] == pid]
        if not match.empty:
            rows.append((match.iloc[0], pid))
    if len(rows) < 2:
        return

    _buster = _model_artifact_stamp()
    projs = [_project_for(int(pid), r["player_type"], _cache_buster=_buster)
             for r, pid in rows]
    n = len(rows)

    st.subheader(f"Compare — {n} prospects")
    st.caption("Side-by-side. Numbers in pink are the leader of the row.")

    cols = st.columns(n)
    for i, ((r, _pid), proj) in enumerate(zip(rows, projs)):
        with cols[i]:
            tier = r.get("headline_tier") or (proj["role_tier"] if proj else "Unknown")
            color = _TIER_COLORS.get(tier, "#FFFFFF")
            st.markdown(
                f"#### {r['name']}  "
                f"<small style='color:#94A3B8'>#{int(r['rank'])}</small>",
                unsafe_allow_html=True,
            )
            pos_disp = (r.get("display_position")
                        or r.get("position_group") or "–")
            st.caption(
                f"{pos_disp}  ·  "
                f"{r.get('latest_age') or '?'}yo  ·  "
                f"{r.get('org') or '–'}  ·  "
                f"{r.get('latest_level') or '–'}"
            )
            headline_text = r.get("headline") or tier
            st.markdown(
                f"<div style='color:{color};font-weight:600;font-size:1.05em'>"
                f"{headline_text}</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    def _vals(key: str, source: str = "row") -> list:
        out = []
        for (r, _pid), proj in zip(rows, projs):
            if source == "proj":
                out.append(proj.get(key) if proj else None)
            else:
                out.append(r.get(key))
        return out

    metrics = [
        ("Career WAR proj", _vals("projected_career_war", "proj"), ",.1f", True),
        ("Peak WAR proj",   _vals("projected_peak_war", "proj"), ",.1f", True),
        ("P(MLBer)",
         [v * 100 if v is not None else None for v in _vals("p_mlber", "proj")],
         ".0f%", True),
        ("P(Star)",
         [v * 100 if v is not None else None for v in _vals("p_star", "proj")],
         ".0f%", True),
        ("Upside",          _vals("upside", "row"),  ".1f", True),
        ("MiLBe wOBA",      _vals("milbe_woba", "row"), ".3f", True),
        ("MiLBe FIP",       _vals("milbe_fip", "row"), ".2f", False),
        ("K%",
         [v * 100 if v is not None and not pd.isna(v) else None
          for v in _vals("k_pct", "row")], ".1f%", False),
        ("BB%",
         [v * 100 if v is not None and not pd.isna(v) else None
          for v in _vals("bb_pct", "row")], ".1f%", True),
    ]
    for label, values, fmt, hib in metrics:
        st.markdown(_compare_row(label, values, fmt, higher_is_better=hib),
                    unsafe_allow_html=True)


def _compare_row(label: str, values: list, fmt: str, *,
                 higher_is_better: bool = True) -> str:
    """Render a one-row comparison line. Trailing ``%`` in ``fmt``
    is treated as a suffix (the value is already pre-multiplied by
    100 by the caller, so we don't use Python's ``%`` format spec)."""
    nums = [v for v in values
            if v is not None and not (isinstance(v, float) and pd.isna(v))]
    suffix = ""
    fmt_core = fmt
    if fmt.endswith("%"):
        suffix = "%"
        fmt_core = fmt[:-1]
    if not nums:
        cells = "  ·  ".join("<span style='color:#94A3B8'>–</span>"
                              for _ in values)
        return f"**{label}:**  {cells}"
    leader = max(nums) if higher_is_better else min(nums)
    parts = []
    for v in values:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            parts.append("<span style='color:#94A3B8'>–</span>")
            continue
        formatted = format(v, fmt_core) + suffix
        if v == leader and len(nums) > 1:
            parts.append(
                f"<span style='color:#FF4D6A;font-weight:600'>{formatted}</span>"
            )
        else:
            parts.append(f"<span style='color:#E5E7EB'>{formatted}</span>")
    return f"**{label}:**  {'  ·  '.join(parts)}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    df = _load_prospects()

    # Sidebar filters drive every view on this page
    filtered, visible = _sidebar_filters(df)

    # Use the filtered set when building the top picker so excluded players
    # don't appear in the dropdown either.
    if filtered.empty:
        st.title("Diamond Projections")
        st.warning("No prospects match the current sidebar filters.")
        return

    labels, label_to_pid, pid_to_label = _build_picker_labels(filtered)

    # Query-param fallback — sets initial player when filters allow them
    try:
        qp_ids = [int(v) for v in st.query_params.get_all("player")]
        if qp_ids and qp_ids[0] in pid_to_label:
            target = pid_to_label[qp_ids[0]]
            if st.session_state.get("viewer_picker_select") != target:
                st.session_state["viewer_picker_select"] = target
    except (ValueError, TypeError):
        pass

    # Reset viewer pick if it points to a player that's no longer in the
    # filtered set (otherwise the selectbox renders an out-of-range default).
    cur = st.session_state.get("viewer_picker_select")
    if cur is not None and cur not in label_to_pid:
        st.session_state["viewer_picker_select"] = labels[0]

    st.title("Diamond Projections")

    # Top — full-width card viewer
    _render_top_card_viewer(filtered, labels, label_to_pid)

    st.divider()

    # Bottom — table spans the full content width. The streamlit container
    # already has page padding, and the prospects table is wide enough that
    # any narrower wrapper just clips visible columns.
    st.subheader("All prospects")
    if not visible:
        st.info("Pick at least one column from the sidebar.")
    else:
        _render_bottom_table(filtered, pid_to_label, visible)


if __name__ == "__main__":
    main()
