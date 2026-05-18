"""Trace — step-by-step walkthrough of how a prospect's projection is
generated through the model. A hybrid of Methodology (explanatory)
and Rankings (player-specific): the user picks a player, and the page
shows the value at each pipeline stage with the math in line.

Pipeline shown:
  1. Player input (bio + raw per-season stats)
  2. Feature row selection (which dev_stage gets projected, and why)
  3. Comp model — 30 nearest neighbors + distance breakdown for top 3
  4. Aggregated comp outcomes — raw tier probs from the pool
  5. GBM baseline — separate P(MLBer) / P(Star) from the gradient boost
  6. Blend — 0.4 comp + 0.6 GBM, then tier-probability reconciliation
  7. Platt calibration — per (level_rank, position_group) bucket
  8. FV prior blend (when an FV grade exists)
  9. Final output — calibrated tier probs + headline metrics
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

# Same MPA-v1-bypass story for the DB bootstrap.
try:
    from diamond_projections.db_bootstrap import ensure_db
    ensure_db()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not bootstrap the database: {exc}")
    st.stop()

import altair as alt
import pandas as pd

from diamond_projections.app_data import (
    build_projection_trace,
    load_prospects_cached,
    model_artifact_stamp,
)


# ---------------------------------------------------------------------------
# Shared visual elements (kept verbatim with rankings.py — same palette /
# tier order so the page reads consistently across the app.)
# ---------------------------------------------------------------------------
_TIER_DISPLAY_ORDER = ["Elite", "All-Star", "Starter", "Platoon-Bench", "Bust"]
_TIER_COLORS = {
    "Elite":          "#F7CA88",  # gold
    "All-Star":       "#E07A5F",  # orange
    "Starter":        "#81B29A",  # mint
    "Platoon-Bench":  "#3D405B",  # slate
    "Bust":           "#B23A48",  # red
}


@st.cache_data(show_spinner="Building projection trace…")
def _trace(player_id: int, model_stamp: str) -> dict | None:
    # player_type is on the prospects table — we lookup once.
    df = load_prospects_cached()
    rows = df[df["player_id"] == int(player_id)]
    if rows.empty:
        return None
    player_type = rows.iloc[0]["player_type"]
    return build_projection_trace(int(player_id), player_type, n_comps=30)


def _picker(df: pd.DataFrame) -> int | None:
    """Player picker — same sort + label format as Rankings so the user
    can jump between pages with the same selection in mind."""
    df_sorted = df.sort_values("rank").head(2000).copy()
    df_sorted["label"] = (
        df_sorted["name"] + "  (" +
        df_sorted["display_position"].fillna("?") + ", " +
        df_sorted["latest_level"].fillna("?") + ")"
    )
    labels = df_sorted["label"].tolist()
    pid_by_label = dict(zip(df_sorted["label"], df_sorted["player_id"]))
    if not labels:
        st.warning("No prospects in the table — bootstrap may have failed.")
        return None
    default_idx = 0
    if "trace_player_label" in st.session_state:
        prev = st.session_state["trace_player_label"]
        if prev in labels:
            default_idx = labels.index(prev)
    selected = st.selectbox(
        "Pick a prospect to trace",
        options=labels,
        index=default_idx,
        key="trace_player_label",
        help="Sorted by overall rank. Type to search.",
    )
    return int(pid_by_label.get(selected, 0)) or None


def _tier_prob_bar(tier_probs: dict, title: str | None = None):
    rows = [
        {"tier": t, "prob": (tier_probs.get(t, 0.0) or 0.0) * 100.0}
        for t in _TIER_DISPLAY_ORDER
    ]
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("tier:N", sort=_TIER_DISPLAY_ORDER, title=None),
            x=alt.X("prob:Q", title="Probability (%)",
                    scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(domain=_TIER_DISPLAY_ORDER,
                                 range=[_TIER_COLORS[t] for t in _TIER_DISPLAY_ORDER]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("tier:N", title="Tier"),
                alt.Tooltip("prob:Q", title="Probability (%)", format=".1f"),
            ],
        )
        .properties(height=180, title=title or "")
    )


def _comp_tier_count_bar(comps_df: pd.DataFrame):
    """Bar chart of how many of the N comps fell into each tier — the
    raw signal the comp model produces before any blending."""
    if comps_df is None or comps_df.empty:
        return None
    counts = comps_df["tier"].value_counts().reindex(_TIER_DISPLAY_ORDER,
                                                       fill_value=0)
    df = pd.DataFrame({"tier": counts.index, "n": counts.values})
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("tier:N", sort=_TIER_DISPLAY_ORDER, title=None),
            y=alt.Y("n:Q", title="# comps"),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(domain=_TIER_DISPLAY_ORDER,
                                 range=[_TIER_COLORS[t] for t in _TIER_DISPLAY_ORDER]),
                legend=None,
            ),
            tooltip=[alt.Tooltip("tier:N", title="Tier"),
                     alt.Tooltip("n:Q", title="# comps")],
        )
        .properties(height=200)
    )


def _step(n: int, title: str) -> None:
    """Step section header — used 9 times, factored out for consistency."""
    st.markdown(f"### Step {n}. {title}")


# ===========================================================================
# Page entry
# ===========================================================================
st.title("Projection trace")
st.caption("Pick a prospect — the page walks through each pipeline stage "
           "with the values the model actually computed.")

df_prospects = load_prospects_cached()
pid = _picker(df_prospects)
if pid is None:
    st.stop()

trace = _trace(int(pid), model_artifact_stamp())
if trace is None:
    st.warning("No feature data for this player.")
    st.stop()

pd_block = trace["player_data"]
final = trace["final"]
color = _TIER_COLORS.get(final["role_tier"], "#FFF")
st.markdown(
    f"## {pd_block['name']}  "
    f"<span style='color:{color};font-weight:600;font-size:0.55em'>"
    f"&nbsp;{final['role_tier']}</span>",
    unsafe_allow_html=True,
)
fv_part = f"  ·  FV {int(pd_block['fg_fv'])}" if pd_block.get("fg_fv") else ""
st.caption(
    f"{pd_block.get('position') or '?'}  ·  "
    f"{pd_block.get('age') or '?'}yo  ·  "
    f"{pd_block.get('org') or '–'}  ·  "
    f"{pd_block.get('level') or '–'}{fv_part}"
)

st.divider()

# ---------------------------------------------------------------------------
# Step 1 — Player input
# ---------------------------------------------------------------------------
_step(1, "Player input")
st.markdown(
    "Per-dev-stage rows the model has on file for this player. Each row "
    "is the volume-weighted aggregate of their seasons within that stage, "
    "before any pipeline transformation."
)
feat_rows = trace["feature_rows"]
player_type = pd_block["player_type"]
cols_in = (
    ["dev_stage", "year", "highest_level", "total_pa",
     "raw_woba", "k_pct", "bb_pct"]
    if player_type == "hitter"
    else ["dev_stage", "year", "highest_level", "total_ip",
          "raw_fip", "k_pct", "bb_pct"]
)
cols_in = [c for c in cols_in if c in feat_rows.columns]
in_view = feat_rows[cols_in].copy()
for c in ("k_pct", "bb_pct"):
    if c in in_view.columns:
        in_view[c] = in_view[c] * 100.0
st.dataframe(
    in_view, width="stretch", hide_index=True,
    column_config={
        "k_pct":     st.column_config.NumberColumn(format="%.1f%%"),
        "bb_pct":    st.column_config.NumberColumn(format="%.1f%%"),
        "raw_woba":  st.column_config.NumberColumn(format="%.3f"),
        "raw_fip":   st.column_config.NumberColumn(format="%.2f"),
    },
)

# ---------------------------------------------------------------------------
# Step 2 — MiLBe translation
# ---------------------------------------------------------------------------
_step(2, "MiLBe translation")
st.markdown(
    "Each (league, year) cell carries a multiplier that puts that "
    "league's offense / pitching on the MLB scale. The translated stat "
    "is what the comp model actually sees. Raw vs translated for this "
    "player, by dev_stage:"
)
metric_raw = "raw_woba" if player_type == "hitter" else "raw_fip"
metric_milbe = "milbe_woba" if player_type == "hitter" else "milbe_fip"
milbe_cols = ["dev_stage", "year", "highest_level", metric_raw, metric_milbe]
milbe_cols = [c for c in milbe_cols if c in feat_rows.columns]
if metric_raw in feat_rows.columns and metric_milbe in feat_rows.columns:
    milbe_view = feat_rows[milbe_cols].copy()
    # Implicit factor = milbe / raw (excluding zero rows).
    raw_vals = feat_rows[metric_raw].replace(0, pd.NA)
    milbe_view["implied_factor"] = (
        feat_rows[metric_milbe] / raw_vals
    ).round(3)
    fmt_raw = "%.3f" if player_type == "hitter" else "%.2f"
    st.dataframe(
        milbe_view, width="stretch", hide_index=True,
        column_config={
            metric_raw:     st.column_config.NumberColumn(format=fmt_raw),
            metric_milbe:   st.column_config.NumberColumn(format=fmt_raw),
            "implied_factor": st.column_config.NumberColumn(format="%.3f"),
        },
    )
else:
    st.info("MiLBe-translated columns not available for this player_type.")

# ---------------------------------------------------------------------------
# Step 3 — Pick the projection row
# ---------------------------------------------------------------------------
_step(3, "Pick the projection row")
picked = trace["picked_row"]
st.markdown(
    f"**Selected stage:** `{picked['dev_stage']}` "
    f"(level rank {int(picked.get('highest_level_rank') or 0)}, "
    f"position group {picked.get('position_group') or '?'})."
)
st.info(trace["picked_reason"])

# ---------------------------------------------------------------------------
# Step 4 — Comp model: 30 nearest neighbors
# ---------------------------------------------------------------------------
_step(4, "Comp model — 30 nearest neighbors")
st.markdown(
    "Standardized-feature distance against the historical comp pool at "
    "the same dev_stage. Comps are weighted by `similarity²` "
    "(see Methodology)."
)
comps = trace["comps"]
if comps is not None and not comps.empty:
    show = comps.head(30).copy()
    show["similarity"] = show["similarity"] * 100.0
    st.dataframe(
        show[["player_id", "similarity", "tier", "career_war",
              "peak_season_war", "highest_level", "year"]]
        .rename(columns={"similarity": "Sim %",
                          "career_war": "Career WAR",
                          "peak_season_war": "Peak WAR",
                          "highest_level": "Top level",
                          "year": "Stage year"}),
        width="stretch", hide_index=True,
        column_config={
            "Sim %":      st.column_config.NumberColumn(format="%.0f%%"),
            "Career WAR": st.column_config.NumberColumn(format="%.1f"),
            "Peak WAR":   st.column_config.NumberColumn(format="%.1f"),
        },
        height=320,
    )

# Distance breakdown for top 3 comps — which features drove the match?
fbs = trace["feature_breakdown"]
if fbs:
    st.markdown("**Top-3 comp distance breakdown** — z-distance per feature "
                "(lower = closer); weighted contribution to total distance.")
    cols = st.columns(len(fbs))
    for c, fb in zip(cols, fbs):
        c.markdown(f"**{fb['comp_name']}**  ·  Sim {fb['similarity']*100:.0f}%")
        if fb["feature_contribs"]:
            fdf = pd.DataFrame(fb["feature_contribs"])
            fdf["contribution"] = fdf["z_distance"] * fdf["weight"]
            fdf = fdf.sort_values("contribution", ascending=False).head(6)
            chart = (
                alt.Chart(fdf)
                .mark_bar()
                .encode(
                    x=alt.X("contribution:Q", title="Weighted z-dist"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("feature:N"),
                        alt.Tooltip("prospect:Q", format=".3f"),
                        alt.Tooltip("comp:Q", format=".3f"),
                        alt.Tooltip("z_distance:Q", format=".2f"),
                        alt.Tooltip("weight:Q", format=".2f"),
                    ],
                )
                .properties(height=170)
            )
            c.altair_chart(chart, width="stretch")
else:
    st.info("Comp-distance breakdown not available (older comp model).")

# ---------------------------------------------------------------------------
# Step 5 — Aggregated comp outcomes (raw tier probs)
# ---------------------------------------------------------------------------
_step(5, "Aggregated comp outcomes (raw tier probabilities)")
st.markdown(
    "Each comp's outcome (Elite / All-Star / Starter / Platoon-Bench / "
    "Bust) is counted with weight `similarity²`. This is what the comp "
    "model says — *before* any blending or calibration."
)
c5a, c5b = st.columns(2)
with c5a:
    if comps is not None and not comps.empty:
        st.markdown("**Comp count by tier**")
        ch = _comp_tier_count_bar(comps)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
with c5b:
    st.markdown("**Raw comp tier probabilities (weighted)**")
    st.altair_chart(_tier_prob_bar(trace["raw_comp"]["tier_probs"]),
                     width="stretch")
m1, m2, m3 = st.columns(3)
m1.metric("Raw P(MLBer)", f"{trace['raw_comp']['p_mlber']*100:.0f}%")
m2.metric("Raw P(Star)",  f"{trace['raw_comp']['p_star']*100:.0f}%")
m3.metric("Comp career WAR (mean)",
           f"{trace['raw_comp']['projected_career_war']:.1f}")

# ---------------------------------------------------------------------------
# Step 6 — GBM baseline (separate)
# ---------------------------------------------------------------------------
_step(6, "GBM baseline — independent P(MLBer) & P(Star)")
gbm_p = trace["gbm_pred"]["p_mlber_gbm"]
gbm_s = trace["gbm_pred"]["p_star_gbm"]
st.markdown(
    "A gradient-boosted classifier trained on the same features outputs "
    "its own P(MLBer) / P(Star) scalars. Used as the linear-blend "
    "partner with the comp model in Step 7."
)
g1, g2 = st.columns(2)
g1.metric("GBM P(MLBer)",
           f"{gbm_p*100:.0f}%" if gbm_p is not None else "n/a")
g2.metric("GBM P(Star)",
           f"{gbm_s*100:.0f}%" if gbm_s is not None else "n/a")

# ---------------------------------------------------------------------------
# Step 7 — Blend (0.4 comp + 0.6 GBM)
# ---------------------------------------------------------------------------
_step(7, "Blend — 0.4 × comp + 0.6 × GBM (then tier-probability reconciliation)")
st.markdown(
    "Linear blend of the two scalars: `P_blend = 0.4·P_comp + 0.6·P_GBM`. "
    "The blended P(MLBer) / P(Star) are then used to **re-scale the comp "
    "tier distribution** so the marginals match — Elite + All-Star sum to "
    "the blended P(Star), Bust = 1 − blended P(MLBer), and "
    "Starter + Platoon-Bench fill the remainder."
)
post = trace["post_blend"]
b1, b2 = st.columns(2)
b1.metric("Blended P(MLBer)",
           f"{post['p_mlber']*100:.0f}%",
           delta=(f"{(post['p_mlber'] - trace['raw_comp']['p_mlber'])*100:+.1f}pp "
                  f"vs raw comp"),
           delta_color="off")
b2.metric("Blended P(Star)",
           f"{post['p_star']*100:.0f}%",
           delta=(f"{(post['p_star'] - trace['raw_comp']['p_star'])*100:+.1f}pp "
                  f"vs raw comp"),
           delta_color="off")
st.altair_chart(_tier_prob_bar(post["tier_probs"],
                                "Tier probabilities after blend + reconciliation"),
                 width="stretch")

# ---------------------------------------------------------------------------
# Step 8 — Platt calibration
# ---------------------------------------------------------------------------
_step(8, "Platt calibration — per (level_rank, position_group) bucket")
cal = trace["calibration"]
st.markdown(
    f"Per-bucket Platt curve (`{cal['level_name']}` / "
    f"position group `{cal['position_group'] or '–'}`) maps "
    "blended probabilities onto empirical MLBer / Star rates measured "
    "on the 2014-2018 holdout cohort. For hitters the bucket also "
    "splits by position_group (C / MI / CI / OF); pitchers use level "
    "only."
)
st.altair_chart(_tier_prob_bar(cal["tier_probs_after_platt"],
                                "After Platt calibration (before FV prior)"),
                 width="stretch")

# ---------------------------------------------------------------------------
# Step 9 — FV prior blend (if applicable)
# ---------------------------------------------------------------------------
_step(9, "FV prior blend (when an FV grade exists)")
fvp = trace["fv_prior"]
if fvp is None:
    st.info("This prospect has no FV grade — Step 9 is a no-op. "
            "The Step 8 calibrated probabilities are the final output.")
else:
    st.markdown(
        f"`fv_blend = {fvp['fv_blend']:.0f}` (mean of FG + Pipeline FV). "
        "A learned per-bucket Platt curve maps FV → outcome rate; this "
        "prior is blended into the calibrated probability with a "
        "stage-decay weight (heavy at Draft+0, fading to zero by "
        "Draft+5+)."
    )
    st.altair_chart(_tier_prob_bar(fvp["tier_probs_after_fv"],
                                    "After FV prior blend"),
                     width="stretch")

# ---------------------------------------------------------------------------
# Final
# ---------------------------------------------------------------------------
st.divider()
st.markdown("### Final output")
f1, f2, f3, f4 = st.columns(4)
f1.metric("P(MLBer)", f"{final['p_mlber']*100:.0f}%")
f2.metric("P(Star)",  f"{final['p_star']*100:.0f}%")
f3.metric("Role tier", final["role_tier"])
f4.metric("Δ raw→final P(MLBer)",
           f"{(final['p_mlber'] - trace['raw_comp']['p_mlber'])*100:+.1f}pp",
           delta_color="off",
           help="Net shift across all pipeline stages.")
st.altair_chart(_tier_prob_bar(final["tier_probs"],
                                "Final calibrated tier probabilities"),
                 width="stretch")
