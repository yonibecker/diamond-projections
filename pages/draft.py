"""Draft — 2026 MLB amateur draft mock + amateur rankings.

Three sections:
  * Mock first round — BPA assignment by projected career WAR
  * Top-N amateur rankings — overall + by position
  * Consensus deltas — where our model diverges from FG's draft board

Source: ``predraft.py`` projects each amateur on the FG 2026 draft
board (51 prospects in the early-cycle release, deeper as FG updates
through spring). The model is fit on Draft+0 historical cohorts
(drafts 2005-2018) using FV / tool grades / school-type / bio.

Caveats surfaced on the page:
  * Pitcher Draft+0 AUC = 0.47 (worse than random) per the
    stage-stratified walk-forward; pre-pro pitcher signal is
    structurally weak.
  * FG's early-cycle 2026 board is shallow (51 prospects, top FV 55
    = Roch Cholowsky); deeper consensus comparison waits on the
    full board release later in spring.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from diamond_projections.predraft import predict_amateur_class

# 2026 MLB Draft order — first round, top 10 from MLB Draft Lottery
# (announced December 2025). Picks 11-30 are reverse 2025 standings.
# Update this with the official MLB.com order when available; the
# default is a reasonable approximation built from publicly-known
# 2025 standings + the lottery winner.
DRAFT_ORDER_2026 = [
    "Pirates", "Rockies", "Marlins", "Angels", "Athletics",
    "Nationals", "White Sox", "Rangers", "Tigers", "Red Sox",
    "Reds", "Mets", "Padres", "Orioles", "Giants",
    "Twins", "Cubs", "Cardinals", "Diamondbacks", "Yankees",
    "Astros", "Mariners", "Rays", "Brewers", "Royals",
    "Blue Jays", "Phillies", "Guardians", "Braves", "Dodgers",
]


@st.cache_data(show_spinner="Projecting amateur class…")
def _amateur_projections(draft_year: int = 2026) -> pd.DataFrame:
    df = predict_amateur_class(draft_year=draft_year)
    if df.empty:
        return df
    # Derive position group for filtering
    pos_to_group = {
        "C":  "C",  "1B": "INF",  "2B": "INF",  "3B": "INF",  "SS": "INF",
        "DH": "INF", "OF": "OF",  "LF": "OF",  "CF": "OF",  "RF": "OF",
        "P":  "P",  "SP": "P",   "RP": "P",   "SIRP": "P",
    }
    df["position_group"] = df["primary_position"].map(pos_to_group).fillna("OTHER")
    return df


def _consensus_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `consensus_delta` column = (FG ovr_rank − our model rank).
    Positive: we like the player MORE than FG. Negative: less.

    Audit fix: FG flags non-ranked prospects with batch ovr_rank values
    in the 600-900 range (Blake Bowen rank=700, Hacopian=901, etc.).
    Comparing those to our top-N rank produces a misleading +600 delta
    that is NOT a real "we like them more" signal — FG just didn't
    rank them precisely. We mark those as `consensus_delta = NaN` so
    the divergence table doesn't include them.
    """
    df = df.copy()
    df["our_rank"] = (-df["projected_career_war"]).rank(method="min").astype(int)
    # Only treat ovr_rank as an FG ranking if it's in the typical
    # individually-ranked range. Higher batch values are placeholders
    # for "honorable mention / not ranked" cohorts.
    rank_threshold = 100
    fg_rank = df["ovr_rank"].where(df["ovr_rank"] <= rank_threshold)
    df["consensus_delta"] = fg_rank - df["our_rank"]
    return df


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("2026 MLB Draft — Mock + Rankings")
st.caption(
    "Pre-draft projections for the 2026 amateur class. Source: FanGraphs "
    "draft board; model: ``PreDraftModel`` (Draft+0 comp k-NN, fit on "
    "drafts 2005-2018)."
)

df_raw = _amateur_projections(2026)
if df_raw.empty:
    st.warning(
        "No 2026 amateur projections available. Run "
        "`diamond ingest-amateur-class --year 2026` to scrape the FG board, "
        "then `diamond fit-predraft` to train the model."
    )
    st.stop()

df = _consensus_delta(df_raw)

# Caveats banner
st.info(
    f"**{len(df)} prospects projected** from FG's early-cycle 2026 draft "
    "board (deeper as FG updates through spring). "
    "**Pre-draft pitcher AUC is 0.47** per stage-stratified walk-forward — "
    "signal is structurally weak at Draft+0; lean on FV + tools + bonus, "
    "not the model alone."
)

# ---------------------------------------------------------------------------
# Disclaimer — prospects we cannot project
# ---------------------------------------------------------------------------
with st.expander("⚠️ Who's NOT in this list — read first"):
    st.markdown(
        """
The model can only project prospects whose data is in the database.
Several populations of 2026 amateurs are **missing or under-represented**:

* **Prospects not yet on FG's draft board.** FG publishes ~50 prospects
  in their early-cycle release; MLB Pipeline publishes a 100-deep
  Top-100. The current scrape combines both sources for ~110 distinct
  amateurs. FG bumps to ~200-300 later in spring. *Once FG publishes
  the full board, re-run `diamond ingest-amateur-class --year 2026`
  to pick up the additional names.*

* **Cross-source rank divergence.** 39 of 100 Pipeline prospects also
  appear on the FG board. Top-of-board consensus is strong (Cholowsky
  is #1 on both, Emerson 2-vs-4, Lackey 3-vs-5, Flora 4-vs-3) but
  divergence widens below pick 20 — Pipeline ranks Coleman Borthwick
  at #24 vs FG #601, Zion Rose Pipeline #29 vs FG #902. The model
  weights the rank that's PRESENT for each prospect; when both are
  present it uses FG (existing precedence rule). Worth noting if a
  surprising name appears high in our list — they may be Pipeline-
  ranked only.

* **International amateurs** (J-1 / J-2 IFA signees, Asia-amateur
  draftees). FG separates these onto an `international-players` board
  that the current scraper does not consume. Notable 2026-eligible
  internationals (e.g., top Cuban / DR / Venezuelan amateur signees)
  are not projected here.

* **HS pitchers with thin scouting reports.** FG often lists HS
  pitchers with only 2-3 tool grades (FB and CB) populated. The model
  uses what's available but the projection has wider uncertainty
  bands than for college players with deeper grade coverage.

* **Pitchers in general at Draft+0.** Per the
  stage-stratified walk-forward, **pre-pro pitcher P(MLBer) AUC is
  0.47 — worse than random**. The model's pre-draft pitcher signal is
  structurally weak. *Use scouting consensus (FG / MLB Pipeline / BA)
  as your primary guide for pitchers; the model can't beat them at
  Draft+0.*

**Possible cohort impurity.** The amateur scraper matches FG entries
to existing Player rows by name. Cross-cohort name collisions can
slip pro prospects (e.g. Andrew Painter, drafted 2021) into the
amateur pool. These show up labeled with their *prior* draft year,
not 2026. We're working on a date-of-birth tie-break to fix this
(known limitation #4 in CLAUDE.md).

**What this means for the mock draft.** The first round shown below
is a mock of *what we'd do given the prospects we can see*. A real
2026 draft will include ~250 prospects we can't project; treat this
as a model overlay on FG's board, not a ground-truth simulation.
"""
    )

# ---------------------------------------------------------------------------
# Section 1 — Mock first round
# ---------------------------------------------------------------------------
st.header("Mock First Round (BPA)")
st.caption(
    "Best-player-available assignment by projected career WAR. Team needs "
    "are NOT modeled — actual GMs blend BPA with positional + bonus-pool "
    "considerations. Use this as a 'pure-talent' baseline."
)

sorted_df = df.sort_values("projected_career_war", ascending=False).reset_index(drop=True)
n_picks = min(len(DRAFT_ORDER_2026), len(sorted_df))
mock_rows = []
for i in range(n_picks):
    pick = sorted_df.iloc[i]
    mock_rows.append({
        "Pick":        f"1.{i+1:02d}",
        "Team":        DRAFT_ORDER_2026[i],
        "Player":      pick["name"],
        "Pos":         pick["primary_position"],
        "School":      pick["school_type"],
        "FG Rank":     int(pick["ovr_rank"]) if pd.notna(pick["ovr_rank"]) else "—",
        "FG FV":       int(pick["fg_fv"]) if pd.notna(pick["fg_fv"]) else "—",
        "P(MLBer)":    f"{pick['p_mlber']:.0%}",
        "P(Star)":     f"{pick['p_star']:.0%}",
        "Proj WAR":    f"{pick['projected_career_war']:.1f}",
        "Headline":    pick["role_tier"],
    })
mock_df = pd.DataFrame(mock_rows)
st.dataframe(mock_df, use_container_width=True, hide_index=True, height=600)

# ---------------------------------------------------------------------------
# Section 2 — Rankings (overall + by position)
# ---------------------------------------------------------------------------
st.header("Amateur Rankings")
tab_overall, tab_pos = st.tabs(["Overall", "By Position"])

with tab_overall:
    n_show = st.slider("Top N", 10, max(10, len(df)), min(50, len(df)),
                        key="overall_n")
    show = df.sort_values("projected_career_war", ascending=False).head(n_show)
    st.dataframe(
        show[[
            "name", "primary_position", "school_type", "fg_fv", "ovr_rank",
            "our_rank", "p_mlber", "p_star",
            "projected_career_war", "projected_peak_war", "role_tier",
        ]].rename(columns={
            "name": "Player", "primary_position": "Pos", "school_type": "School",
            "fg_fv": "FV", "ovr_rank": "FG Rank", "our_rank": "Our Rank",
            "p_mlber": "P(MLBer)", "p_star": "P(Star)",
            "projected_career_war": "Proj Career WAR",
            "projected_peak_war": "Proj Peak WAR",
            "role_tier": "Tier",
        }),
        use_container_width=True, hide_index=True, height=600,
    )

with tab_pos:
    pos_groups = sorted(df["position_group"].unique().tolist())
    cols = st.columns(len(pos_groups))
    for col, grp in zip(cols, pos_groups):
        with col:
            st.subheader(grp)
            sub = (df[df["position_group"] == grp]
                   .sort_values("projected_career_war", ascending=False)
                   .head(15))
            st.dataframe(
                sub[["name", "primary_position", "fg_fv",
                     "p_mlber", "p_star", "projected_career_war"]]
                .rename(columns={
                    "name": "Player", "primary_position": "Pos",
                    "fg_fv": "FV", "p_mlber": "P(MLBer)", "p_star": "P(Star)",
                    "projected_career_war": "WAR",
                }),
                use_container_width=True, hide_index=True, height=400,
            )

# ---------------------------------------------------------------------------
# Section 3 — Consensus deltas
# ---------------------------------------------------------------------------
st.header("Where We Differ from FG")
st.caption(
    "Big positive `Δ`: we rank the player higher than FG (we like them more). "
    "Big negative: we rank them lower. Threshold: ≥10 spots in either "
    "direction. Players outside FG's top-300 list are flagged as `—`."
)

threshold = 10
# Drop NaN deltas (prospects FG didn't individually rank — rank>100)
divergent = df[df["consensus_delta"].abs() >= threshold].copy()
divergent = divergent.sort_values("consensus_delta", ascending=False)
n_unranked = int(df["consensus_delta"].isna().sum())
if n_unranked > 0:
    st.caption(
        f"({n_unranked} prospects skipped — FG batch-ranked them at "
        "rank > 100 instead of slotting them individually; the delta "
        "isn't meaningful for those.)"
    )
divergent_display = divergent[[
    "name", "primary_position", "school_type", "fg_fv", "ovr_rank",
    "our_rank", "consensus_delta", "p_mlber", "projected_career_war",
]].rename(columns={
    "name": "Player", "primary_position": "Pos", "school_type": "School",
    "fg_fv": "FV", "ovr_rank": "FG Rank", "our_rank": "Our Rank",
    "consensus_delta": "Δ (FG−Us)", "p_mlber": "P(MLBer)",
    "projected_career_war": "Proj WAR",
})

if len(divergent) == 0:
    st.success("No prospects differ by ≥10 spots — model and FG agree.")
else:
    cols_a, cols_b = st.columns(2)
    with cols_a:
        st.subheader(f"We like more (top {threshold}+)")
        higher = divergent[divergent["consensus_delta"] > 0].head(15)
        st.dataframe(
            divergent_display.loc[higher.index],
            use_container_width=True, hide_index=True,
        )
    with cols_b:
        st.subheader(f"We like less (drop {threshold}+)")
        lower = divergent[divergent["consensus_delta"] < 0].head(15)
        st.dataframe(
            divergent_display.loc[lower.index],
            use_container_width=True, hide_index=True,
        )

with st.expander("How disagreements happen"):
    st.markdown("""
**Why we diverge from FG.** The model's k-NN comp pool is fit on
drafts 2005-2018 with full Draft+0 features (FV, tool grades,
height/weight, school type). When the model ranks a prospect
higher than FG, it's typically because:

* **Tool-grade clusters look strong** — even at FV 47, a HS hitter
  with a 60 raw + 60 game-power profile maps to historical comps
  that turned into Starters more often than the FG board's top
  cohort suggests for that overall FV.
* **School-type signal** — 4YR college bats project more reliably
  than HS at the same FV; the model rewards that.

When we rank LOWER than FG:

* **Thin tool grades** — FG might bake in-person scouting reports
  (in-game power, ceiling) that don't show up in the FV table the
  model sees.
* **Pitcher Draft+0 AUC is 0.47** — for any pitcher disagreement,
  trust FG more than the model. The pre-draft pitcher signal is
  structurally weak.

The headline `Δ` is a *prompt for further reading*, not an oracle.
""")

with st.expander("Notes on the mock draft order"):
    st.markdown("""
The order shown is a reasonable approximation of the 2026 MLB Draft
first round based on publicly-known 2025 standings + the December
2025 MLB Draft Lottery results. It is **not** authoritative — when
the official order is published, update `DRAFT_ORDER_2026` in
`pages/draft.py`.

**Best-player-available** assumption: each pick goes to the highest
projected career WAR among un-picked prospects. Real drafts blend
BPA with team needs, bonus-pool slot value, and signability; the
mock here is intentionally pure-talent.
""")
