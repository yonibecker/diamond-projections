"""Methodology — explains MiLBe, the comp model, walk-forward AUCs.

Important page for any reader who wants to weigh the projections honestly:
without context, "P(MLBer) = 73%" reads more precise than it is.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

st.title("Methodology")
st.caption("How Diamond Projections turns minor-league stats into MLB outcome forecasts.")

st.markdown(
    """
### What you're looking at

Diamond Projections is a baseball-prospect projection model inspired by
Nick Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats)
in hockey, where NHLe (NHL-equivalency) is used to translate scoring
between hockey leagues and forecast NHL outcomes. We do the same for
baseball — translating performance across MiLB levels and selected
international leagues onto a common MLB scale, then using a
nearest-neighbors comp model to forecast each prospect's MLB outcome.

Three pieces stack on top of each other:
"""
)

st.markdown("#### 1. MiLBe — minor-league equivalency")
st.markdown(
    """
For every (league, year), we estimate a multiplier that puts that
league's offensive (wOBA) or pitching (FIP and K%–BB%) production on
the MLB scale. The multipliers are fit jointly across leagues using a
**network of player transitions**: when a player plays in two leagues
in adjacent years, the ratio of their performance constrains the two
leagues' factors. Chaining these constraints lets us reach leagues that
don't directly feed MLB (e.g., DSL → MLB), via intermediate steps.

Notable details:
- **Park-neutralized.** wOBA is divided by team park-factor before MiLBe.
- **Survivorship-balanced.** Promotions outnumber demotions ~32:1 at
  Rookie→A. We weight the demotion direction so the symmetric fit
  isn't dominated by promotion-only signal.
- **Age-weighted.** Transitions far from a level's typical age (rehab
  moves, late-bloomer demotion cascades) get down-weighted via a
  Gaussian decay.
- **Frozen for validation only.** Production projections use the full
  factor history; walk-forward validation uses an as-of-year freeze so
  no future information leaks into the test set.
- Mid-season cells without enough cross-level transitions yet fall back
  to a default factor — rows tagged
  `milbe_factor_is_fallback=True` in the table are low-confidence
  (typically all 2026 rows, until ~July).
"""
)

st.markdown("#### 2. The comp model — nearest neighbors at the same dev stage")
st.markdown(
    """
For each (player, dev_stage) row, we find the most similar historical
prospects in feature space — `milbe_woba` / `milbe_fip` / `milbe_kbb`,
plate-discipline rates, age relative to level, height/weight, position
group, draft round (where present), Statcast at MLB, and YoY trajectory
deltas. Distance is L2 in standardized feature space; a Statcast bonus
sharpens MLB-level matches when both the prospect and a comp have real
batted-ball or velocity data. Comps are weighted by `similarity^2`.

Outputs:
- **P(Tier)** — weighted probability across `Elite / All-Star / Starter
  / Platoon-Bench / Bust` from the comp pool.
- **Projected career and peak WAR** — weighted mean of comp careers,
  with an optional "tier-conditional" path used by some headlines.
- **P(MLBer) = 1 − P(Bust)**, **P(Star) = P(Elite) + P(All-Star)**.

The pool excludes two-way prospects (Ohtani-types ≥200 PA + ≥50 IP) so
their combined-WAR outcomes don't contaminate either side's comps.
"""
)

st.markdown("#### 3. Calibration — turning comp probabilities into rates")
st.markdown(
    """
Raw comp-pool tier probabilities are *relative*: a prospect whose
30-comp pool has 8 Elite outcomes scores higher than one with 2, but
the absolute number 8/30 ≈ 27% is not directly the empirical MLBer
rate for that profile. We learn the mapping from raw comp scores to
empirical outcomes on a held-out cohort:

- **Stage-stratified holdout** (CLAUDE.md Tier 6A #1). For every
  historical player drafted in 2011-2014, we take *every* dev_stage
  row they passed through — not just their final stage — and label
  each by their eventual `is_mlber` / `is_star`. A prospect who
  reached MLB contributes is_mlber=1 rows at Rookie, A, A+, AA, MLB;
  a prospect who stalled at A-ball contributes is_mlber=0 rows at
  Rookie and A. This avoids the survivor-bias trap where the
  Rookie/A bucket would otherwise be populated only by players who
  *stalled* there, with a near-0% MLBer rate by construction.
- **One bucket per `level_rank`.** Per-rank Platt-scaling curves at
  Rookie / A / A+ / AA / AAA / MLB, so an AA prospect with raw
  P(MLBer)=0.40 is calibrated against historical AA prospects, not
  lumped with A+ prospects whose empirical rates are different.
- **Platt scaling, not isotonic.** Pure isotonic regression on the
  ~600-row-per-bucket holdout produces 4-7 step plateaus that
  collapse thousands of prospects onto identical `p_bust` values
  (Tier 6A #3). Platt scaling — a 2-parameter logistic — produces a
  smooth monotone curve and eliminates the cliffs.
- **FanGraphs FV prior, blended after calibration.** For prospects
  who carry a FanGraphs Future Value grade (~10% of current
  prospects), we blend a hand-coded FV → outcome-rate prior into
  the calibrated probability with a stage-decay weight (heavy at
  Draft+0, fading to zero at Draft+5+). The numbers are from
  published FG research because the project's historical pool
  carries no FV grades; they will be replaced by a learned
  per-bucket calibrator once historical FV grades are backfilled.

Walk-forward AUC is **structurally invariant** under any calibration
change — `validate_model` operates on raw comp output, not the
calibrator. So the AUCs reported below are honest. What calibration
changes is the *probabilities* surfaced in the app, not the model's
discrimination.
"""
)

st.markdown("#### 4. Tier thresholds, on a long-tail-aware basis")
st.markdown(
    """
- **MLBer**: 500 PA + 2 fWAR (or 200 IP + 2 fWAR for pitchers).
- **Star**: top ~15% career fWAR/PA rate among players who debuted at
  least 10 years before the through-year. Capping the cohort to
  matured careers keeps young hot starts from artificially raising the
  bar.
- **Era-adjusted replacement level.** Replacement runs scale with
  league wOBA (batting) and league FIP (pitching), so the WAR proxy
  doesn't drift across run-environments.

Tier definitions are deliberately conservative — a "Starter" needs to
clear ≥2 fWAR per 600 PA over their career, not just have a couple
good seasons.
"""
)

st.markdown("### Honest walk-forward performance")
st.markdown(
    """
Trained on drafts ≤ 2015 (with a 10-year maturity buffer); tested on
drafts 2016-2019. The test pool excludes any player whose career is
still actively developing.
"""
)

walk_forward_path = Path(__file__).parent.parent / "data" / "validation" / "walk_forward.md"
if walk_forward_path.exists():
    txt = walk_forward_path.read_text()
    st.markdown(txt)
else:
    st.warning(f"walk_forward.md not found at {walk_forward_path}")

st.markdown(
    """
For ranking discrimination (AUC):
- **0.5** = random
- **0.7** = decent for prospect projection
- **0.8+** = strong
- **0.9+** = approaching ceiling for problems with this level of noise

Career WAR RMSE in the 4-6 range is the headline number to be honest
about. It means a single point estimate of "12 WAR" carries ±5 WAR of
real uncertainty even when the model is right on average. The
percentile bands shown in the detail panel reflect this directly.
"""
)

st.markdown("### Known data gaps")
st.markdown(
    """
There are two populations the model has limited insight on. Both stem
from data the model would benefit from but doesn't yet ingest, not
from modeling choices.

**NPB / KBO / CPBL veterans.** Players who played their full pre-MLB
career in foreign professional leagues — Roki Sasaki, Yoshinobu
Yamamoto, Munetaka Murakami, Kazuma Okamoto, Kodai Senga, etc. —
appear in the model with **only their MLB-affiliate stints**. The
schema for foreign-pro stats exists (`international_seasons` and
friends) but is currently empty: no NPB, KBO, CPBL, or LMB data has
been ingested. As a result, NPB veterans in their first 1-2 MLB
seasons read at single-digit MLBer probabilities, even when they
were dominant in NPB. Until ingestion lands, **read the comp list
directly** for these prospects rather than the headline probability.
A scheduled ingestion of foreign-pro stats is queued.

**High-end international amateurs.** Top international free-agent
signings (Felnin Celesten, Sebastian Walcott, Josue De Paula, Lazaro
Montes, Cristhian Vaquero, etc.) start their pro careers in DSL/FCL,
where the population base rate of making MLB is in the single digits.
The comp model k-NN at the same dev stage finds bust-heavy comps,
and the calibrator anchors toward the rank-specific mean. To partly
counteract this, the model **blends in a FanGraphs Future Value
(FV) → outcome-rate prior** at calibration time, with a stage-decay
weight that fades the prior to zero by Draft+5+. The prior numbers
are hand-coded from public FanGraphs research because the project's
own historical pool (≤2014 drafts) carries no FV grades. This is a
useful patch but not a learned prior; rebuilding it as a learned
per-bucket calibrator on `(level_rank, fv_tier)` will be possible
once the historical FV (and signing bonus) backfill ingestion lands.

Two related transparency notes:
- The FV prior is **only blended for prospects who carry an FV
  grade** (~10% of current prospects). Everyone else is unaffected.
- Walk-forward AUC is structurally invariant under the FV blend —
  it operates on raw comp output, not the calibrator — so the AUCs
  reported above are honest. The FV prior changes calibrated
  probabilities surfaced in the app, not the model's discrimination.
"""
)

st.markdown("### What this isn't")
st.markdown(
    """
- **Not scout-grade evaluation.** No video, no body comps, no makeup,
  no projection from scouts who've watched the player. The model
  *uses* FanGraphs FV and 20-80 grades when present, but it's
  fundamentally stats-driven.
- **Not real-time.** Production data refreshes daily during the
  season; model retrains run only in offseason — comps for in-season
  changes lag.
- **Not deterministic.** The comp distance is a similarity metric, not
  a causal model. Two prospects with similar stats can have wildly
  different careers based on factors we don't see (injury, mechanical
  changes, scheme fit).

If you're looking at a single P(MLBer) and using it as a hard prior,
you're using it wrong. The comp list and the percentile bands are the
real outputs — the headline probability is just a summary.
"""
)

st.markdown("### Source code")
st.markdown(
    """
This project is local-only. Pipeline, model, and app live in this
repository. The CLAUDE.md file at the repo root is a running design
log — read it for the unvarnished history of what shipped, what
didn't, and why.
"""
)
