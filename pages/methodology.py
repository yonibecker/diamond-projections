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
"""
)

# ---------------------------------------------------------------------------
# Pipeline diagram + math walkthrough
# ---------------------------------------------------------------------------
st.markdown("### How a prospect flows through the model")

_pipeline_img = (
    Path(__file__).parent.parent
    / "data" / "images" / "methodology" / "pipeline.png"
)
if _pipeline_img.exists():
    st.image(str(_pipeline_img), use_container_width=True)
else:
    st.warning(f"Pipeline diagram not found at {_pipeline_img}. "
               "Run `python scripts/render_methodology_diagram.py`.")

st.markdown(
    """
The pipeline runs **left to right** at projection time. Each step takes
the previous step's output and refines it:

**Step 1 — Prospect input.** Per-season minor-league stats, position,
height/weight, scouting grades (FanGraphs FV + 20-80 tools), draft
round / pick / signing bonus, country, plus Statcast at MLB-level
when available.

**Step 2 — MiLBe translation.** Every (league, year) cell gets a
multiplier that puts that league's wOBA / FIP / K%–BB% on the MLB
scale. The multipliers are fit jointly via a **network of player
transitions** (when a player plays in two leagues in adjacent years,
the ratio of their performance constrains the two leagues' factors).

For wOBA in league j at year t, the translated stat is:
"""
)
st.latex(
    r"\text{milbe\_woba}_{i, j, t} = \text{wOBA}_{i, j, t} "
    r"\cdot f^{\text{batting}}_{j, t}"
)
st.markdown(
    """
Pitcher analog uses two factors per cell — $f^{\\text{FIP}}$ and
$f^{\\text{K-BB}}$. The factors $f$ are fit by weighted least squares
(WLS) over all transition equations
$\\log f_a - \\log f_b = \\log(\\text{stat}_a / \\text{stat}_b)$.
For the foreign-pro leagues (NPB / KBO / CPBL / LMB), the threshold
to fit a real factor is lowered to 3 transitions / 3 players (vs 15
domestically) since cross-league signings are rare. Cells with no
transitions fall back to level-equivalence priors with Kalman
shrinkage toward the prior year.

**Step 3 — Comp model (k-nearest neighbors).** For each prospect at
each developmental stage (Draft+0 / Draft+1 / … / Draft+5+), we find
the 30 most similar historical prospects in standardized feature
space:
"""
)
st.latex(
    r"d(p, q) = \sqrt{\sum_{k} w_k \cdot "
    r"\left(\frac{x_{p,k} - x_{q,k}}{\sigma_k}\right)^2}"
)
st.markdown(
    """
where $w_k$ is the feature's weight (e.g. 5.0 for `is_foreign_pro_origin`,
2.0 for `milbe_woba`, lower for height/weight) and $\\sigma_k$ is the
feature's standard deviation across the historical pool. Comps are
then weighted by $\\text{sim}^2 = e^{-2 \\cdot d / \\bar{d}}$ and
contribute their tier outcomes:
"""
)
st.latex(
    r"\tilde{P}(\text{tier}) = \frac{\sum_{c \in N_{30}(p)} "
    r"\text{sim}(p, c)^2 \cdot \mathbb{1}[\text{tier}_c = \text{tier}]}"
    r"{\sum_{c \in N_{30}(p)} \text{sim}(p, c)^2}"
)
st.markdown(
    """
Projected career and peak WAR are computed the same way (weighted
mean of comp careers).

**Step 4 — GBM blend.** A gradient-boosted baseline trained on the
same features outputs a calibrated direct $P(\\text{MLBer})$ and
$P(\\text{Star})$ scalars. We blend with the comp output:
"""
)
st.latex(
    r"P_{\text{blend}} = w_{\text{comp}} \cdot P_{\text{comp}} + "
    r"(1 - w_{\text{comp}}) \cdot P_{\text{GBM}}, \quad "
    r"w_{\text{comp}} = 0.4"
)
st.markdown(
    """
The 60/40 weight toward GBM was chosen by walk-forward grid search
— it captures non-linear interactions the comp model misses, but
the comp model contributes the *tier distribution* (which the GBM
doesn't produce directly).

**Step 5 — Calibrator (per-bucket Platt scaling).** Raw comp/GBM
probabilities are *relative*: a prospect whose 30-comp pool has 8
Elite outcomes scores higher than one with 2, but 8/30 ≈ 27% is not
the empirical MLBer rate for that profile. We learn a Platt curve
per `level_rank` bucket on the 2014-2018 holdout cohort:
"""
)
st.latex(
    r"P_{\text{cal}} = \sigma(\alpha_b \cdot P_{\text{blend}} + \beta_b)"
)
st.markdown(
    """
where $\\sigma$ is the logistic function and $b$ is the prospect's
highest-level bucket (Rookie / A / A+ / AA / AAA / MLB). One Platt
curve per bucket so an AA prospect's calibration is anchored to
historical AA rates, not lumped with A+.

**Step 6 — FV prior blend.** When the prospect carries a FanGraphs
FV grade, we blend a learned FV → outcome-rate prior into the
calibrated probability with a stage-decay weight:
"""
)
st.latex(
    r"P_{\text{cal+FV}} = (1 - \lambda_s) \cdot P_{\text{cal}} + "
    r"\lambda_s \cdot P_{\text{FV}}(\text{fg\_fv})"
)
st.markdown(
    """
where $\\lambda_s$ runs from 0.45 at Draft+0 to 0.0 at Draft+5+ —
the prior dominates when there's no pro signal, fades out as
pro stats accumulate. $P_{\\text{FV}}$ is itself a learned Platt
curve fit on `(FV → is_mlber)` per player_type (Wave 3 #1).

**Step 7 — Tier 8: observed-outcome adjustment.** For prospects who
have already accumulated MLB plate appearances or innings, we apply
a Bayesian update against per-tier rate-stat likelihoods (Gaussian
Naive Bayes on WAR/PA, wOBA, K%, ISO for hitters; WAR/IP, FIP, K%,
BB% for pitchers):
"""
)
st.latex(
    r"P_{\text{post}}(\text{tier}) \propto "
    r"P_{\text{prior}}(\text{tier}) \cdot "
    r"\mathcal{L}(\text{observed stats} \mid \text{tier})^w, \quad "
    r"w = \frac{n}{n + n_0}"
)
st.markdown(
    """
where $n$ is observed MLB volume (PA or IP) and $n_0$ is a
shrinkage strength so a 50-IP hot start can't dominate the prior.
The soft update only fires above ≥400 PA / 50 IP — small-sample
rate stats are too noisy below that.

**Hard floor.** A prospect who's crossed the unambiguous-MLBer
threshold:
"""
)
st.latex(
    r"P(\text{MLBer}) = 1 \quad \text{if} \quad "
    r"\text{mlb\_pa} \geq 500 \text{ (or } \text{mlb\_ip} \geq 200) "
    r"\text{ AND } \text{mlb\_war} \geq 2"
)
st.markdown(
    """
…has $P(\\text{Bust})$ zeroed and probability mass redistributed
across the four MLBer tiers. **They ARE an MLBer.**

**Output.** Per-tier probability vector, headline $P(\\text{MLBer})$
and $P(\\text{Star})$, projected career WAR + peak WAR, and the top
30 historical comps with similarity scores.

---

### Worked example: tracing one prospect

Take **Yoshinobu Yamamoto** (RHP, signed by Dodgers from Orix Buffaloes
in late 2023). Here's how each step transforms his data in 2026:

1. **Input.** ~1100 NPB innings (2017-2023, JPPL) + ~660 MLB innings
   (2024-2026), height 5'10", country = Japan, no FG FV grade.
2. **MiLBe.** His JPPL years' FIP gets multiplied by the JPPL→MLB
   factor (~1.13 — fitted from observed Darvish/Tanaka/Maeda
   transitions, post Wave 3 #2). Effective career milbe_FIP $\\approx$
   3.07 across his Draft+5+ stage.
3. **Comp model.** Top 30 nearest neighbors include Senga, Tanaka,
   Darvish, Maeda, Imanaga, Wei-Yin Chen. Tier mix: ~50% Starter or
   higher.
4. **GBM blend.** $P_{\\text{comp}} = 0.66, P_{\\text{GBM}} = 0.71$,
   $P_{\\text{blend}} = 0.4 \\cdot 0.66 + 0.6 \\cdot 0.71 = 0.69$.
5. **Calibrator.** Bucket = MLB (rank 6). Platt curve maps $0.69
   \\to 0.94$.
6. **FV prior.** No FV grade → no blend. $P = 0.94$ unchanged.
7. **Tier 8.** mlb_ip = 660, mlb_war = 12.6. Hard floor fires:
   $P(\\text{MLBer}) = 1.0$. Soft update reshapes the four MLBer
   tiers using his observed FIP, K%, BB%, lifting Elite mass to
   ~0.89.

**Final headline:** P(MLBer) = 100%, P(Star) = 89%, role tier = Elite.

A different prospect (Roki Sasaki, 2025 Dodgers signing, ~84 MLB IP
struggling) would be routed through the **foreign-pro NPB-stage
bypass** (because his NPB stage gives a more honest signal than 84
IP of MLB rookie struggles). The bypass skips steps 4 and 5 and
applies only the Tier 8 hard floor — which doesn't fire (he hasn't
crossed 200 IP). Result: $P(\\text{MLBer}) \\approx 0.48$ — the raw
comp output from his peak NPB year, with NPB-vet neighbors. See
CLAUDE.md limitation #1 for why this is the right routing.

---
"""
)

st.markdown(
    """
### The three pieces in detail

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

The pool excludes two-way prospects (Ohtani-types ≥1000 PA + ≥200 IP) so
their combined-WAR outcomes don't contaminate either side's comps.
Only Shohei Ohtani matches in the historical pool — the looser
(200 PA / 50 IP) threshold previously caught any NL pitcher with
substantial career batting (Greinke 654 PA, Kershaw 847 PA) and
incorrectly excluded them from the pitcher comp pool.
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
  historical player drafted in 2014-2018, we take *every* dev_stage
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
- **Star (volume-only, post-overhaul)**:
  - Hitters: career fWAR ≥ 20.
  - Pitchers: career fWAR ≥ 15.

  Earlier rate-based definition (top 15% career fWAR/PA rate)
  over-rewarded short-burst relievers (Aroldis Chapman 6.0 WAR/200IP)
  while filtering out high-volume aces (Halladay 4.06 rate, 36 WAR
  career). Volume-only makes the Star set MiLB-predictable —
  pitcher raw P(Star) AUC jumped 0.642 → 0.814 after the switch.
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
Honest Design A walk-forward — pool members matured by ``as_of_year=2018``,
holdout drafts 2014-2018, all features and MiLBe factors frozen at
2018. No future leakage from the holdout cohort or post-cutoff
seasons into the pool. Multi-cohort robustness (as_of=2015/2018/2020)
with 95% bootstrap CIs in
``data/validation/multi_year_walk_forward.md``: pitcher P(Star) AUC
≥ 0.80 across every cohort.

The test pool excludes any player whose career is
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
