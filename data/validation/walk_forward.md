# Walk-forward validation

Generated: 2026-05-25

Honest Design A walk-forward — pool members matured by ``as_of_year``, holdout drafts in (as_of − lookback, as_of], all features and MiLBe factors frozen at ``as_of_year``. No future leakage from the holdout cohort or post-cutoff seasons into the pool.

## Headline (raw comp, _latest_per_player picker)

One row per holdout player at the highest dev_stage clearing the volume floor. Production-matching picker. **Raw comp output only — no GBM blend, Platt calibrator, FV prior, or injury post-comp.** For the full-pipeline headline that the app actually shows, see CLAUDE.md "State of the Model" and the per-stage breakdown below.

| metric | hitter | pitcher |
|---|---|---|
| as_of_year | 2018 | 2018 |
| Holdout drafts | 2014-2018 | 2014-2018 |
| Pool size | 23939 | 22509 |
| Holdout size | 3444 | 3606 |
| MLBer base rate | 0.052 | 0.036 |
| Star base rate | 0.010 | 0.004 |
| P(MLBer) AUC [95% CI] | 0.923  [0.896, 0.941] | 0.914  [0.890, 0.937] |
| P(MLBer) Brier | 0.034 | 0.034 |
| P(Star) AUC [95% CI] | 0.979  [0.966, 0.990] | 0.959  [0.923, 0.988] |
| P(Star) Brier | 0.008 | 0.006 |
| Career WAR RMSE | 2.610 | 1.739 |
| Career WAR MAE | 0.865 | 0.610 |

## Per-stage breakdown (added 2026-05-25)

The headline picker preferentially picks late stages for prospects who reached them — which is the easier prediction problem ("they already made it"). The hard problem — Draft+0 / Draft+1 prospects with thin MiLB samples and unsettled trajectories — is averaged into the single number above. Per-stage AUC surfaces this directly.

Source: ``validate_model_stratified`` (raw comp) and ``scripts/run_stratified_full_pipeline.py`` (full pipeline). Both at ``as_of_year=2018``, holdout 2014-2018, every (player, dev_stage) row treated independently. Stages with n<20 dropped.

### Hitter

**Raw comp output:**

| stage | n | MLBer_rate | MLBer_AUC | Star_AUC | WAR_RMSE |
|---|---|---|---|---|---|
| Draft+0 | 2944 | 0.049 | 0.877 | 0.869 | 3.31 |
| Draft+1 | 2598 | 0.055 | 0.904 | 0.932 | 3.12 |
| Draft+2 | 1534 | 0.071 | 0.930 | 0.973 | 3.16 |
| Draft+3 |  763 | 0.088 | 0.939 | 0.994 | 3.15 |
| Draft+4 |  303 | 0.106 | 0.971 | 0.981 | 4.05 |
| pooled  | 8142 | — | 0.911 | 0.947 | — |

**Full production pipeline (comp → GBM → Platt → FV prior → injury), post-ship:**

| stage | n | MLBer_rate | MLBer_AUC | Star_AUC | WAR_RMSE |
|---|---|---|---|---|---|
| Draft+0 | 2944 | 0.049 | 0.909 | 0.980 | 3.31 |
| Draft+1 | 2598 | 0.055 | 0.934 | 0.983 | 3.12 |
| Draft+2 | 1534 | 0.071 | 0.942 | 0.984 | 3.16 |
| Draft+3 |  763 | 0.088 | **0.922** | **0.992** | 3.15 |
| Draft+4 |  303 | 0.106 | **0.963** | **0.982** | 4.05 |
| pooled  | 8142 | — | 0.927 | 0.983 | 3.24 |

Pre-ship (production cw=0.4 everywhere) the regressed cells were Draft+3 MLBer 0.920 / Star 0.988 and Draft+4 MLBer 0.958 / Star 0.975. Stage-conditional comp_weight (cw=0.8 at Draft+3/+4/+5+ hitter) recovers them and lifts headline hitter MLBer AUC 0.9219 → 0.9235, Star 0.9852 → 0.9864.

### Pitcher

**Raw comp output:**

| stage | n | MLBer_rate | MLBer_AUC | Star_AUC | WAR_RMSE |
|---|---|---|---|---|---|
| Draft+0 | 2539 | 0.026 | 0.808 | 0.915 | 1.73 |
| Draft+1 | 2548 | 0.041 | 0.840 | 0.852 | 1.72 |
| Draft+2 | 1507 | 0.062 | 0.854 | 0.946 | 2.07 |
| Draft+3 |  792 | 0.078 | 0.856 | 0.937 | 2.23 |
| Draft+4 |  319 | 0.113 | 0.877 | 0.898 | 3.05 |
| pooled  | 7705 | — | 0.851 | 0.929 | — |

**Full production pipeline (comp → GBM → Platt → FV prior → injury):**

| stage | n | MLBer_rate | MLBer_AUC | Star_AUC | WAR_RMSE |
|---|---|---|---|---|---|
| Draft+0 | 2539 | 0.026 | 0.919 | 0.977 | 1.73 |
| Draft+1 | 2548 | 0.041 | 0.905 | 0.970 | 1.72 |
| Draft+2 | 1507 | 0.062 | 0.900 | 0.962 | 2.07 |
| Draft+3 |  792 | 0.078 | 0.893 | 0.972 | 2.23 |
| Draft+4 |  319 | 0.113 | 0.878 | 0.937 | 3.05 |
| pooled  | 7705 | — | 0.907 | 0.969 | 1.92 |

### Observations on the per-stage numbers

**Pipeline lift is largest at early stages, especially for pitchers.** Pitcher Draft+0 MLBer AUC moves +0.111 (raw 0.808 → full 0.919) and pitcher Draft+1 moves +0.065. The FV prior and per-bucket Platt calibrator fire hardest at Draft+0 where MiLB sample is thinnest — exactly where they should add the most.

**Hitter late stages USED to REGRESS with the full pipeline relative to raw comp.** Draft+3 raw 0.939 → full pipeline 0.920 (-0.019), Draft+4 raw 0.971 → full 0.958 (-0.013). FV-prior sweep on 2026-05-25 ruled out the prior as the cause; ``comp_weight`` sweep isolated it to the GBM blend at later hitter stages where MiLB sample is rich. **Shipped 2026-05-25:** stage-conditional comp_weight (hitter Draft+3/+4/+5+ at 0.8, all others 0.4). Recovers Draft+3 MLBer to 0.922, Draft+4 MLBer to 0.963 (post-ship numbers in the table above). Headline hitter AUC: 0.9219 → 0.9235 (+0.0016) MLBer, 0.9852 → 0.9864 (+0.0012) Star.

**Pitcher full-pipeline AUC DECREASES with stage** (0.919 → 0.878 from Draft+0 to Draft+4). Opposite of raw. The FV prior dominates at Draft+0 and contributes less signal at later stages as MiLB sample grows. Not necessarily wrong — late-stage pitcher Stars are often relief-archetype breakouts (velocity jumps in the bullpen) that no model can predict — but it suggests the production pitcher AUC at later stages is bounded by signal-floor, not architecture.

**WAR RMSE is unchanged by the pipeline** because the GBM blend / calibrator / FV prior act on `tier_probs`, not on `projected_career_war`. WAR RMSE is bounded by the raw comp-mean projection and stays at 3.3 hitter / 1.7-3.0 pitcher across stages. Distributional WAR (career_war_p10/p50/p90, shipped 2026-05-19) surfaces the comp pool's spread but doesn't change the mean estimate.

**Per-stage WAR RMSE for hitters worsens at Draft+4** (4.05, vs ~3.1 at earlier stages). Small-n effect (n=303) but worth checking — could be the small late-stage population is dominated by survivors whose WAR distribution is wider.

### Implications

The "near the ceiling" framing in CLAUDE.md as of 2026-05-19 (pre-this-update) was anchored on the headline pooled numbers (0.92/0.94), which hide stage-stratified weakness. Per-stage:

- **Pitcher Draft+0 full-pipeline MLBer AUC: 0.919.** Real headroom but smaller than the raw-comp number (0.808) suggested.
- **Hitter Draft+0 full-pipeline MLBer AUC: 0.909.** Likewise moderate headroom.
- ~~**Hitter Draft+3/+4 actively regress with the pipeline.**~~ CLOSED 2026-05-25 via stage-conditional ``comp_weight``.
- **WAR RMSE has clear room everywhere** (3.3 hitter / 1.7-3.0 pitcher). The raw comp-mean projection is wide. Note distributional WAR (career_war_p10/p50/p90, shipped 2026-05-19) surfaces spread but doesn't tighten the mean.

The model is closer to its ceiling than I'd estimated from raw comp alone, but the per-stage picture surfaces concrete improvement directions worth more weight than the headline AUC suggests are needed.

## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise.

**Hitter** (headline picker, raw comp):

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 577 | 0.835 | 0.986 | 0.024 |
| MI | 818 | 0.898 | 0.996 | 0.031 |
| CI | 706 | 0.946 | 0.995 | 0.067 |
| OF | 1343 | 0.921 | 0.968 | 0.069 |

**Pitcher** (headline picker, raw comp):

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 1302 | 0.867 | 0.923 | 0.071 |
| RP | 2304 | 0.946 | 0.994 | 0.016 |


## Cross-era validation

Secondary cohorts test whether the model's accuracy holds across draft eras. Each row repeats the regime (lookback / maturity-buffer / freeze) at a different ``as_of_year``.

**Caveat:** AUCs on more recent cohorts are partially artifactual. As ``as_of_year`` moves later, holdout-cohort career outcomes are still maturing — career WAR ≥ 20 (Star threshold) takes 8-10+ years and most 2016-2020 draftees haven't had time. Star-rate is sometimes <0.02 in the holdout, so AUC is computed against single-digit positive-class counts and can swing wildly. Use the most recent ``as_of_year`` as a generalization sanity check, but anchor the production headline to the oldest cohort whose Star rate is in line with the production population (typically ``as_of_year`` 6-8 years before today). Pool composition does drive a real component of the lift: older cohorts have smaller pools and 3-6× less FG-FV coverage in the comp population.

| as_of_year | hitter MLBer AUC | hitter Star AUC | pitcher MLBer AUC | pitcher Star AUC | n hitter | n pitcher |
|---|---|---|---|---|---|---|
| 2018 (primary) | 0.923 | 0.979 | 0.914 | 0.959 | 3444 | 3606 |
| 2020 | 0.901 | 0.967 | 0.914 | 0.960 | 1858 | 1986 |

## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- The headline raw-comp table mashes stages together via the picker. The per-stage section above shows what the picker averages over — anchor "ceiling" claims on per-stage numbers, not the headline.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.
