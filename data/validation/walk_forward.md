# Walk-forward validation

Generated: 2026-05-12

Honest Design A walk-forward — pool members matured by ``as_of_year``, holdout drafts in (as_of − lookback, as_of], all features and MiLBe factors frozen at ``as_of_year``. No future leakage from the holdout cohort or post-cutoff seasons into the pool.

## Headline (idxmax-per-player)

One row per holdout player at their most mature dev stage.

| metric | hitter | pitcher |
|---|---|---|
| as_of_year | 2018 | 2018 |
| Holdout drafts | 2014-2018 | 2014-2018 |
| Pool size | 23939 | 22509 |
| Holdout size | 3444 | 3606 |
| MLBer base rate | 0.052 | 0.036 |
| Star base rate | 0.010 | 0.004 |
| P(MLBer) AUC [95% CI] | 0.923  [0.897, 0.943] | 0.908  [0.883, 0.934] |
| P(MLBer) Brier | 0.033 | 0.033 |
| P(Star) AUC [95% CI] | 0.981  [0.969, 0.991] | 0.961  [0.930, 0.989] |
| P(Star) Brier | 0.008 | 0.005 |
| Career WAR RMSE | 2.596 | 1.723 |
| Career WAR MAE | 0.812 | 0.590 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 23939, 8142 stratified rows / 3444 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 2944 | 0.878 | 0.838 |
| Draft+1 | 2598 | 0.902 | 0.923 |
| Draft+2 | 1534 | 0.916 | 0.976 |
| Draft+3 | 763 | 0.940 | 0.995 |
| Draft+4 | 303 | 0.976 | 0.981 |
| **pooled** | 8142 | **0.908** | **0.943** |

**Pitcher** (pool 22509, 7705 stratified rows / 3606 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 2539 | 0.798 | 0.914 |
| Draft+1 | 2548 | 0.823 | 0.835 |
| Draft+2 | 1507 | 0.847 | 0.955 |
| Draft+3 | 792 | 0.855 | 0.926 |
| Draft+4 | 319 | 0.878 | 0.916 |
| **pooled** | 7705 | **0.843** | **0.917** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 577 | 0.826 | 0.986 | 0.024 |
| MI | 818 | 0.892 | 0.996 | 0.031 |
| CI | 706 | 0.937 | 0.995 | 0.067 |
| OF | 1343 | 0.931 | 0.969 | 0.069 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 1184 | 0.854 | 0.922 | 0.077 |
| RP | 2422 | 0.933 | 0.994 | 0.016 |


## Cross-era validation

Secondary cohorts test whether the model's accuracy holds across draft eras. Each row repeats the regime (lookback / maturity-buffer / freeze) at a different ``as_of_year``.

**Caveat:** AUCs on more recent cohorts are partially artifactual. As ``as_of_year`` moves later, holdout-cohort career outcomes are still maturing — career WAR ≥ 20 (Star threshold) takes 8-10+ years and most 2016-2020 draftees haven't had time. Star-rate is sometimes <0.02 in the holdout, so AUC is computed against single-digit positive-class counts and can swing wildly. Use the most recent ``as_of_year`` as a generalization sanity check, but anchor the production headline to the oldest cohort whose Star rate is in line with the production population (typically ``as_of_year`` 6-8 years before today). Pool composition does drive a real component of the lift: older cohorts have smaller pools and 3-6× less FG-FV coverage in the comp population.

| as_of_year | hitter MLBer AUC | hitter Star AUC | pitcher MLBer AUC | pitcher Star AUC | n hitter | n pitcher |
|---|---|---|---|---|---|---|
| 2018 (primary) | 0.923 | 0.981 | 0.908 | 0.961 | 3444 | 3606 |
| 2020 | 0.912 | 0.968 | 0.919 | 0.961 | 1858 | 1986 |

## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.