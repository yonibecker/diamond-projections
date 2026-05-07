# Walk-forward validation

Generated: 2026-05-07

Honest Design A walk-forward — pool members matured by ``as_of_year``, holdout drafts in (as_of − lookback, as_of], all features and MiLBe factors frozen at ``as_of_year``. No future leakage from the holdout cohort or post-cutoff seasons into the pool.

## Headline (idxmax-per-player)

One row per holdout player at their most mature dev stage.

| metric | hitter | pitcher |
|---|---|---|
| as_of_year | 2018 | 2018 |
| Holdout drafts | 2014-2018 | 2014-2018 |
| Pool size | 6302 | 6738 |
| Holdout size | 520 | 657 |
| MLBer base rate | 0.344 | 0.198 |
| Star base rate | 0.065 | 0.021 |
| P(MLBer) AUC [95% CI] | 0.724  [0.681, 0.771] | 0.687  [0.631, 0.739] |
| P(MLBer) Brier | 0.210 | 0.240 |
| P(Star) AUC [95% CI] | 0.916  [0.871, 0.954] | 0.832  [0.694, 0.925] |
| P(Star) Brier | 0.059 | 0.033 |
| Career WAR RMSE | 6.756 | 4.105 |
| Career WAR MAE | 4.900 | 2.819 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 6302, 1366 stratified rows / 520 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 409 | 0.550 | 0.542 |
| Draft+1 | 398 | 0.672 | 0.777 |
| Draft+2 | 296 | 0.700 | 0.905 |
| Draft+3 | 180 | 0.770 | 0.975 |
| Draft+4 | 83 | 0.914 | 0.924 |
| **pooled** | 1366 | **0.682** | **0.812** |

**Pitcher** (pool 6738, 1660 stratified rows / 657 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 377 | 0.639 | 0.790 |
| Draft+1 | 500 | 0.611 | 0.705 |
| Draft+2 | 392 | 0.655 | 0.839 |
| Draft+3 | 258 | 0.686 | 0.824 |
| Draft+4 | 133 | 0.784 | 0.813 |
| **pooled** | 1660 | **0.659** | **0.796** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 69 | 0.681 | 0.971 | 0.203 |
| MI | 104 | 0.813 | 0.960 | 0.240 |
| CI | 119 | 0.672 | 0.973 | 0.395 |
| OF | 228 | 0.706 | 0.887 | 0.408 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 378 | 0.624 | 0.826 | 0.241 |
| RP | 279 | 0.749 | 0.907 | 0.140 |


## Cross-era validation

Secondary cohorts test whether the model's accuracy holds across draft eras. Each row repeats the regime (lookback / maturity-buffer / freeze) at a different ``as_of_year``. AUC drift between cohorts indicates feature-set bias toward one era's data conventions.

| as_of_year | hitter MLBer AUC | hitter Star AUC | pitcher MLBer AUC | pitcher Star AUC | n hitter | n pitcher |
|---|---|---|---|---|---|---|
| 2018 (primary) | 0.724 | 0.916 | 0.687 | 0.832 | 520 | 657 |
| 2020 | 0.760 | 0.890 | 0.717 | 0.962 | 409 | 457 |

## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.