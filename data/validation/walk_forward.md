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
| P(MLBer) AUC [95% CI] | 0.726  [0.683, 0.771] | 0.689  [0.634, 0.742] |
| P(MLBer) Brier | 0.210 | 0.240 |
| P(Star) AUC [95% CI] | 0.913  [0.866, 0.952] | 0.835  [0.697, 0.927] |
| P(Star) Brier | 0.060 | 0.033 |
| Career WAR RMSE | 6.801 | 4.112 |
| Career WAR MAE | 4.962 | 2.823 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 6302, 1366 stratified rows / 520 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 409 | 0.554 | 0.528 |
| Draft+1 | 398 | 0.678 | 0.774 |
| Draft+2 | 296 | 0.699 | 0.904 |
| Draft+3 | 180 | 0.774 | 0.975 |
| Draft+4 | 83 | 0.915 | 0.924 |
| **pooled** | 1366 | **0.685** | **0.807** |

**Pitcher** (pool 6738, 1660 stratified rows / 657 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 377 | 0.636 | 0.788 |
| Draft+1 | 500 | 0.612 | 0.701 |
| Draft+2 | 392 | 0.655 | 0.840 |
| Draft+3 | 258 | 0.688 | 0.831 |
| Draft+4 | 133 | 0.788 | 0.816 |
| **pooled** | 1660 | **0.660** | **0.795** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 69 | 0.686 | 0.971 | 0.203 |
| MI | 104 | 0.815 | 0.960 | 0.240 |
| CI | 119 | 0.678 | 0.974 | 0.395 |
| OF | 228 | 0.706 | 0.884 | 0.408 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 378 | 0.627 | 0.827 | 0.241 |
| RP | 279 | 0.750 | 0.912 | 0.140 |


## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.