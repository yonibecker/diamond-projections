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
| P(MLBer) AUC [95% CI] | 0.707  [0.662, 0.761] | 0.694  [0.632, 0.740] |
| P(MLBer) Brier | 0.213 | 0.242 |
| P(Star) AUC [95% CI] | 0.918  [0.865, 0.953] | 0.803  [0.667, 0.914] |
| P(Star) Brier | 0.059 | 0.033 |
| Career WAR RMSE | 6.829 | 4.072 |
| Career WAR MAE | 4.957 | 2.807 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 6302, 1366 stratified rows / 520 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 409 | 0.559 | 0.521 |
| Draft+1 | 398 | 0.660 | 0.724 |
| Draft+2 | 296 | 0.692 | 0.902 |
| Draft+3 | 180 | 0.747 | 0.960 |
| Draft+4 | 83 | 0.911 | 0.925 |
| **pooled** | 1366 | **0.673** | **0.794** |

**Pitcher** (pool 6738, 1660 stratified rows / 657 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 377 | 0.621 | 0.757 |
| Draft+1 | 500 | 0.621 | 0.674 |
| Draft+2 | 392 | 0.664 | 0.832 |
| Draft+3 | 258 | 0.681 | 0.794 |
| Draft+4 | 133 | 0.786 | 0.819 |
| **pooled** | 1660 | **0.661** | **0.781** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 69 | 0.679 | 0.912 | 0.203 |
| MI | 104 | 0.775 | 0.958 | 0.240 |
| CI | 119 | 0.663 | 0.947 | 0.395 |
| OF | 228 | 0.678 | 0.893 | 0.408 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 378 | 0.639 | 0.802 | 0.241 |
| RP | 279 | 0.738 | 0.820 | 0.140 |


## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.