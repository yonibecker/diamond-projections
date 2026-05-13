# Walk-forward validation

Generated: 2026-05-12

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
| P(MLBer) AUC [95% CI] | 0.724  [0.681, 0.771] | 0.699  [0.645, 0.751] |
| P(MLBer) Brier | 0.210 | 0.239 |
| P(Star) AUC [95% CI] | 0.916  [0.871, 0.954] | 0.847  [0.702, 0.937] |
| P(Star) Brier | 0.059 | 0.032 |
| Career WAR RMSE | 6.756 | 4.076 |
| Career WAR MAE | 4.900 | 2.794 |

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
| SP | 378 | 0.636 | 0.833 | 0.241 |
| RP | 279 | 0.761 | 0.942 | 0.140 |


## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome adjustment. The published numbers are now pure comp-model + GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap prospects table actually sees.