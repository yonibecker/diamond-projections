# Walk-forward validation

Generated: 2026-05-06

Honest Design A walk-forward — pool members matured by ``as_of_year``, holdout drafts in (as_of − lookback, as_of], all features and MiLBe factors frozen at ``as_of_year``. No future leakage from the holdout cohort or post-cutoff seasons into the pool.

## Headline (idxmax-per-player)

One row per holdout player at their most mature dev stage.

| metric | hitter | pitcher |
|---|---|---|
| as_of_year | 2018 | 2018 |
| Holdout drafts | 2014-2018 | 2014-2018 |
| Pool size | 6408 | 6888 |
| Holdout size | 518 | 659 |
| MLBer base rate | 0.346 | 0.196 |
| Star base rate | 0.064 | 0.020 |
| P(MLBer) AUC [95% CI] | 0.700  [0.652, 0.748] | 0.688  [0.636, 0.732] |
| P(MLBer) Brier | 0.214 | 0.240 |
| P(Star) AUC [95% CI] | 0.911  [0.858, 0.953] | 0.814  [0.607, 0.927] |
| P(Star) Brier | 0.058 | 0.032 |
| Career WAR RMSE | 6.706 | 3.673 |
| Career WAR MAE | 4.943 | 2.716 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 6408, 1368 stratified rows / 518 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 406 | 0.565 | 0.513 |
| Draft+1 | 398 | 0.659 | 0.725 |
| Draft+2 | 299 | 0.693 | 0.884 |
| Draft+3 | 181 | 0.745 | 0.957 |
| Draft+4 | 84 | 0.897 | 0.937 |
| **pooled** | 1368 | **0.673** | **0.789** |

**Pitcher** (pool 6888, 1675 stratified rows / 659 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 379 | 0.602 | 0.770 |
| Draft+1 | 505 | 0.605 | 0.709 |
| Draft+2 | 394 | 0.654 | 0.834 |
| Draft+3 | 262 | 0.678 | 0.803 |
| Draft+4 | 135 | 0.797 | 0.809 |
| **pooled** | 1675 | **0.651** | **0.787** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 69 | 0.686 | 0.926 | 0.203 |
| MI | 105 | 0.788 | 0.948 | 0.238 |
| CI | 116 | 0.646 | 0.934 | 0.405 |
| OF | 228 | 0.663 | 0.888 | 0.408 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 376 | 0.632 | 0.825 | 0.237 |
| RP | 283 | 0.731 | 0.815 | 0.141 |

## Tier 8 effect

Raw comp output as prior, observed-outcome likelihood fitted at ``as_of_year``, applied to the same holdout with rate stats from today's data. Tier 8's hard floor (≥500 PA / 200 IP, ≥2 WAR → P(MLBer)=1) drives most of the lift; soft Bayesian update is gated to ≥400 PA / 50 IP.

| metric | hitter raw | hitter Tier 8 | pitcher raw | pitcher Tier 8 |
|---|---|---|---|---|
| P(MLBer) AUC | 0.700 | **0.984** | 0.688 | **0.992** |
| P(Star) AUC | 0.911 | **0.954** | 0.814 | **0.914** |
| Tier 8 fired | — | 513/518 | — | 658/659 |

## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Tier 8 Brier is mechanically higher than raw because Tier 8 produces extreme values (1.0 for floor cases). AUC is the preferred ranking metric.