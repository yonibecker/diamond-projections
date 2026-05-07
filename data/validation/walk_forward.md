# Walk-forward validation

Generated: 2026-05-07

Honest Design A walk-forward — pool members matured by ``as_of_year``, holdout drafts in (as_of − lookback, as_of], all features and MiLBe factors frozen at ``as_of_year``. No future leakage from the holdout cohort or post-cutoff seasons into the pool.

## Headline (idxmax-per-player)

One row per holdout player at their most mature dev stage.

| metric | hitter | pitcher |
|---|---|---|
| as_of_year | 2018 | 2018 |
| Holdout drafts | 2014-2018 | 2014-2018 |
| Pool size | 6245 | 6635 |
| Holdout size | 518 | 659 |
| MLBer base rate | 0.346 | 0.196 |
| Star base rate | 0.064 | 0.020 |
| P(MLBer) AUC [95% CI] | 0.708  [0.662, 0.759] | 0.686  [0.631, 0.734] |
| P(MLBer) Brier | 0.213 | 0.243 |
| P(Star) AUC [95% CI] | 0.913  [0.862, 0.952] | 0.819  [0.611, 0.934] |
| P(Star) Brier | 0.059 | 0.032 |
| Career WAR RMSE | 6.709 | 3.682 |
| Career WAR MAE | 4.928 | 2.737 |

## Stage-stratified (matches production calibrator)

Production ``TierCalibrator`` is fit on every stage a historical player passed through. The headline above uses one row per player at their most mature stage, which over-weights AAA/MLB-stage prospects. Per-stage AUC shows the model's actual difficulty curve.

**Hitter** (pool 6245, 1368 stratified rows / 518 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 406 | 0.560 | 0.498 |
| Draft+1 | 398 | 0.661 | 0.724 |
| Draft+2 | 299 | 0.698 | 0.893 |
| Draft+3 | 181 | 0.754 | 0.959 |
| Draft+4 | 84 | 0.915 | 0.912 |
| **pooled** | 1368 | **0.677** | **0.790** |

**Pitcher** (pool 6635, 1675 stratified rows / 659 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0 | 379 | 0.610 | 0.789 |
| Draft+1 | 505 | 0.618 | 0.671 |
| Draft+2 | 394 | 0.656 | 0.831 |
| Draft+3 | 262 | 0.678 | 0.800 |
| Draft+4 | 135 | 0.782 | 0.816 |
| **pooled** | 1675 | **0.655** | **0.781** |


## Position-stratified

P(MLBer) and P(Star) AUC broken down by position group. Hitters split C / MI / CI / OF; pitchers split SP / RP. Buckets with fewer than 20 holdout rows are dropped to avoid noise. Useful for catching cases where one position (e.g., catcher Star prediction) lags the headline AUC.

**Hitter**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| C | 69 | 0.682 | 0.912 | 0.203 |
| MI | 105 | 0.774 | 0.955 | 0.238 |
| CI | 116 | 0.665 | 0.947 | 0.405 |
| OF | 228 | 0.677 | 0.888 | 0.408 |

**Pitcher**:

| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |
|---|---|---|---|---|
| SP | 376 | 0.634 | 0.831 | 0.237 |
| RP | 283 | 0.722 | 0.821 | 0.141 |

## Tier 8 effect

Raw comp output as prior, observed-outcome likelihood fitted at ``as_of_year``, applied to the same holdout with rate stats from today's data. Tier 8's hard floor (≥500 PA / 200 IP, ≥2 WAR → P(MLBer)=1) drives most of the lift; soft Bayesian update is gated to ≥400 PA / 50 IP.

| metric | hitter raw | hitter Tier 8 | pitcher raw | pitcher Tier 8 |
|---|---|---|---|---|
| P(MLBer) AUC | 0.708 | **0.985** | 0.686 | **0.992** |
| P(Star) AUC | 0.913 | **0.954** | 0.819 | **0.914** |
| Tier 8 fired | — | 513/518 | — | 658/659 |

## Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
- **Career WAR RMSE** should improve as comp pool and features improve.
- Tier 8 Brier is mechanically higher than raw because Tier 8 produces extreme values (1.0 for floor cases). AUC is the preferred ranking metric.