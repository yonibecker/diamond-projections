# Walk-forward validation

Generated: 2026-05-05

## Raw comp output (no calibration, no Tier 8)

These are the structurally-invariant numbers — they don't move when
the calibrator or Tier-8 likelihood change.

| metric | hitter | pitcher |
|---|---|---|
| Holdout drafts | 2016-2019 | 2016-2019 |
| Pool size | 7785 | 8857 |
| Holdout size | 458 | 570 |
| MLBer base rate | 0.323 | 0.161 |
| Star base rate | 0.039 | 0.039 |
| P(MLBer) AUC | 0.883 | 0.887 |
| P(MLBer) Brier | 0.175 | 0.256 |
| P(Star) AUC | 0.934 | 0.903 |
| P(Star) Brier | 0.068 | 0.049 |
| Career WAR RMSE | 5.628 | 3.042 |
| Career WAR MAE | 3.387 | 1.805 |

## Tier 8 effect (raw comp + observed-outcome adjustment)

The Tier-8 update is applied AFTER the calibrator + FV prior in
production, but the same shape is exposed by ``validate_tier8_effect``:
take the raw comp output as the prior, fit the per-tier likelihood at
``as_of_year=2015``, and compare AUC raw vs raw+Tier-8 on the same
2016-2019 holdout. The likelihood model uses observed MLB rate stats
through today; the comp model and likelihood see no data after 2015.

| metric | hitter raw | hitter Tier 8 | pitcher raw | pitcher Tier 8 |
|---|---|---|---|---|
| P(MLBer) AUC | 0.915 | **0.965** | 0.853 | **0.992** |
| Tier 8 fired (any vol) | — | 453/458 | — | 568/570 |
| n_floor (P=1 cases) | — | 138 | — | 97 |

(Two caveats on these numbers. First: this "raw" column uses cached
features rather than as-of-2015 frozen factors, so the baseline AUC
differs from the structurally-invariant 0.883 / 0.887 above — the
audit-fix freeze path produces 0 holdout rows at as_of=2015, deferred.
Second: the prior here is the RAW comp output, not the calibrated +
FV-prior'd output that production feeds into Tier 8. The hard-floor
lift translates directly — Bust→0 regardless of prior shape — but
the soft-update lift could differ on a calibrated prior. The Tier 8
*direction* and *floor magnitude* are the headline; soft-update
contribution is small either way.)

Most of the lift comes from the hard floor: any prospect with ≥500
PA / 200 IP AND ≥2 WAR gets P(MLBer) = 1. The soft Bayesian update
contributes a smaller residual gain and is gated on ≥400 PA / 50 IP
to avoid degrading the small-sample non-floor cohort. See
``observed_outcome_n0.md`` for the full grid search.

### Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
  Base-rate-predictor Brier ≈ p(1-p). Anything lower than that is model value.
- **Career WAR RMSE** should improve as comp pool and features improve.
- **Tier 8 Brier** is mechanically *higher* than raw because raw
  scores are shrunk toward the base rate while Tier 8 produces
  extreme values (1.0 for floor cases). When the floor is correct
  this is correct confidence; when wrong, Brier penalizes hard.
  AUC remains the preferred ranking metric.
