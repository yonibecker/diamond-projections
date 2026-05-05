# Walk-forward validation

Generated: 2026-05-05

## Raw comp output (no calibration, no Tier 8)

These are the structurally-invariant numbers — they don't move when
the calibrator or Tier-8 likelihood change. One row per player at
their most mature dev stage (`idxmax(dev_stage_rank)`).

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

## Stage-stratified walk-forward (matches production calibrator)

The headline AUC above uses one row per player at their most mature
dev stage, which over-weights AAA/MLB-stage prospects already rich
with signal. The production ``TierCalibrator`` (post-Tier-6A) is fit
on EVERY stage a player passed through. This per-stage breakdown is
the validation regime that matches deployment. Run via
``validate_model_stratified``; produced 2026-05-05.

**Hitter** (pool 7785, 2088 stratified rows / 458 unique players):

| stage | n | MLBer rate | P(MLBer) AUC | P(Star) AUC | Brier |
|---|---|---|---|---|---|
| Draft+0  | 315 | 0.33 | 0.588 | 0.628 | 0.254 |
| Draft+1  | 319 | 0.32 | 0.629 | 0.767 | 0.232 |
| Draft+2  | 329 | 0.34 | 0.670 | 0.750 | 0.220 |
| Draft+3  | 339 | 0.33 | 0.793 | 0.862 | 0.194 |
| Draft+4  | 345 | 0.34 | 0.858 | 0.900 | 0.170 |
| Draft+5+ | 441 | 0.31 | 0.932 | 0.940 | 0.132 |
| **pooled** | 2088 | 0.33 | **0.775** | **0.828** | — |

**Pitcher** (pool 8857, 2304 stratified rows / 570 unique players):

| stage | n | MLBer rate | P(MLBer) AUC | P(Star) AUC | Brier |
|---|---|---|---|---|---|
| Draft+0  | 242 | 0.13 | 0.468 | 0.479 | 0.245 |
| Draft+1  | 373 | 0.19 | 0.538 | 0.503 | 0.272 |
| Draft+2  | 368 | 0.19 | 0.622 | 0.527 | 0.266 |
| Draft+3  | 387 | 0.19 | 0.714 | 0.646 | 0.251 |
| Draft+4  | 388 | 0.18 | 0.841 | 0.705 | 0.278 |
| Draft+5+ | 546 | 0.17 | 0.847 | 0.890 | 0.325 |
| **pooled** | 2304 | 0.18 | **0.700** | **0.694** | — |

Two findings worth flagging:

1. **Pitcher Draft+0 AUC is below 0.5** — pre-pro pitcher projection
   from the comp model is literally worse than random. The headline
   0.887 was masking this with the rich Draft+5+ signal. Consequence
   for any future amateur draft / Draft+0 features (e.g. mock-draft
   tooling): expect minimal model headroom; lean on scouting grades
   and signing bonus, not pro-stat-derived signal that doesn't exist
   yet at Draft+0.

2. **Hitter Draft+0 AUC of 0.59** is also weak; signal grows
   monotonically through Draft+5+ (0.93). The published 0.88 single
   number is largely the Draft+5+ contribution.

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
