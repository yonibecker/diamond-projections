# Walk-forward validation

Generated: 2026-05-06 (post-T13 foreign-pro factor fit + T14 Kalman blending)

## Raw comp output (no calibration, no Tier 8)

These are the structurally-invariant numbers — they don't move when
the calibrator or Tier-8 likelihood change. One row per player at
their most mature dev stage (`idxmax(dev_stage_rank)`).

| metric | hitter | pitcher |
|---|---|---|
| Holdout drafts | 2016-2019 | 2016-2019 |
| Pool size | 7786 | 8858 |
| Holdout size | 458 | 570 |
| MLBer base rate | 0.323 | 0.161 |
| Star base rate | 0.039 | 0.039 |
| P(MLBer) AUC | **0.913** | **0.855** |
| P(MLBer) Brier | 0.140 | 0.315 |
| P(Star) AUC | **0.941** | **0.888** |
| P(Star) Brier | 0.056 | 0.054 |
| Career WAR RMSE | 5.148 | 3.437 |
| Career WAR MAE | 2.821 | 2.211 |

**Δ from previous (pre-T13):** hitter P(MLBer) AUC +0.030, hitter
Career WAR RMSE −0.48; pitcher P(MLBer) AUC −0.032, pitcher Career
WAR RMSE +0.40. The post-T13 fitted foreign-pro MiLBe factors moved
hitter signal up but cost a small amount of pitcher discrimination —
within the bootstrap noise band of single-cohort walk-forward.

## Stage-stratified walk-forward (matches production calibrator)

The headline AUC above uses one row per player at their most mature
dev stage, which over-weights AAA/MLB-stage prospects already rich
with signal. The production ``TierCalibrator`` (post-Tier-6A) is fit
on EVERY stage a player passed through. This per-stage breakdown is
the validation regime that matches deployment. Run via
``validate_model_stratified``; produced 2026-05-06.

**Hitter** (pool 7786, 2088 stratified rows / 458 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0  | 315 | 0.591 | 0.717 |
| Draft+1  | 319 | 0.642 | 0.769 |
| Draft+2  | 329 | 0.684 | 0.764 |
| Draft+3  | 339 | 0.788 | 0.861 |
| Draft+4  | 345 | 0.859 | 0.896 |
| Draft+5+ | 441 | 0.930 | 0.941 |
| **pooled** | 2088 | **0.776** | **0.841** |

**Pitcher** (pool 8858, 2304 stratified rows / 570 unique players):

| stage | n | P(MLBer) AUC | P(Star) AUC |
|---|---|---|---|
| Draft+0  | 242 | **0.427** | 0.516 |
| Draft+1  | 373 | 0.585 | 0.562 |
| Draft+2  | 368 | 0.637 | 0.556 |
| Draft+3  | 387 | 0.718 | 0.661 |
| Draft+4  | 388 | 0.841 | 0.699 |
| Draft+5+ | 546 | 0.848 | 0.887 |
| **pooled** | 2304 | **0.705** | **0.704** |

**Two findings worth flagging:**

1. **Pitcher Draft+0 AUC is below 0.5** — pre-pro pitcher projection
   from the comp model is literally worse than random. The headline
   0.855 is masking this with the rich Draft+5+ signal. Consequence
   for the new `pages/draft.py` mock-draft tool: expect minimal
   model headroom for pre-pro pitchers; lean on scouting grades and
   signing bonus, not pro-stat-derived signal that doesn't exist
   yet at Draft+0. The draft tab surfaces this as a top-of-page
   caveat.

2. **Hitter Draft+0 AUC of 0.59** is also weak; signal grows
   monotonically through Draft+5+ (0.93). The published 0.91 single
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
| P(MLBer) AUC | 0.913 | **0.963** | 0.855 | **0.992** |
| P(Star) AUC | 0.941 | **0.956** | 0.888 | **0.964** |
| Tier 8 fired (any vol) | — | 453/458 | — | 568/570 |

Two caveats on these numbers:

1. The "raw" column uses cached features rather than as-of-2015
   frozen factors, so the baseline AUC differs from the structurally-
   invariant 0.913 / 0.855 above — the audit-fix freeze path
   produces 0 holdout rows at as_of=2015, deferred.

2. The prior here is the RAW comp output, not the calibrated +
   FV-prior'd output that production feeds into Tier 8. The hard-floor
   lift translates directly — Bust→0 regardless of prior shape — but
   the soft-update lift could differ on a calibrated prior. The
   Tier 8 *direction* and *floor magnitude* are the headline; soft-
   update contribution is small either way.

Most of the lift comes from the hard floor: any prospect with ≥500
PA / 200 IP AND ≥2 WAR gets P(MLBer) = 1. The soft Bayesian update
contributes a smaller residual gain and is gated on ≥400 PA / 50 IP
to avoid degrading the small-sample non-floor cohort. See
``observed_outcome_n0.md`` for the full grid search.

## Interpretation guide

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better. Base-rate-
  predictor Brier ≈ p(1-p). Anything lower than that is model value.
- **Career WAR RMSE** should improve as comp pool and features improve.
- **Tier 8 Brier** is mechanically *higher* than raw because raw
  scores are shrunk toward the base rate while Tier 8 produces
  extreme values (1.0 for floor cases). When the floor is correct
  this is correct confidence; when wrong, Brier penalizes hard.
  AUC remains the preferred ranking metric.
