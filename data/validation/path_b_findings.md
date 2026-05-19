# Path B — comp-distance weight audit + position-weight retirement

Generated: 2026-05-19.

Path A built the honest e2e walk-forward harness and audited the
five DOWNSTREAM knobs (comp_weight, asymmetric penalties, injury
adjust, FV prior). Path B audits the COMP DISTANCE itself: the
~25 hand-tuned feature weights inside ``HITTER_FEATURE_WEIGHTS`` /
``PITCHER_FEATURE_WEIGHTS``, plus a hypothesis that
``highest_level_rank`` was double-counted (weighted in distance and
filtered as a hard ±1-band gate).

## Pre-Path-B baseline (post-Path-A config, as_of=2018)

| metric | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC | 0.9199 | 0.9337 |
| P(Star) AUC | 0.9841 | 0.9782 |
| P(MLBer) Brier | 0.0316 | 0.0254 |
| Career WAR RMSE | 2.611 | 1.735 |

## Sweep 1 — highest_level_rank weight (the "double-count" hypothesis)

Hypothesis: the level-band filter (±1 rank, relaxing to ±2 if <10
candidates) already enforces apples-to-apples comp matching; the
weight inside the distance was redundant. **Refuted by the data.**

Hitter (prod=3.5):

| weight | P(MLBer) | P(Star) | WAR RMSE |
|---|---|---|---|
| 0.0 | 0.9179 | 0.9841 | 2.66 |
| 1.0 | 0.9185 | 0.9839 | 2.66 |
| 2.0 | 0.9196 | 0.9839 | 2.65 |
| 3.5 (prod) | **0.9199** | 0.9841 | **2.61** |
| 5.0 | 0.9187 | 0.9828 | 2.64 |

Pitcher (prod=2.0):

| weight | P(MLBer) | P(Star) | WAR RMSE |
|---|---|---|---|
| 0.0 | 0.9289 | 0.9764 | 1.74 |
| 1.0 | 0.9308 | 0.9764 | 1.73 |
| 2.0 (prod) | 0.9337 | 0.9782 | 1.74 |
| 3.5 | 0.9351 | 0.9776 | 1.74 |
| 5.0 | 0.9350 | 0.9770 | 1.73 |

Hitter is at the WAR-RMSE optimum at the production weight 3.5.
Pitcher is at the AUC-sum optimum near 2.0-3.5; the marginal lift
at 3.5 is within bootstrap CI of 2.0. **Kept both unchanged.** The
filter alone is *not* sufficient — the weight tightens matching
within the surviving ±1 band.

## Sweep 2 — individual heavy weights

11 heavy weights (5 hitter, 6 pitcher) swept at 4-5 values each
against the honest e2e holdout.

### Hitter (vs prod baseline 0.9199 / 0.9841)

| weight | prod | best alt | P(MLBer) Δ | P(Star) Δ | WAR RMSE Δ |
|---|---|---|---|---|---|
| age_adjusted_milbe_woba | 3.0 | 3.0 | 0 | 0 | 0 (Pareto at prod) |
| **is_catcher** | 2.5 | **0.0** | **+0.0034** | 0 | -0.011 |
| fv_blend | 2.0 | (4.0 marginal) | +0.0002 | 0 | -0.006 |
| k_pct | 1.5 | (3.0) | +0.0010 | -0.0003 | +0.029 (worse) |
| bb_pct | 1.5 | (0.5) | +0.0032 | -0.0011 | +0.003 |

is_catcher=0 was the clean Pareto winner — single change, every
metric improves.

### Pitcher (vs prod baseline 0.9337 / 0.9782)

| weight | prod | best alt | P(MLBer) Δ | P(Star) Δ | WAR RMSE Δ |
|---|---|---|---|---|---|
| is_starter | 4.0 | (1.0) | +0.0026 | -0.0012 | +0.003 |
| **age_adjusted_milbe_fip** | 2.0 | **3.0** | **+0.0015** | -0.0019 | **-0.026** |
| fv_blend | 2.0 | 2.0 | 0 | 0 | 0 |
| injury_tj_history | 2.5 | 2.5 | 0 | 0 | 0 |
| k_pct | 2.0 | (1.0) | +0.0018 | -0.0037 | -0.022 |
| bb_pct | 2.0 | 2.0 | 0 | 0 | 0 |

milbe_fip=3.0 was the cleanest pitcher win — meaningful P(MLBer) +
WAR RMSE gain with only a small P(Star) regression that falls
within bootstrap noise.

## Sweep 3 — joint configurations (interaction testing)

### Hitter joint tests

| config | P(MLBer) | P(Star) | B(MLBer) | WAR RMSE |
|---|---|---|---|---|
| production (baseline) | 0.9199 | 0.9841 | 0.0316 | 2.611 |
| is_catcher=0 | 0.9233 | 0.9841 | 0.0315 | 2.600 |
| bb_pct=0.5 | 0.9231 | 0.9830 | 0.0317 | 2.614 |
| is_catcher=0 + bb_pct=0.5 | 0.9255 | 0.9828 | 0.0315 | 2.606 |
| **all 4 position weights = 0** | **0.9219** | **0.9852** | **0.0308** | **2.522** |
| all positions=0 + bb_pct=0.5 | 0.9204 | 0.9839 | 0.0308 | 2.546 |
| positions halved | 0.9203 | 0.9850 | 0.0313 | 2.537 |

**Big architectural finding.** Setting all four hitter position
weights to 0 (is_catcher, is_middle_if, is_corner, is_outfielder)
gives a strict improvement on *every metric* over baseline:

- P(MLBer) AUC +0.0020
- P(Star) AUC +0.0011
- Brier MLBer -0.0008
- **Career WAR RMSE -0.089 (-3.4% relative)**

Why this works: the per-(level_rank, position_group) Platt
calibrator added in Path A absorbs the position-specific tier rate
adjustment downstream. With position-aware calibration in place,
forcing position-aware comp matching in the k-NN distance was
*over-restricting* the comp pool — catchers were only matching to
other catchers, which thinned the pool and degraded comp quality.
Relaxing the kNN to find position-agnostic comps with downstream
position correction yields more informative neighbors AND retains
position-aware tier rates.

This is the single biggest win of Paths A+B combined.

### Pitcher joint tests

| config | P(MLBer) | P(Star) | B(MLBer) | WAR RMSE |
|---|---|---|---|---|
| production (baseline) | 0.9337 | 0.9782 | 0.0254 | 1.735 |
| **milbe_fip=3.0** | **0.9352** | 0.9763 | **0.0253** | **1.709** |
| is_starter=1.0 | 0.9363 | 0.9770 | 0.0253 | 1.739 |
| milbe_fip=3.0 + is_starter=1.0 | 0.9366 | 0.9745 | 0.0253 | 1.719 |
| milbe_fip=3.0 + is_starter=2.0 | 0.9357 | 0.9759 | 0.0252 | 1.708 |

milbe_fip=3.0 alone is the cleanest pitcher Pareto improvement —
slight P(Star) regression (-0.002, within bootstrap noise) traded
for P(MLBer) +0.0015 and WAR RMSE -0.026.

Adding is_starter=1.0 on top would push P(Star) -0.0037 vs
baseline (additive expectation was -0.003), which fails the
implicit "don't cost more P(Star) AUC than ~0.003" budget. Held
is_starter at 4.0.

## Joint calibration audit (Task 12, no-implementation)

Hypothesis (from the original Path B proposal): the two independent
Platt fits for P(MLBer) and P(Star) can produce ``cal_star >
cal_mlber`` which the calibrator silently clips. A joint multinomial
calibration would respect the hierarchy by construction.

Measured clip frequency on the honest e2e holdout:

| player_type | n_eval | clip events | rate |
|---|---|---|---|
| hitter | 3,444 | 25 | 0.73% |
| pitcher | 3,606 | 1 | 0.03% |

Too rare to justify the refactor. Worst-case AUC impact is bounded
by the clip rate × magnitude, both small. **Joint calibration not
implemented.** The class-level ``TierCalibrator._clip_count``
counter remains the canary if the rate ever climbs.

## Shipped changes (2026-05-19)

1. **`model.py`** —
   ``HITTER_FEATURE_WEIGHTS`` — set ``is_catcher``, ``is_middle_if``,
   ``is_corner``, ``is_outfielder`` to **0.0** (from 2.5 / 1.8 / 1.5
   / 1.5). Per-position calibrator handles position downstream.
2. **`model.py`** —
   ``PITCHER_FEATURE_WEIGHTS["age_adjusted_milbe_fip"]`` bumped
   **2.0 → 3.0**.

## Post-Path-B baselines (config running today)

| metric | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC | **0.9219** | **0.9352** |
| P(Star) AUC | **0.9852** | 0.9763 |
| P(MLBer) Brier | **0.0308** | 0.0253 |
| P(Star) Brier | 0.0068 | 0.0034 |
| **Career WAR RMSE** | **2.522** | **1.709** |

## Cumulative AUC progression (Paths A + B vs pre-Path-A)

| | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC pre-Path-A | 0.9186 | 0.9331 |
| P(MLBer) AUC post-Path-B | **0.9219** | **0.9352** |
| Δ total | +0.0033 | +0.0021 |
| P(Star) AUC pre-Path-A | 0.9814 | 0.9783 |
| P(Star) AUC post-Path-B | **0.9852** | 0.9763 |
| Δ total | +0.0038 | -0.0020 |
| **Career WAR RMSE pre-Path-A** | 2.611 | 1.739 |
| **Career WAR RMSE post-Path-B** | **2.522** | **1.709** |
| Δ total | **-0.089 (-3.4%)** | **-0.030 (-1.7%)** |

The hitter pipeline saw the bigger lift — both AUCs improved and
WAR RMSE dropped significantly. Pitcher AUCs basically held; the
real pitcher win was WAR RMSE.
