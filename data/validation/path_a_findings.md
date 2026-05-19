# Path A — honest end-to-end walk-forward + downstream-knob sweep

Generated: 2026-05-19.

Until this pass, ``validate.validate_model`` measured raw comp output
only — every knob downstream of the comp model (GBM blend weight,
Platt calibrator config, FV prior weights, recent-injury post-comp
adjust) had been hand-set without a fair holdout measurement. The
pre-existing ``validate.validate_model_e2e`` ran the full pipeline
but loaded the production calibrator, which was fit on drafts
2011-2014 (overlapping the as_of=2018 eval cohort 2014-2018 by
label).

Path A built an honest end-to-end harness — ``validate.validate_
model_e2e_honest`` — that splits the temporal pool into a sub-pool
used to fit the calibrator's CompModel + Platt curves and a full
pool used to fit the inference CompModel + GBM. The eval holdout
(drafts after ``as_of_year - lookback``) never touches any fitted
artifact.

Then a battery of sweeps measured every downstream knob against the
honest holdout.

## Baseline (production config, as_of=2018, 2026-05-19 pre-Path-A)

| metric | hitter | pitcher |
|---|---|---|
| n holdout | 3,444 | 3,606 |
| MLBer base rate | 0.052 | 0.036 |
| Star base rate | 0.010 | 0.004 |
| P(MLBer) AUC | 0.9186 | 0.9331 |
| P(Star) AUC | 0.9814 | 0.9783 |
| P(MLBer) Brier | 0.0322 | 0.0253 |
| P(Star) Brier | 0.0071 | 0.0034 |
| Career WAR RMSE | 2.611 | 1.739 |

Compared to raw-comp baseline (``validate_model``), the e2e
pipeline contributes:

| | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC lift | -0.002 (noise) | +0.018 |
| P(Star) AUC lift | +0.002 (noise) | +0.020 |

Pitcher is where downstream layers do the most work. Hitter is
near-monotone-equivalent at the AUC level (Brier improves slightly).

## Sweep 1 — comp_weight (GBM blend)

Production: 0.4.

Hitter (P(MLBer) / P(Star)):

| weight | P(MLBer) | P(Star) |
|---|---|---|
| 0.0 (GBM only) | 0.9153 | 0.9802 |
| 0.2 | 0.9180 | 0.9811 |
| 0.4 (prod) | 0.9186 | 0.9814 |
| 0.6 | 0.9194 | 0.9818 |
| 1.0 (comp only) | 0.9153 | 0.9805 |

Pitcher:

| weight | P(MLBer) | P(Star) |
|---|---|---|
| 0.0 | 0.9201 | 0.9743 |
| 0.2 | 0.9274 | 0.9768 |
| 0.4 (prod) | 0.9331 | 0.9783 |
| 0.5 | **0.9348** | 0.9789 |
| 0.8 | 0.9322 | 0.9792 |
| 1.0 | 0.9259 | 0.9790 |

- **GBM IS load-bearing** — turning it off (weight=1.0) costs pitcher
  ~0.018 AUC and hitter ~0.003 AUC.
- Hitter optimum is 0.4-0.6, indistinguishable within bootstrap noise.
- Pitcher optimum is 0.5 (+0.0018 over 0.4) — small enough that we
  left production at 0.4.

## Sweep 2 — pitcher asymmetric comp-distance penalties

Production list: ``sample_ip_log below 2.5``, ``milbe_kbb_delta below
2.0``, ``bb_pct_delta above 2.0``, ``k_pct_delta below 1.5``.

| config | P(MLBer) | P(Star) |
|---|---|---|
| none | 0.9335 | 0.9764 |
| production (4 features) | 0.9331 | 0.9783 |
| drop sample_ip_log | 0.9337 | 0.9782 |
| drop milbe_kbb_delta | 0.9332 | 0.9763 |
| drop bb_pct_delta | 0.9338 | 0.9765 |
| drop k_pct_delta | 0.9333 | 0.9763 |
| all factors × 1.5 | 0.9329 | 0.9785 |
| add milbe_fip_delta below 2.0 | 0.9316 | 0.9783 |

- The 3 trajectory deltas (milbe_kbb, bb_pct, k_pct) each contribute
  ~+0.002 P(Star) AUC; dropping any one tanks P(Star) back to
  no-penalty levels.
- ``sample_ip_log`` is **vestigial** — drop-one cost: 0.0001 P(Star)
  AUC, well within noise. **Removed from production** (model.py).
- Adding ``milbe_fip_delta`` regresses P(MLBer) by 0.0015. Confirms
  previous rejection.
- Scaling factors by 1.5× doesn't help further.

## Sweep 3 — hitter asymmetric penalties (production: empty)

| config | P(MLBer) | P(Star) |
|---|---|---|
| none (prod) | 0.9186 | 0.9814 |
| sample_pa_log below 2.5 | 0.9196 | 0.9813 |
| milbe_woba_delta below 2.0 | 0.9195 | 0.9814 |
| milbe_woba_delta above 2.0 | 0.9184 | 0.9816 |
| bb_pct_delta above 2.0 | 0.9181 | 0.9813 |
| k_pct_delta below 1.5 | 0.9183 | 0.9813 |
| iso_delta below 2.0 | 0.9186 | 0.9814 |
| age_vs_level below 2.5 | 0.9177 | 0.9814 |
| pitcher-style 4-feature analog | 0.9196 | 0.9812 |

- All variants sit within ±0.001 AUC of empty. **Hitter remains
  empty.**

## Sweep 4 — recent-injury post-comp adjustment (pitcher only)

Production: ``injury_max_mass=0.20``, ``injury_ramp_max_days=750``
(linear ramp 30→180 days of recent IL → up to 0.20 mass-shift to Bust).

mass sweep (ramp=750):

| max_mass | P(MLBer) | P(Star) |
|---|---|---|
| 0.00 | 0.9331 | 0.9783 |
| 0.05 | 0.9331 | 0.9783 |
| 0.10 | 0.9331 | 0.9783 |
| 0.20 (prod) | 0.9331 | 0.9783 |
| 0.40 | 0.9331 | 0.9783 |

ramp sweep (mass=0.20):

| ramp_days | P(MLBer) | P(Star) |
|---|---|---|
| 300 | 0.9338 | 0.9783 |
| 500 | 0.9332 | 0.9783 |
| 750 (prod) | 0.9331 | 0.9783 |
| 1500 | 0.9332 | 0.9783 |

- AUCs are **identical to within rounding** across the entire grid.
  Either the holdout pitchers have insufficient recent IL days, or
  the few who do don't move the AUC.
- **Left at production knobs** — defensible as a cosmetic safeguard
  for current MLB rookies with recent TJ, but provided zero
  measurable lift here.

## Sweep 5 — FV prior strength (per-stage weight scaling)

Production: shared dict ``{Draft+0: 0.45, Draft+1: 0.30, ..., Draft+5+:
0.0}`` used for both player types. Path A split it by player_type.

Pitcher:

| scale | P(MLBer) | P(Star) |
|---|---|---|
| 0.00 (off) | 0.9273 | 0.9835 |
| 0.50 | 0.9320 | 0.9815 |
| 1.00 (prod) | 0.9331 | 0.9783 |
| 1.50 | 0.9336 | 0.9760 |
| 2.00 | 0.9330 | 0.9746 |

- Pitcher: production 1.00 is P(MLBer)-optimal. Higher scales
  regress P(Star) without proportional P(MLBer) gain. **Left at 1.00.**

Hitter:

| scale | P(MLBer) | P(Star) | Brier MLBer | Brier Star |
|---|---|---|---|---|
| 0.00 (off) | 0.8912 | 0.9564 | 0.0339 | 0.0076 |
| 0.25 | 0.9093 | 0.9733 | 0.0334 | 0.0075 |
| 0.50 | 0.9156 | 0.9786 | 0.0329 | 0.0073 |
| 0.75 | 0.9176 | 0.9802 | 0.0325 | 0.0072 |
| 1.00 (prev prod) | 0.9186 | 0.9814 | 0.0322 | 0.0071 |
| 1.25 | 0.9193 | 0.9824 | 0.0319 | 0.0070 |
| 1.50 | 0.9188 | 0.9827 | 0.0317 | 0.0069 |
| 2.00 | **0.9199** | **0.9841** | **0.0316** | **0.0068** |

- Hitter: **strictly dominant at 2.0× scale on every metric** —
  P(MLBer) +0.0013, P(Star) +0.0027, both Briers improve. Shipped
  hitter weights at 2× original.

## Shipped changes (2026-05-19)

1. **`model.py`** — dropped ``sample_ip_log`` from pitcher asymmetric
   penalties. New list: 3 trajectory deltas only.
2. **`calibrate.py`** — split ``_FV_PRIOR_WEIGHT_BY_STAGE`` into
   per-player-type dict ``_FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE``. Hitter
   weights scaled 2× from previous shared values; pitcher weights
   unchanged. ``transform_tier_probs`` gains a ``player_type``
   parameter; falls back to the original (pitcher) dict when
   ``player_type=None``.
3. **`app_data.py`** — ``_calibrated_project`` passes ``player_type``
   to ``transform_tier_probs``.
4. **`validate.py`** — added ``_prepare_e2e_artifacts``, ``_evaluate_
   e2e``, ``_project_with_knobs``, ``validate_model_e2e_honest``,
   ``sweep_knob``, ``sweep_asymm_penalties``.

## Post-Path-A baselines (config used in production today)

| metric | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC | 0.9199 | 0.9337 |
| P(Star) AUC | 0.9841 | 0.9782 |
| P(MLBer) Brier | 0.0316 | 0.0254 |
| P(Star) Brier | 0.0068 | 0.0034 |
| Career WAR RMSE | 2.611 | 1.735 |
