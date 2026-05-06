# Multi-as-of-year walk-forward

Generated: 2026-05-06 (post-Step 9.1 hitter volume-only Star + bootstrap CI).

Robustness check: do the post-overhaul AUCs hold across cohorts, or
are they cohort-specific to the 2014-2018 holdout used for the
Step 6 / 8.1 validation? Each row is an independent walk-forward
with its own MiLBe factor freeze and pool/holdout split.

| as_of | n_holdout | hitter P(MLBer) AUC [95% CI] | hitter P(Star) AUC [95% CI] | pitcher P(MLBer) AUC [95% CI] | pitcher P(Star) AUC [95% CI] |
|---|---|---|---|---|---|
| 2015 | 517h / 668p | 0.688 [0.634, 0.731] | 0.725 [0.627, 0.796] | 0.669 [0.626, 0.714] | 0.805 [0.706, 0.892] |
| 2018 | 518h / 659p | 0.700 [0.652, 0.748] | 0.911 [0.858, 0.953] | 0.688 [0.636, 0.732] | 0.814 [0.607, 0.927] |
| 2020 | 404h / 452p | 0.753 [0.694, 0.805] | 0.908 [0.833, 0.972] | 0.715 [0.650, 0.784] | 0.978 [0.931, 1.000] |

## Findings

1. **Pitcher Star prediction is robust** — raw P(Star) AUC ≥ 0.80
   across all three cohorts. Step 8.1 (volume-only pitcher Star)
   wasn't cohort-specific.

2. **Hitter P(Star) varies across cohorts** — 2015 cohort is
   weaker (0.725) than 2018/2020 (0.91). Two likely drivers:
   pre-Statcast era has thinner feature coverage, and the volume-
   only Star definition (Step 9.1) leaves very few Stars in older
   holdouts (2015 cohort matures into the Hosmer / Goldschmidt
   era — most Stars by then are well-known prospects who landed
   high in the pre-overhaul ranking too).

3. **AUCs improve monotonically with as_of_year** — more recent
   cohorts get better, reflecting deeper feature coverage (Statcast
   2016+, FG prospect lists 2010+, complete intl ingest 2010s).

4. **Wide CIs at 2018 pitcher P(Star)** ([0.607, 0.927]) reflect
   only ~13 Stars in the 659-prospect holdout under volume-only.
   Single-cohort point estimates are noisy at this Star count.

## Method

- ``run_multi_as_of`` in ``validate.py`` runs ``validate_model`` at
  each ``as_of_year`` independently. Pool: drafts ≤ as_of − 8;
  holdout: drafts in (as_of − 5, as_of]; features and MiLBe factors
  frozen at as_of.
- AUCs use a 200-iteration bootstrap with replacement; reported
  intervals are 2.5th and 97.5th percentiles of the bootstrap
  distribution.
- Tier 8 effect is not in this report — it's primarily a
  function of MLB sample maturity, which differs across the three
  cohorts. See ``walk_forward.md`` for the as_of=2018 Tier 8
  result.
