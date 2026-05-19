"""Probability calibration for the comp-based projection model.

We fit an isotonic regression from raw model probabilities to observed
outcomes on a held-out set of drafts, then apply that calibration map at
inference time so a card saying "30% Elite" empirically means ~30%.

Two calibrators per player type:
  - P(MLBer)   — maps 1 − P(Bust) → observed is_mlber rate
  - P(Star)    — maps P(All-Star) + P(Elite) → observed is_star rate

Per-tier calibration would be nicer but needs more data; this is a
pragmatic two-target scaling that covers the card headline.

The calibrator also blends in a **scouting-grade prior** when a prospect
carries a FanGraphs FV grade. The historical comp pool predates FG's
prospect-board ingestion so we cannot fit a learned FV-conditioned
calibrator (the 2010-2014 holdout has 0 FV rows). Instead we hard-code
FV → outcome-rate priors from FanGraphs research and blend them in at
inference, with a stage-decay so the prior fades to nothing by Draft+5+
once pro stats own the projection. Disable via env `DIAMOND_FV_PRIOR=0`
for A/B comparison; the calibration holdout has no FV so overall AUC
must be unchanged either way.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression  # noqa: F401  (legacy unpickle)
from sklearn.linear_model import LogisticRegression

from diamond_projections.config import MODEL_DIR
from diamond_projections.features import build_hitter_features, build_pitcher_features
from diamond_projections.model import (
    CompModel,
    build_historical_pool,
    predict_prospects,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FV → outcome-rate prior. Numbers are sourced from FanGraphs published
# research on Future Value outcomes (Longenhagen et al., the 20-80 scale
# primer) — the population MLBer / Star rates observed for prospects
# graded at each FV tier, averaged over multiple board years. They are
# necessarily approximate (real rates vary by year, position, age) but
# capture the right shape: FV 50+ prospects substantially outperform the
# DSL-population base rate.
#
# Off-grid FV values (e.g. 48) get linear interpolation between the
# adjacent grid points.
_FV_PRIOR_TABLE: dict[int, tuple[float, float]] = {
    70: (0.95, 0.80),
    65: (0.90, 0.62),
    60: (0.82, 0.45),
    55: (0.72, 0.30),
    50: (0.58, 0.18),
    47: (0.48, 0.12),
    45: (0.38, 0.08),
    42: (0.28, 0.05),
    40: (0.18, 0.03),
    37: (0.10, 0.015),
    35: (0.05, 0.008),
}

# Blend weight by developmental stage. Heavy at Draft+0 (the prior is
# essentially the only signal), tapering off as pro stats accumulate.
# Draft+5+ disables the prior entirely — by then the comp model has
# half a decade of pro signal and FV is stale.
#
# Path A sweep (honest e2e, as_of=2018, 2026-05-19) revealed
# asymmetric optima: hitter FV prior is a stronger signal and benefits
# from heavier weight (~2× the pitcher weight). Pitcher FV at the
# higher weight regresses P(Star) AUC — pitcher FV grades are noisier
# (project stuff/command vs. observed hit tool) and over-weighting
# them imports that noise.
#
# Hitter sweep (vs production scale=1.0):
#   scale 0.0 → P(MLBer) 0.8912 / P(Star) 0.9564
#   scale 1.0 → P(MLBer) 0.9186 / P(Star) 0.9814  (prior production)
#   scale 2.0 → P(MLBer) 0.9199 / P(Star) 0.9841  (strict dominance)
# Pitcher sweep (vs production scale=1.0):
#   scale 0.0 → P(MLBer) 0.9273 / P(Star) 0.9835
#   scale 1.0 → P(MLBer) 0.9331 / P(Star) 0.9783  (P(MLBer)-optimal)
#   scale 2.0 → P(MLBer) 0.9330 / P(Star) 0.9746  (regresses)
_FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE: dict[str, dict[str, float]] = {
    # Hitter — scaled 2× from the original calibration. Sweep showed
    # monotone improvement on both AUCs and Brier all the way to 2×.
    "hitter": {
        "Draft+0":  0.90,
        "Draft+1":  0.60,
        "Draft+2":  0.36,
        "Draft+3":  0.20,
        "Draft+4":  0.08,
        "Draft+5+": 0.0,
    },
    # Pitcher — left at the original calibration (P(MLBer)-optimal).
    "pitcher": {
        "Draft+0":  0.45,
        "Draft+1":  0.30,
        "Draft+2":  0.18,
        "Draft+3":  0.10,
        "Draft+4":  0.04,
        "Draft+5+": 0.0,
    },
}
# Fallback (used when ``player_type`` is missing — older callers, or
# bare ``transform_tier_probs`` calls). Mirrors the pre-Path-A single
# shared dict; pitcher-equivalent.
_FV_PRIOR_WEIGHT_BY_STAGE: dict[str, float] = (
    _FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE["pitcher"]
)


def _fv_prior(fv: float | int | None) -> tuple[float, float] | None:
    """Linear-interpolate FV → (P(MLBer), P(Star)) prior, or None if
    `fv` is missing. Out-of-range FV grades clip to the nearest endpoint.
    """
    if fv is None or pd.isna(fv):
        return None
    fv = float(fv)
    grid = sorted(_FV_PRIOR_TABLE.keys())
    if fv <= grid[0]:
        return _FV_PRIOR_TABLE[grid[0]]
    if fv >= grid[-1]:
        return _FV_PRIOR_TABLE[grid[-1]]
    for lo, hi in zip(grid, grid[1:]):
        if lo <= fv <= hi:
            t = (fv - lo) / (hi - lo)
            (mlb_lo, star_lo) = _FV_PRIOR_TABLE[lo]
            (mlb_hi, star_hi) = _FV_PRIOR_TABLE[hi]
            return (mlb_lo + t * (mlb_hi - mlb_lo),
                    star_lo + t * (star_hi - star_lo))
    return None  # unreachable


def _fv_prior_enabled() -> bool:
    """Env-var off switch for A/B testing. Default ON."""
    val = os.environ.get("DIAMOND_FV_PRIOR", "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


class _PlattCalibrator:
    """Logistic-regression calibration: ``p = sigmoid(a*x + b)``.

    Smooth, monotone-by-construction alternative to
    ``IsotonicRegression``. Avoids the step-function plateau cliffs
    that pure isotonic produces on sparse holdouts — a 4-bucket fit
    on ~575 rows per bucket yields 4–7 plateau steps and clips the
    extremes hard, which manifests in app surfacing as thousands of
    prospects collapsing onto identical ``p_bust`` values. See
    CLAUDE.md Tier 6A #3.

    Drop-in replacement: same ``.fit(X, y)`` / ``.predict(X)``
    interface as ``sklearn.isotonic.IsotonicRegression``.

    Edge cases:
      * single-class holdout (e.g. a Star bucket with 0 stars) →
        constant predictor at the empirical mean.
      * negative-slope fit (would be non-monotone) → falls back to
        the empirical mean. Defensive; raw P(MLBer) correlates
        positively with the empirical rate in every realistic
        bucket, so this only fires on degenerate data.
    """

    def __init__(self) -> None:
        self._lr: LogisticRegression | None = None
        self._mean: float = 0.0

    def fit(self, X, y) -> "_PlattCalibrator":
        x = np.asarray(X, dtype=float).reshape(-1, 1)
        y_arr = np.asarray(y, dtype=int)
        self._mean = float(np.mean(y_arr)) if len(y_arr) else 0.0

        if len(np.unique(y_arr)) < 2:
            self._lr = None
            return self

        # Low-correlation guard (audit fix 2026-05-03): a thin bucket
        # whose raw scores happen to anti-correlate or weakly-correlate
        # with the binary outcome can fit a noisy LR coefficient that
        # produces near-constant output across the realistic raw range
        # — the same plateau-collapse mode Tier 6A claimed to fix, just
        # moved to one bucket. Require |Pearson r| ≥ 0.05 before
        # accepting the fit.
        x_flat = x.ravel()
        if x_flat.std() == 0 or y_arr.std() == 0:
            self._lr = None
            return self
        corr = float(np.corrcoef(x_flat, y_arr)[0, 1])
        if not np.isfinite(corr) or corr < 0.05:
            self._lr = None
            return self

        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
        lr.fit(x, y_arr)
        if float(lr.coef_[0, 0]) < 0:
            self._lr = None
        else:
            self._lr = lr
        return self

    def predict(self, X) -> np.ndarray:
        x = np.asarray(X, dtype=float).reshape(-1, 1)
        if self._lr is None:
            return np.full(x.shape[0], self._mean, dtype=float)
        return self._lr.predict_proba(x)[:, 1]


class TierCalibrator:
    """Two-target calibrator for P(MLBer) and P(Star).

    Two modes:

    - **blanket isotonic** (the previous behavior): a single isotonic
      curve per target mapping raw → empirical rate. This over-shrinks
      top prospects because it treats all "P(Elite) = 43%" scores the
      same regardless of what's driving them.
    - **conditional isotonic** (new default): fit separate isotonic
      curves for different ranges of an auxiliary feature (here:
      `highest_level_rank`). A prospect at MLB (rank 6) with 43% raw
      P(Star) gets a different, less aggressive shrinkage than a
      Draft+0 prospect at A with the same raw score, because the MLB
      cohort's empirical rates are substantially higher.
    """

    # Process-wide counter of P(Star) > P(MLBer) clip events. Surfaced
    # via `clip_count()` so refresh runs can log a one-line summary.
    _clip_count: int = 0

    @classmethod
    def clip_count(cls) -> int:
        return cls._clip_count

    @classmethod
    def reset_clip_count(cls) -> None:
        cls._clip_count = 0

    def __init__(self, conditional: bool = True,
                 condition_feature: str = "highest_level_rank"):
        self.conditional = conditional
        self.condition_feature = condition_feature
        self.mlber: _PlattCalibrator | None = None
        self.star: _PlattCalibrator | None = None
        # Conditional: per-bucket curves keyed on level_rank only.
        self.mlber_by_bucket: dict[int, _PlattCalibrator] = {}
        self.star_by_bucket: dict[int, _PlattCalibrator] = {}
        # Per-(level_rank, position_group) curves for hitters. Catchers
        # at AA make MLB at a different rate than OF at AA; this lets
        # the calibrator anchor each position to its own positional
        # base rate. Sparse cells (e.g. catcher at MLB) fall back to
        # the level-only curve. Empty for pitcher calibrators.
        self.mlber_by_pos_bucket: dict[tuple[int, str], _PlattCalibrator] = {}
        self.star_by_pos_bucket: dict[tuple[int, str], _PlattCalibrator] = {}
        # Learned FV→outcome Platts (Wave 3 #1, shipped 2026-05-06).
        # Replace the hand-coded _FV_PRIOR_TABLE when fit. None when
        # backwards-loading an older pickle that predates this field.
        self.fv_mlber: _PlattCalibrator | None = None
        self.fv_star: _PlattCalibrator | None = None
        self.fv_n_fit: int = 0

    def _bucket(self, level_rank: float | None) -> int:
        """Bucket the condition feature.

        With the stage-stratified holdout (Tier 6A #1) every level
        carries hundreds of historical rows; we no longer need to
        aggregate ranks defensively. One bucket per ``level_rank``
        gives the calibrator level-specific priors instead of lumping
        Rookie+A or A+ +AA into a single curve. Pre-Tier-6 the
        buckets were aggregated (≤2, 3-4, 5, 6) because the holdout
        was so thin that aggregation was the only way to clear the
        min-sample-size floor.

        Missing input bucketed to ``3`` — the median rank — so the
        prospect still gets a per-bucket curve rather than the
        blanket fallback.
        """
        if level_rank is None or pd.isna(level_rank):
            return 3
        return int(level_rank)

    def _pos_bucket(
        self, level_rank: float | None, position_group: str | None,
    ) -> tuple[int, str] | None:
        """Compose ``(level_rank, position_group)`` for hitter per-pos
        lookup. Returns None when position is missing/unknown — caller
        falls back to the level-only curve."""
        if position_group is None or pd.isna(position_group):
            return None
        pos = str(position_group).upper()
        if pos not in {"C", "MI", "CI", "OF"}:
            return None
        return (self._bucket(level_rank), pos)

    def fit(self, predictions: pd.DataFrame, actuals: pd.DataFrame) -> None:
        # Align on (player_id, dev_stage) — historical players contribute
        # one row per developmental stage they reached, not just their
        # final stage. Joining on player_id alone would produce a
        # cross-product when both frames have multiple rows per player.
        # See module docstring + Tier 6A #1 in CLAUDE.md for why
        # stage-stratified holdout matters: a single-row-per-player fit
        # populates the conditional buckets only with players who
        # *stalled* at that level, so bucket=2 (Rookie/A) becomes a
        # ~0% MLBer pool by construction.
        actuals_cols = ["player_id", "dev_stage", "is_mlber", "is_star",
                        self.condition_feature]
        if "fg_fv" in actuals.columns:
            actuals_cols.append("fg_fv")
        # Hitter calibrators carry position_group; pitchers don't.
        # Presence in the actuals frame is the discriminator.
        if "position_group" in actuals.columns:
            actuals_cols.append("position_group")
        merged = predictions.merge(
            actuals[actuals_cols],
            on=["player_id", "dev_stage"],
            how="inner",
        )
        if merged.empty:
            raise ValueError("no merged rows to calibrate on")

        # Always fit a BLANKET fallback — used when a bucket is too
        # thin (<30 rows) or conditional is disabled.
        self.mlber = _PlattCalibrator()
        self.mlber.fit(
            merged["p_mlber"].values.astype(float),
            merged["is_mlber"].astype(float).values,
        )
        self.star = _PlattCalibrator()
        self.star.fit(
            merged["p_star"].values.astype(float),
            merged["is_star"].astype(float).values,
        )

        if self.conditional:
            # Fit per-bucket curves. Min-size 15 (Tier 6A #2): with
            # Platt scaling we need fewer rows than isotonic to fit a
            # stable curve, since Platt has 2 parameters vs isotonic's
            # n breakpoints. Pre-Tier-6 this was 30, defensive against
            # the survivor-biased holdout that had n=4 in some
            # buckets — that pool is no longer survivor-biased.
            merged["_bucket"] = merged[self.condition_feature].apply(self._bucket)
            for bucket, g in merged.groupby("_bucket"):
                if len(g) < 15:
                    continue
                im = _PlattCalibrator()
                im.fit(g["p_mlber"].values.astype(float),
                       g["is_mlber"].astype(float).values)
                self.mlber_by_bucket[int(bucket)] = im
                if g["is_star"].sum() >= 5:
                    ist = _PlattCalibrator()
                    ist.fit(g["p_star"].values.astype(float),
                            g["is_star"].astype(float).values)
                    self.star_by_bucket[int(bucket)] = ist
            logger.info(
                "Conditional calibrator: %d MLBer buckets + %d Star buckets"
                " (fallback blanket always fit)",
                len(self.mlber_by_bucket), len(self.star_by_bucket),
            )

            # Per-(level_rank, position_group) curves for hitters.
            # Same min-15 floor as the level-only fits — sparse cells
            # (e.g. catcher at MLB with <15 holdout rows) fall back to
            # the level-only curve at transform time.
            if "position_group" in merged.columns:
                merged["_pos_bucket"] = list(zip(
                    merged["_bucket"].astype(int),
                    merged["position_group"].astype(str).str.upper(),
                ))
                for (lvl, pos), g in merged.groupby("_pos_bucket"):
                    if pos not in {"C", "MI", "CI", "OF"}:
                        continue
                    if len(g) < 15:
                        continue
                    im = _PlattCalibrator()
                    im.fit(g["p_mlber"].values.astype(float),
                           g["is_mlber"].astype(float).values)
                    self.mlber_by_pos_bucket[(int(lvl), pos)] = im
                    if g["is_star"].sum() >= 5:
                        ist = _PlattCalibrator()
                        ist.fit(g["p_star"].values.astype(float),
                                g["is_star"].astype(float).values)
                        self.star_by_pos_bucket[(int(lvl), pos)] = ist
                logger.info(
                    "Per-position buckets: %d MLBer + %d Star",
                    len(self.mlber_by_pos_bucket),
                    len(self.star_by_pos_bucket),
                )

        logger.info(
            "Calibrated on %d samples (mlber rate=%.3f, star rate=%.3f)",
            len(merged),
            float(merged["is_mlber"].mean()),
            float(merged["is_star"].mean()),
        )

        # Learned FV → outcome Platts (Wave 3 #1). Trained on the
        # subset of merged rows with non-null fg_fv. Replaces the
        # hand-coded _FV_PRIOR_TABLE at inference. Falls back to the
        # hand-coded values when no learned model is fit (thin sample).
        if "fg_fv" in merged.columns:
            fv_rows = merged[merged["fg_fv"].notna()].copy()
            # Use one row per player — the FV grade is per-player, not
            # per-stage, so stratified rows would double-count outcomes.
            fv_rows = fv_rows.drop_duplicates(subset=["player_id"])
            n_fv = len(fv_rows)
            if n_fv >= 50:  # Platt is 2-param; <50 is too thin to bother
                self.fv_mlber = _PlattCalibrator()
                self.fv_mlber.fit(
                    fv_rows["fg_fv"].values.astype(float),
                    fv_rows["is_mlber"].astype(float).values,
                )
                self.fv_star = _PlattCalibrator()
                self.fv_star.fit(
                    fv_rows["fg_fv"].values.astype(float),
                    fv_rows["is_star"].astype(float).values,
                )
                self.fv_n_fit = n_fv
                logger.info(
                    "Learned FV prior: %d players (mlber=%.2f, star=%.2f)",
                    n_fv,
                    float(fv_rows["is_mlber"].mean()),
                    float(fv_rows["is_star"].mean()),
                )
            else:
                logger.info(
                    "FV prior fit skipped: only %d players with fg_fv "
                    "(need ≥50). Using hand-coded fallback.", n_fv,
                )

    def _fv_prior_value(
        self, fv: float | int | None,
    ) -> tuple[float, float] | None:
        """Return ``(P(MLBer), P(Star))`` prior for an FV grade.

        Prefers the learned Platt curves when available; falls back to
        the hand-coded ``_FV_PRIOR_TABLE`` otherwise. Returns ``None``
        when ``fv`` is missing.
        """
        if fv is None or pd.isna(fv):
            return None
        # Learned curves are present only on calibrators fit post-Wave 3 #1.
        # ``getattr`` is defensive against pickles that predate the field.
        fv_mlber = getattr(self, "fv_mlber", None)
        fv_star = getattr(self, "fv_star", None)
        if fv_mlber is not None and fv_star is not None:
            arr = np.array([float(fv)])
            return (float(fv_mlber.predict(arr)[0]),
                    float(fv_star.predict(arr)[0]))
        return _fv_prior(fv)

    def transform_mlber(
        self, p: float,
        level_rank: float | None = None,
        position_group: str | None = None,
    ) -> float:
        if self.conditional:
            # Per-(level, pos) takes precedence when fit is available.
            if self.mlber_by_pos_bucket and level_rank is not None:
                pb = self._pos_bucket(level_rank, position_group)
                if pb is not None:
                    im = self.mlber_by_pos_bucket.get(pb)
                    if im is not None:
                        return float(im.predict(np.array([p]))[0])
            # Fall back to level-only.
            if self.mlber_by_bucket and level_rank is not None:
                bucket = self._bucket(level_rank)
                im = self.mlber_by_bucket.get(bucket)
                if im is not None:
                    return float(im.predict(np.array([p]))[0])
        if self.mlber is None:
            return p
        return float(self.mlber.predict(np.array([p]))[0])

    def transform_star(
        self, p: float,
        level_rank: float | None = None,
        position_group: str | None = None,
    ) -> float:
        if self.conditional:
            if self.star_by_pos_bucket and level_rank is not None:
                pb = self._pos_bucket(level_rank, position_group)
                if pb is not None:
                    ist = self.star_by_pos_bucket.get(pb)
                    if ist is not None:
                        return float(ist.predict(np.array([p]))[0])
            if self.star_by_bucket and level_rank is not None:
                bucket = self._bucket(level_rank)
                ist = self.star_by_bucket.get(bucket)
                if ist is not None:
                    return float(ist.predict(np.array([p]))[0])
        if self.star is None:
            return p
        return float(self.star.predict(np.array([p]))[0])

    def transform_tier_probs(
        self,
        probs: dict[str, float],
        level_rank: float | None = None,
        fg_fv: float | int | None = None,
        dev_stage: str | None = None,
        position_group: str | None = None,
        player_type: str | None = None,
    ) -> dict[str, float]:
        """Apply calibration to a full tier-probability dict.

        If a `level_rank` is supplied and conditional calibration was
        enabled at fit time, the per-bucket curve for that rank is used
        (MLB prospects get less shrinkage than A-ball prospects).

        If `fg_fv` and `dev_stage` are both supplied AND the env switch
        `DIAMOND_FV_PRIOR` is on (default), an FV-conditioned scouting
        prior is blended in after isotonic transform. The blend weight
        decays per developmental stage and per player_type — hitters
        carry roughly 2× the weight of pitchers because hitter FV
        grades are a stronger signal (see ``_FV_PRIOR_WEIGHT_BY_STAGE_
        BY_TYPE``). ``player_type=None`` falls back to the pitcher
        (original calibration) weights for backwards compatibility.
        """
        raw_mlber = sum(v for t, v in probs.items() if t != "Bust")
        raw_star = probs.get("Elite", 0) + probs.get("All-Star", 0)

        cal_mlber = self.transform_mlber(
            raw_mlber, level_rank=level_rank, position_group=position_group,
        )
        cal_star = self.transform_star(
            raw_star, level_rank=level_rank, position_group=position_group,
        )

        # FV-conditioned scouting prior. Applied AFTER isotonic so the
        # blend operates on already-calibrated probabilities (which are
        # the right reference point — the prior shifts away from the
        # population-base-rate calibration toward an FV-conditional
        # mean). Only fires for prospects who carry an FV grade.
        #
        # Wave 3 #1 (2026-05-06): if a learned FV Platt was fit at
        # calibrator-fit time, use it instead of the hand-coded table.
        # The hand-coded fallback covers the case where no learned
        # model is present (older pickle, or thin holdout).
        prior = self._fv_prior_value(fg_fv) if _fv_prior_enabled() else None
        if prior is not None and dev_stage is not None:
            stage_weights = _FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE.get(
                player_type or "", _FV_PRIOR_WEIGHT_BY_STAGE,
            )
            w = stage_weights.get(dev_stage, 0.0)
            if w > 0:
                prior_mlber, prior_star = prior
                cal_mlber = (1.0 - w) * cal_mlber + w * prior_mlber
                cal_star = (1.0 - w) * cal_star + w * prior_star

        # Stars must fit inside MLBers. If the calibrator independently
        # produces P(Star) > P(MLBer), it's a sign that the two curves
        # disagree on this prospect's profile — log instead of silently
        # clipping so we can spot calibration drift.
        if cal_star > cal_mlber + 1e-9:
            logger.debug(
                "P(Star)=%.3f > P(MLBer)=%.3f — clipping. raw_mlber=%.3f, "
                "raw_star=%.3f, level_rank=%s",
                cal_star, cal_mlber, raw_mlber, raw_star, level_rank,
            )
            type(self)._clip_count += 1
        cal_star = min(cal_star, cal_mlber)

        out = dict(probs)
        # Rescale All-Star / Elite to sum to cal_star. When raw_star=0
        # the proportional rescale collapses; fall back to dropping the
        # cal_star mass into All-Star (Elite gets nothing without raw
        # signal — it's the harder tier and would over-claim with no
        # neighbor support).
        if raw_star > 0:
            k = cal_star / raw_star
            out["Elite"] = probs.get("Elite", 0) * k
            out["All-Star"] = probs.get("All-Star", 0) * k
        else:
            out["Elite"] = 0.0
            out["All-Star"] = max(0.0, cal_star)
        # Rescale Starter + Platoon-Bench to fill (cal_mlber − cal_star).
        # When raw_mid=0 (all 30 comps are Bust), fall back to dropping
        # the residual MLBer mass into Starter — without this, the final
        # renormalization step would erase cal_mlber entirely because
        # the un-normalized tier dict sums to just `out["Bust"]`. Pre-
        # never-reached-labeling this rarely fired; the broader base
        # rate (9% MLBer) makes raw_mid=0 common, exposing the bug.
        raw_mid = probs.get("Starter", 0) + probs.get("Platoon-Bench", 0)
        target_mid = max(0.0, cal_mlber - cal_star)
        if raw_mid > 0:
            k = target_mid / raw_mid
            out["Starter"] = probs.get("Starter", 0) * k
            out["Platoon-Bench"] = probs.get("Platoon-Bench", 0) * k
        else:
            out["Starter"] = target_mid
            out["Platoon-Bench"] = 0.0
        out["Bust"] = max(0.0, 1.0 - cal_mlber)
        # Normalize any drift
        s = sum(out.values())
        if s > 0:
            out = {k: v / s for k, v in out.items()}
        return out


def fit_calibrator(
    player_type: str,
    train_until: int = 2010,
    holdout_years: int = 4,
    n_comps: int = 30,
) -> TierCalibrator:
    """Fit per-bucket Platt calibrators on a held-out post-train cohort.

    ``holdout_years`` defaults to 4 (drafts 2011-2014) — Tier 6A #5.
    The previous 5-year window included 2015 drafts whose ``is_mlber``
    /``is_star`` labels were still maturing: a player drafted in 2015
    who only debuted in 2024-2025 may not have crossed the 500 PA
    threshold yet, so they're labeled False today but could flip True
    later. Trimming to ≤2014 trades ~20% holdout rows for cleaner
    labels. ``outcomes.py`` already applies a parallel 10-year
    maturity buffer to the Star *threshold*; this brings the
    calibrator holdout under the same regime.
    """
    features = (build_hitter_features(use_cache=True)
                if player_type == "hitter"
                else build_pitcher_features(use_cache=True))
    # Step 8.6 — pool floor lowered 2005 → 1995 to match the
    # walk-forward validation regime. Adds 1990s-draft comp signal
    # (Halladay, Nomo, Ichiro era) to the calibrator's training set.
    pool = build_historical_pool(
        features, min_draft_year=1995,
        max_draft_year=train_until, min_years_matured=0,
        player_type=player_type,
    )
    model = CompModel(player_type)
    model.fit(pool)

    mask = (
        (features["effective_draft_year"] > train_until)
        & (features["effective_draft_year"] <= train_until + holdout_years)
        & features["has_outcome"]
    )
    held = features[mask].copy()
    # Stage-stratified holdout: every dev_stage row a player passed
    # through, labeled by their eventual is_mlber / is_star (which are
    # per-player, identical across the player's rows). Replaces an
    # earlier idxmax(dev_stage_rank) selection that kept only the
    # latest row, which made bucket=2 (Rookie/A) a survivor-biased pool
    # of players who never advanced — see CLAUDE.md Tier 6A #1.
    preds = predict_prospects(model, held, n_comps=n_comps)
    cal = TierCalibrator()
    cal.fit(preds, held)
    return cal


def save_calibrator(cal: TierCalibrator, player_type: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{player_type}_calibrator.pkl"
    with open(path, "wb") as f:
        pickle.dump(cal, f)
    return path


def load_calibrator(player_type: str) -> TierCalibrator | None:
    path = MODEL_DIR / f"{player_type}_calibrator.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
