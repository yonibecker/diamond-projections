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
from sklearn.isotonic import IsotonicRegression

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
_FV_PRIOR_WEIGHT_BY_STAGE: dict[str, float] = {
    "Draft+0":  0.45,
    "Draft+1":  0.30,
    "Draft+2":  0.18,
    "Draft+3":  0.10,
    "Draft+4":  0.04,
    "Draft+5+": 0.0,
}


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
        self.mlber: IsotonicRegression | None = None
        self.star: IsotonicRegression | None = None
        # Conditional: per-bucket curves
        self.mlber_by_bucket: dict[int, IsotonicRegression] = {}
        self.star_by_bucket: dict[int, IsotonicRegression] = {}

    def _bucket(self, level_rank: float | None) -> int:
        """Bucket the condition feature. For highest_level_rank:
        0-2: Rookie/A (low), 3-4: A+/AA (mid), 5: AAA, 6: MLB."""
        if level_rank is None or pd.isna(level_rank):
            return 3
        r = int(level_rank)
        if r <= 2:
            return 2
        if r <= 4:
            return 4
        if r == 5:
            return 5
        return 6

    def fit(self, predictions: pd.DataFrame, actuals: pd.DataFrame) -> None:
        merged = predictions.set_index("player_id").join(
            actuals.set_index("player_id")[
                ["is_mlber", "is_star", self.condition_feature]
            ],
            how="inner",
        )
        if merged.empty:
            raise ValueError("no merged rows to calibrate on")

        # Always fit a BLANKET fallback — used when a bucket is too
        # thin (<30 rows) or conditional is disabled.
        self.mlber = IsotonicRegression(out_of_bounds="clip")
        self.mlber.fit(
            merged["p_mlber"].values.astype(float),
            merged["is_mlber"].astype(float).values,
        )
        self.star = IsotonicRegression(out_of_bounds="clip")
        self.star.fit(
            merged["p_star"].values.astype(float),
            merged["is_star"].astype(float).values,
        )

        if self.conditional:
            # Fit per-bucket curves
            merged["_bucket"] = merged[self.condition_feature].apply(self._bucket)
            for bucket, g in merged.groupby("_bucket"):
                if len(g) < 30:
                    continue
                im = IsotonicRegression(out_of_bounds="clip")
                im.fit(g["p_mlber"].values.astype(float),
                       g["is_mlber"].astype(float).values)
                self.mlber_by_bucket[int(bucket)] = im
                if g["is_star"].sum() >= 5:
                    ist = IsotonicRegression(out_of_bounds="clip")
                    ist.fit(g["p_star"].values.astype(float),
                            g["is_star"].astype(float).values)
                    self.star_by_bucket[int(bucket)] = ist
            logger.info(
                "Conditional calibrator: %d MLBer buckets + %d Star buckets"
                " (fallback blanket always fit)",
                len(self.mlber_by_bucket), len(self.star_by_bucket),
            )

        logger.info(
            "Calibrated on %d samples (mlber rate=%.3f, star rate=%.3f)",
            len(merged),
            float(merged["is_mlber"].mean()),
            float(merged["is_star"].mean()),
        )

    def transform_mlber(self, p: float, level_rank: float | None = None) -> float:
        if self.conditional and self.mlber_by_bucket and level_rank is not None:
            bucket = self._bucket(level_rank)
            im = self.mlber_by_bucket.get(bucket)
            if im is not None:
                return float(im.predict(np.array([p]))[0])
        if self.mlber is None:
            return p
        return float(self.mlber.predict(np.array([p]))[0])

    def transform_star(self, p: float, level_rank: float | None = None) -> float:
        if self.conditional and self.star_by_bucket and level_rank is not None:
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
    ) -> dict[str, float]:
        """Apply calibration to a full tier-probability dict.

        If a `level_rank` is supplied and conditional calibration was
        enabled at fit time, the per-bucket curve for that rank is used
        (MLB prospects get less shrinkage than A-ball prospects).

        If `fg_fv` and `dev_stage` are both supplied AND the env switch
        `DIAMOND_FV_PRIOR` is on (default), an FV-conditioned scouting
        prior is blended in after isotonic transform. The blend weight
        decays from Draft+0 (0.45) to Draft+5+ (0.0) so the prior fades
        out as pro stats accumulate. See module docstring for why this
        is hand-coded rather than learned.
        """
        raw_mlber = sum(v for t, v in probs.items() if t != "Bust")
        raw_star = probs.get("Elite", 0) + probs.get("All-Star", 0)

        cal_mlber = self.transform_mlber(raw_mlber, level_rank=level_rank)
        cal_star = self.transform_star(raw_star, level_rank=level_rank)

        # FV-conditioned scouting prior. Applied AFTER isotonic so the
        # blend operates on already-calibrated probabilities (which are
        # the right reference point — the prior shifts away from the
        # population-base-rate calibration toward an FV-conditional
        # mean). Only fires for prospects who carry an FV grade.
        prior = _fv_prior(fg_fv) if _fv_prior_enabled() else None
        if prior is not None and dev_stage is not None:
            w = _FV_PRIOR_WEIGHT_BY_STAGE.get(dev_stage, 0.0)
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
        # Rescale All-Star / Elite to sum to cal_star
        if raw_star > 0:
            k = cal_star / raw_star
            out["Elite"] = probs.get("Elite", 0) * k
            out["All-Star"] = probs.get("All-Star", 0) * k
        else:
            out["Elite"] = 0.0
            out["All-Star"] = 0.0
        # Rescale Starter + Platoon-Bench to fill (cal_mlber − cal_star)
        raw_mid = probs.get("Starter", 0) + probs.get("Platoon-Bench", 0)
        target_mid = cal_mlber - cal_star
        if raw_mid > 0 and target_mid >= 0:
            k = target_mid / raw_mid
            out["Starter"] = probs.get("Starter", 0) * k
            out["Platoon-Bench"] = probs.get("Platoon-Bench", 0) * k
        else:
            out["Starter"] = 0.0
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
    holdout_years: int = 5,
    n_comps: int = 30,
) -> TierCalibrator:
    features = (build_hitter_features(use_cache=True)
                if player_type == "hitter"
                else build_pitcher_features(use_cache=True))
    pool = build_historical_pool(
        features, min_draft_year=2005,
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
    idx = held.groupby("player_id")["dev_stage_rank"].idxmax()
    held = held.loc[idx]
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
