"""Tests for the FV scouting prior added to TierCalibrator.

Two prior modes:
  - hand-coded ``_FV_PRIOR_TABLE`` — the original Tier 5 #2 fallback
    used when no learned prior is available (older pickles).
  - learned Platt curves on (FV, is_mlber) and (FV, is_star) fit at
    calibrator-fit time on the merged holdout cohort. Wave 3 #1
    (shipped 2026-05-06) — replaces the hand-coded table when the
    historical FV cohort has ≥50 players.

These tests lock in:
  - the hand-coded table values (so silent edits fail loudly)
  - the linear interpolation off-grid
  - the env-var off switch
  - the stage-decay weights
  - the actual blend math inside transform_tier_probs
  - learned-Platt monotonicity + fallback to hand-coded
"""

from __future__ import annotations

import os
from unittest import mock

import pytest

from diamond_projections.calibrate import (
    _FV_PRIOR_TABLE,
    _FV_PRIOR_WEIGHT_BY_STAGE,
    TierCalibrator,
    _fv_prior,
    _fv_prior_enabled,
)


class TestFvPriorTable:
    def test_grid_anchored_at_50(self):
        # FV 50 is the canonical "average future regular" tier — locks in
        # the central value so an accidental shift is caught.
        mlber, star = _FV_PRIOR_TABLE[50]
        assert mlber == pytest.approx(0.58, abs=1e-6)
        assert star == pytest.approx(0.18, abs=1e-6)

    def test_monotonic_in_fv(self):
        grid = sorted(_FV_PRIOR_TABLE.keys())
        for lo, hi in zip(grid, grid[1:]):
            mlb_lo, star_lo = _FV_PRIOR_TABLE[lo]
            mlb_hi, star_hi = _FV_PRIOR_TABLE[hi]
            assert mlb_hi >= mlb_lo, f"P(MLBer) not monotonic at FV {lo}->{hi}"
            assert star_hi >= star_lo, f"P(Star) not monotonic at FV {lo}->{hi}"

    def test_star_le_mlber(self):
        for fv, (mlber, star) in _FV_PRIOR_TABLE.items():
            assert star <= mlber, f"FV {fv}: P(Star)={star} > P(MLBer)={mlber}"


class TestFvPriorInterpolation:
    def test_exact_grid(self):
        assert _fv_prior(50) == _FV_PRIOR_TABLE[50]
        assert _fv_prior(55) == _FV_PRIOR_TABLE[55]

    def test_interpolation_midpoint(self):
        # Halfway between FV 50 (0.58, 0.18) and FV 55 (0.72, 0.30)
        mlber, star = _fv_prior(52.5)
        assert mlber == pytest.approx(0.65, abs=1e-6)
        assert star == pytest.approx(0.24, abs=1e-6)

    def test_clamp_below_grid(self):
        lo = min(_FV_PRIOR_TABLE.keys())
        assert _fv_prior(lo - 5) == _FV_PRIOR_TABLE[lo]

    def test_clamp_above_grid(self):
        hi = max(_FV_PRIOR_TABLE.keys())
        assert _fv_prior(hi + 5) == _FV_PRIOR_TABLE[hi]

    def test_none_returns_none(self):
        assert _fv_prior(None) is None

    def test_nan_returns_none(self):
        import numpy as np
        assert _fv_prior(np.nan) is None


class TestStageWeights:
    def test_decays_to_zero(self):
        assert _FV_PRIOR_WEIGHT_BY_STAGE["Draft+0"] > 0
        assert _FV_PRIOR_WEIGHT_BY_STAGE["Draft+5+"] == 0.0

    def test_monotonic_decay(self):
        order = ["Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4", "Draft+5+"]
        weights = [_FV_PRIOR_WEIGHT_BY_STAGE[s] for s in order]
        for a, b in zip(weights, weights[1:]):
            assert b <= a, f"weights not monotonic decreasing: {weights}"


class TestEnvSwitch:
    def test_default_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DIAMOND_FV_PRIOR", None)
            assert _fv_prior_enabled() is True

    @pytest.mark.parametrize("val", ["0", "false", "FALSE", "no", "off"])
    def test_off_values(self, val):
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": val}):
            assert _fv_prior_enabled() is False

    @pytest.mark.parametrize("val", ["1", "true", "yes", "on", ""])
    def test_on_values(self, val):
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": val}):
            assert _fv_prior_enabled() is True


class TestTransformBlend:
    """End-to-end blend math through TierCalibrator.transform_tier_probs.

    Uses a calibrator with no fitted isotonic curves — the transform
    falls through to identity (returns p as-is), which lets us isolate
    the FV-prior blend step.
    """

    def _identity_calibrator(self) -> TierCalibrator:
        cal = TierCalibrator(conditional=False)
        # No fit — leave self.mlber / self.star as None. The transform_*
        # methods return p when the curve is None, so the only thing that
        # changes the input is the FV blend.
        return cal

    def test_no_fv_no_change(self):
        cal = self._identity_calibrator()
        probs = {"Elite": 0.05, "All-Star": 0.10, "Starter": 0.20,
                 "Platoon-Bench": 0.10, "Bust": 0.55}
        out = cal.transform_tier_probs(probs)  # no fg_fv passed
        # P(MLBer) = 1 - Bust should be unchanged
        assert out["Bust"] == pytest.approx(0.55, abs=1e-6)

    def test_fv_lifts_low_signal_prospect(self):
        """A DSL teenager (Draft+0) at FV 50 should lift substantially."""
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": "1"}):
            cal = self._identity_calibrator()
            probs = {"Elite": 0.0, "All-Star": 0.05, "Starter": 0.05,
                     "Platoon-Bench": 0.05, "Bust": 0.85}
            # raw P(MLBer) = 0.15, raw P(Star) = 0.05.
            # Identity isotonic -> cal_mlber=0.15, cal_star=0.05.
            # Blend at Draft+0 (w=0.45) with FV 50 prior (0.58, 0.18):
            # cal_mlber = 0.55*0.15 + 0.45*0.58 = 0.0825 + 0.261 = 0.3435
            # cal_star = 0.55*0.05 + 0.45*0.18 = 0.0275 + 0.081 = 0.1085
            out = cal.transform_tier_probs(
                probs, fg_fv=50, dev_stage="Draft+0"
            )
            p_mlber = 1.0 - out["Bust"]
            p_star = out["Elite"] + out["All-Star"]
            assert p_mlber == pytest.approx(0.3435, abs=1e-3)
            assert p_star == pytest.approx(0.1085, abs=1e-3)

    def test_fv_no_effect_at_draft5plus(self):
        """At Draft+5+ the prior weight is 0.0 — no change regardless of FV."""
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": "1"}):
            cal = self._identity_calibrator()
            probs = {"Elite": 0.05, "All-Star": 0.10, "Starter": 0.20,
                     "Platoon-Bench": 0.10, "Bust": 0.55}
            out = cal.transform_tier_probs(
                probs, fg_fv=70, dev_stage="Draft+5+"
            )
            assert out["Bust"] == pytest.approx(0.55, abs=1e-6)

    def test_env_off_disables_prior(self):
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": "0"}):
            cal = self._identity_calibrator()
            probs = {"Elite": 0.0, "All-Star": 0.05, "Starter": 0.05,
                     "Platoon-Bench": 0.05, "Bust": 0.85}
            out = cal.transform_tier_probs(
                probs, fg_fv=70, dev_stage="Draft+0"  # would lift heavily
            )
            assert out["Bust"] == pytest.approx(0.85, abs=1e-6)

    def test_star_clipped_below_mlber(self):
        """A pathological input where the prior pushes Star above MLBer
        should still respect the clip invariant."""
        with mock.patch.dict(os.environ, {"DIAMOND_FV_PRIOR": "1"}):
            cal = self._identity_calibrator()
            probs = {"Elite": 0.0, "All-Star": 0.0, "Starter": 0.0,
                     "Platoon-Bench": 0.0, "Bust": 1.0}
            out = cal.transform_tier_probs(
                probs, fg_fv=70, dev_stage="Draft+0"
            )
            p_mlber = 1.0 - out["Bust"]
            p_star = out["Elite"] + out["All-Star"]
            assert p_star <= p_mlber + 1e-9


class TestLearnedFvPrior:
    """Wave 3 #1: learned Platt curves for FV → outcome rates,
    replacing the hand-coded table when a learned model is fit.
    Falls back to the hand-coded table when the calibrator predates
    this field or when the FV cohort was too thin to fit (<50 players).
    """

    def test_fallback_when_no_learned_prior(self):
        """A fresh calibrator with no fit() yet should fall back to
        ``_FV_PRIOR_TABLE`` via ``_fv_prior_value``."""
        cal = TierCalibrator()
        # No fit; fv_mlber and fv_star are None.
        assert cal.fv_mlber is None
        assert cal.fv_star is None
        result = cal._fv_prior_value(50)
        # Should match the hand-coded table at the canonical 50 anchor.
        assert result is not None
        assert result == _fv_prior(50)

    def test_none_for_missing_fv(self):
        cal = TierCalibrator()
        assert cal._fv_prior_value(None) is None

    def test_fitted_calibrator_uses_learned_curves(self):
        """When the production calibrator is loaded (fit on real data),
        FV 50 should produce a learned value that differs from the
        hand-coded table — proves the learned path is engaged."""
        from diamond_projections.calibrate import load_calibrator
        cal = load_calibrator("hitter")
        if cal is None or cal.fv_mlber is None:
            pytest.skip("no fitted calibrator on disk")
        learned = cal._fv_prior_value(50)
        hand_coded = _fv_prior(50)
        assert learned is not None
        # Sigmoid output is in (0, 1); learned and hand-coded both
        # in the same neighborhood at FV 50 (canonical "average regular"),
        # but the curve slope differs — at FV 70 the difference should
        # be visible.
        learned_70 = cal._fv_prior_value(70)
        hand_coded_70 = _fv_prior(70)
        # P(MLBer) at 70 should differ from hand-coded by >0.01.
        assert abs(learned_70[0] - hand_coded_70[0]) > 0.01 \
            or abs(learned_70[1] - hand_coded_70[1]) > 0.01

    def test_learned_curve_is_monotone_in_fv(self):
        from diamond_projections.calibrate import load_calibrator
        cal = load_calibrator("hitter")
        if cal is None or cal.fv_mlber is None:
            pytest.skip("no fitted calibrator on disk")
        prev_mlber, prev_star = None, None
        for fv in (35, 40, 45, 50, 55, 60, 65, 70):
            mlber, star = cal._fv_prior_value(fv)
            if prev_mlber is not None:
                # Sigmoid is monotone — P(MLBer) and P(Star) should
                # increase with FV.
                assert mlber >= prev_mlber - 1e-6
                assert star >= prev_star - 1e-6
            prev_mlber, prev_star = mlber, star

    def test_pitcher_curve_diverges_from_hitter(self):
        """Pitcher MLBer attrition (injury) should produce a lower
        learned P(MLBer) at the same FV than the hitter curve.
        This is the signal we couldn't capture in the single-table
        hand-coded version."""
        from diamond_projections.calibrate import load_calibrator
        h = load_calibrator("hitter")
        p = load_calibrator("pitcher")
        if (h is None or h.fv_mlber is None
                or p is None or p.fv_mlber is None):
            pytest.skip("no fitted calibrators on disk")
        # FV 60 (top-10 prospect) — pitcher should be < hitter
        h_mlber = h._fv_prior_value(60)[0]
        p_mlber = p._fv_prior_value(60)[0]
        assert p_mlber < h_mlber, (
            f"expected pitcher P(MLBer)@FV60 < hitter; got "
            f"{p_mlber:.3f} vs {h_mlber:.3f}"
        )
