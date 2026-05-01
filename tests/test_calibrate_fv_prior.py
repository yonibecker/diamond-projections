"""Tests for the FV scouting prior added to TierCalibrator.

The prior numbers are hand-coded (the historical pool has no FV signal,
so we can't fit a learned prior). These tests lock in:
  - the table values (so silent edits to numbers fail loudly)
  - the linear interpolation off-grid
  - the env-var off switch
  - the stage-decay weights
  - the actual blend math inside transform_tier_probs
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
