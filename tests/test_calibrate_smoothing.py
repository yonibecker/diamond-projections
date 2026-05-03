"""Tests for the Platt-scaling smoothness fix (CLAUDE.md Tier 6A #3).

`_PlattCalibrator` replaces sklearn IsotonicRegression inside
TierCalibrator. The motivation is the step-function plateau cliff
that pure isotonic produces on sparse holdouts: thousands of
prospects collapse onto identical p_bust values because the
isotonic curve is flat across wide raw-score ranges.

These tests pin in the smoothness, monotonicity, and edge-case
behavior so a future refactor cannot silently re-introduce the
plateau collapse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diamond_projections.calibrate import _PlattCalibrator, TierCalibrator


class TestPlattSmoothness:
    def test_no_plateau_clusters_on_dense_input(self):
        """1000 evenly-spaced raw scores must produce ~1000 distinct
        outputs — no flat segments. Isotonic on the same data
        typically produces 4-7 distinct outputs."""
        rng = np.random.default_rng(0)
        n = 500
        x = rng.uniform(0.05, 0.95, size=n)
        # Synthetic logistic relationship raw → outcome (so Platt
        # has something to fit).
        true_p = 1 / (1 + np.exp(-(4 * x - 2)))
        y = (rng.uniform(size=n) < true_p).astype(int)

        cal = _PlattCalibrator()
        cal.fit(x, y)

        dense = np.linspace(0.0, 1.0, 1000)
        out = cal.predict(dense)
        # Sigmoid is strictly monotone — every output should be unique
        # to floating-point precision. At minimum, demand >>50.
        n_unique = len(np.unique(np.round(out, 6)))
        assert n_unique > 500, f"Plateau detected: only {n_unique} unique outputs"

    def test_monotone_in_raw(self):
        """Calibrated p must be non-decreasing in raw."""
        rng = np.random.default_rng(1)
        n = 300
        x = rng.uniform(0.05, 0.95, size=n)
        true_p = 1 / (1 + np.exp(-(3 * x - 1.5)))
        y = (rng.uniform(size=n) < true_p).astype(int)

        cal = _PlattCalibrator()
        cal.fit(x, y)

        grid = np.linspace(0.0, 1.0, 200)
        out = cal.predict(grid)
        assert np.all(np.diff(out) >= -1e-9), \
            "Calibrated curve is not monotone in raw"

    def test_does_not_collapse_extremes_on_small_sample(self):
        """A 40-row holdout where the lowest raw scores all had y=0
        must NOT calibrate to 0 across that range. Pure isotonic
        does collapse here; Platt's smooth sigmoid does not."""
        # 40 rows: 20 low-raw all-bust + 20 high-raw all-mlber
        x = np.concatenate([
            np.linspace(0.05, 0.20, 20),
            np.linspace(0.50, 0.85, 20),
        ])
        y = np.concatenate([np.zeros(20), np.ones(20)]).astype(int)

        cal = _PlattCalibrator()
        cal.fit(x, y)

        # At raw=0.10 (well within the low cluster), Platt must NOT
        # output exactly 0 — sigmoid of -large is small but positive.
        # Isotonic would output 0.0 here.
        p_low = cal.predict(np.array([0.10]))[0]
        assert p_low > 0.0, "Platt collapsed low-raw extreme to 0"
        assert p_low < 0.5, "Low-raw end should still be below midpoint"

        p_high = cal.predict(np.array([0.80]))[0]
        assert p_high < 1.0, "Platt collapsed high-raw extreme to 1"
        assert p_high > 0.5, "High-raw end should be above midpoint"


class TestPlattEdgeCases:
    def test_single_class_returns_mean(self):
        """When the holdout fold has a single outcome class
        (e.g. a Star bucket with 0 stars), LR can't fit. Falls back
        to constant predictor at the empirical mean."""
        x = np.linspace(0.1, 0.9, 50)
        y = np.zeros(50, dtype=int)

        cal = _PlattCalibrator()
        cal.fit(x, y)

        out = cal.predict(np.linspace(0.0, 1.0, 20))
        assert np.allclose(out, 0.0)

    def test_negative_slope_falls_back_to_mean(self):
        """If the holdout produces a negative-slope fit (high raw
        → low empirical, which would invert the calibration),
        fall back to the mean rather than emitting an inverted
        curve."""
        # Pathological: high raw scores associate with y=0
        x = np.concatenate([
            np.linspace(0.05, 0.20, 20),  # low raw, all y=1
            np.linspace(0.70, 0.95, 20),  # high raw, all y=0
        ])
        y = np.concatenate([np.ones(20), np.zeros(20)]).astype(int)

        cal = _PlattCalibrator()
        cal.fit(x, y)

        out = cal.predict(np.linspace(0.0, 1.0, 10))
        # All outputs should be the empirical mean (0.5), not an
        # inverted curve.
        assert np.allclose(out, 0.5)

    def test_empty_input_handles_cleanly(self):
        """Zero rows → constant 0 predictor (the empirical mean)."""
        cal = _PlattCalibrator()
        cal.fit(np.array([]), np.array([]))
        out = cal.predict(np.array([0.1, 0.5, 0.9]))
        assert np.allclose(out, 0.0)


class TestTierCalibratorUsesPlatt:
    def test_fitted_curves_are_platt(self):
        """End-to-end: TierCalibrator.fit must populate per-bucket
        curves with _PlattCalibrator instances, not isotonic."""
        # Reuse the synthetic pool shape from test_calibrate_holdout
        rng = np.random.default_rng(2)
        rows_p, rows_a = [], []
        for pid in range(40):
            mlber = pid < 20
            for stage, lr, p in [
                ("Draft+0", 1, 0.30 if mlber else 0.20),
                ("Draft+1", 3, 0.45 if mlber else 0.25),
                ("Draft+2", 4, 0.55 if mlber else 0.22),
            ]:
                p_jit = float(np.clip(p + rng.normal(0, 0.02), 0.01, 0.99))
                rows_p.append({
                    "player_id": pid, "dev_stage": stage,
                    "p_mlber": p_jit, "p_star": p_jit * 0.4,
                })
                rows_a.append({
                    "player_id": pid, "dev_stage": stage,
                    "highest_level_rank": lr,
                    "is_mlber": mlber, "is_star": mlber,
                })

        preds = pd.DataFrame(rows_p)
        acts = pd.DataFrame(rows_a)

        cal = TierCalibrator()
        cal.fit(preds, acts)

        assert isinstance(cal.mlber, _PlattCalibrator)
        for bucket_cal in cal.mlber_by_bucket.values():
            assert isinstance(bucket_cal, _PlattCalibrator)

    def test_transform_no_plateau_via_tier_calibrator(self):
        """Going through transform_mlber on a dense raw grid must
        produce smooth output (no plateau clusters)."""
        rng = np.random.default_rng(3)
        n = 400
        rows_p, rows_a = [], []
        for i in range(n):
            mlber = bool(rng.uniform() < 0.4)
            base = 0.6 if mlber else 0.2
            raw = float(np.clip(base + rng.normal(0, 0.1), 0.01, 0.99))
            rows_p.append({
                "player_id": i, "dev_stage": "Draft+1",
                "p_mlber": raw, "p_star": raw * 0.3,
            })
            rows_a.append({
                "player_id": i, "dev_stage": "Draft+1",
                "highest_level_rank": 3,
                "is_mlber": mlber, "is_star": False,
            })

        cal = TierCalibrator()
        cal.fit(pd.DataFrame(rows_p), pd.DataFrame(rows_a))

        grid = np.linspace(0.05, 0.95, 200)
        out = np.array([cal.transform_mlber(float(p), level_rank=3)
                        for p in grid])
        # No giant plateau cluster — pure isotonic produces ≤7 unique
        # outputs in this regime; Platt produces ~200.
        n_unique = len(np.unique(np.round(out, 6)))
        assert n_unique > 100, \
            f"Plateau cluster detected through TierCalibrator: " \
            f"only {n_unique} unique outputs across grid of 200"
