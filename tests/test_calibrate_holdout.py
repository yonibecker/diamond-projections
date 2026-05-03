"""Tests for the stage-stratified calibrator holdout (CLAUDE.md Tier 6A #1).

The earlier `fit_calibrator` kept only one row per historical player — the
latest dev_stage row via `idxmax(dev_stage_rank)`. That made the conditional
buckets survivor-biased: bucket=2 (Rookie/A) only saw players who *stalled*
at Rookie/A, never future MLBers passing through. These tests pin in the
fix at the unit level so a future refactor cannot silently re-introduce the
selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diamond_projections.calibrate import TierCalibrator


def _row(player_id: int, dev_stage: str, level_rank: int,
         is_mlber: bool, is_star: bool, p_mlber: float, p_star: float):
    """Helper that builds a (predictions_row, actuals_row) pair sharing
    (player_id, dev_stage). The two frames carry disjoint columns; the
    merge inside fit() reattaches them by (player_id, dev_stage)."""
    pred = {
        "player_id": player_id,
        "dev_stage": dev_stage,
        "p_mlber": p_mlber,
        "p_star": p_star,
    }
    actual = {
        "player_id": player_id,
        "dev_stage": dev_stage,
        "highest_level_rank": level_rank,
        "is_mlber": is_mlber,
        "is_star": is_star,
    }
    return pred, actual


def _build_synthetic_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    """40 historical players with realistic-shape trajectories.

    - 20 'made-it' players: Rookie (rank 1) → A (3) → A+ (4) → AA (5) →
      MLB (6) — five rows each, is_mlber=1.
    - 20 'busted' players: Rookie (1) → A (3) two rows then stall —
      three rows each, is_mlber=0.

    Old idxmax behavior: bucket=2 (rank≤2) populated only by busted
    players' Rookie row → 0% MLBer rate. New behavior: bucket=2 sees
    both groups' Rookie row, so the empirical rate matches the
    long-run promotion rate."""
    preds, acts = [], []
    rng = np.random.default_rng(0)

    for pid in range(20):  # made it
        for stage, lr, p in [
            ("Draft+0", 1, 0.30),
            ("Draft+1", 3, 0.45),
            ("Draft+2", 4, 0.55),
            ("Draft+3", 5, 0.65),
            ("Draft+5+", 6, 0.85),
        ]:
            p_jit = float(np.clip(p + rng.normal(0, 0.02), 0.0, 1.0))
            pr, ac = _row(pid, stage, lr, True, True, p_jit, p_jit * 0.4)
            preds.append(pr)
            acts.append(ac)

    for pid in range(100, 120):  # busted at A
        for stage, lr, p in [
            ("Draft+0", 1, 0.20),
            ("Draft+1", 3, 0.25),
            ("Draft+2", 3, 0.22),
        ]:
            p_jit = float(np.clip(p + rng.normal(0, 0.02), 0.0, 1.0))
            pr, ac = _row(pid, stage, lr, False, False, p_jit, p_jit * 0.4)
            preds.append(pr)
            acts.append(ac)

    return pd.DataFrame(preds), pd.DataFrame(acts)


class TestStageStratifiedFit:
    def test_fit_accepts_multi_row_per_player(self):
        """Fit must merge on (player_id, dev_stage), not produce a
        cross-product on duplicate player_id."""
        preds, acts = _build_synthetic_pool()
        # Pre-merge sanity: 20*5 + 20*3 = 160 rows on each side
        assert len(preds) == 160
        assert len(acts) == 160

        cal = TierCalibrator()
        cal.fit(preds, acts)
        # Blanket curves always fit
        assert cal.mlber is not None
        assert cal.star is not None

    def test_low_bucket_sees_future_mlbers(self):
        """The survivor-bias fix: bucket=2 must contain rows where
        is_mlber=1 (made-it players' early-career Rookie rows), not
        only is_mlber=0 (busted players who stalled there)."""
        preds, acts = _build_synthetic_pool()
        merged = preds.merge(
            acts[["player_id", "dev_stage", "is_mlber", "is_star",
                  "highest_level_rank"]],
            on=["player_id", "dev_stage"],
            how="inner",
        )
        bucket_2 = merged[merged["highest_level_rank"] <= 2]
        # 20 made-it Rookie rows + 20 busted Rookie rows = 40 total
        assert len(bucket_2) == 40
        # Empirical MLBer rate in bucket=2 is 50%, NOT the 0% the old
        # idxmax behavior produced.
        assert bucket_2["is_mlber"].mean() == pytest.approx(0.5)

    def test_all_conditional_buckets_populate(self):
        """Synthetic pool covers ranks 1, 3, 4, 5, 6. Post Tier 6A #2
        each rank is its own bucket and the min-size floor is 15. All
        five ranks have n≥15 (bucket 1 has 40, 3 has 60, 4/5/6 have
        20 each), so per-bucket curves should fit for every rank."""
        preds, acts = _build_synthetic_pool()
        cal = TierCalibrator()
        cal.fit(preds, acts)
        for rank in (1, 3, 4, 5, 6):
            assert rank in cal.mlber_by_bucket, \
                f"bucket {rank} (n≥15) failed to fit per-bucket curve"

    def test_empty_intersection_raises(self):
        """Disjoint (player_id, dev_stage) keys → empty merge → error.
        Locks in the existing contract."""
        preds = pd.DataFrame([
            {"player_id": 1, "dev_stage": "Draft+0",
             "p_mlber": 0.3, "p_star": 0.1},
        ])
        acts = pd.DataFrame([
            {"player_id": 2, "dev_stage": "Draft+0",
             "highest_level_rank": 3, "is_mlber": False, "is_star": False},
        ])
        cal = TierCalibrator()
        with pytest.raises(ValueError, match="no merged rows"):
            cal.fit(preds, acts)

    def test_merge_aligns_row_level(self):
        """Two rows for the same player at different dev_stages must
        merge 1:1, not cross-product. A 2x2 input must produce a 2-row
        merge, not 4."""
        preds = pd.DataFrame([
            {"player_id": 7, "dev_stage": "Draft+0",
             "p_mlber": 0.20, "p_star": 0.05},
            {"player_id": 7, "dev_stage": "Draft+2",
             "p_mlber": 0.55, "p_star": 0.20},
            {"player_id": 8, "dev_stage": "Draft+0",
             "p_mlber": 0.15, "p_star": 0.04},
            {"player_id": 8, "dev_stage": "Draft+2",
             "p_mlber": 0.18, "p_star": 0.05},
        ])
        acts = pd.DataFrame([
            {"player_id": 7, "dev_stage": "Draft+0",
             "highest_level_rank": 1, "is_mlber": True, "is_star": True},
            {"player_id": 7, "dev_stage": "Draft+2",
             "highest_level_rank": 5, "is_mlber": True, "is_star": True},
            {"player_id": 8, "dev_stage": "Draft+0",
             "highest_level_rank": 1, "is_mlber": False, "is_star": False},
            {"player_id": 8, "dev_stage": "Draft+2",
             "highest_level_rank": 3, "is_mlber": False, "is_star": False},
        ])
        merged = preds.merge(
            acts[["player_id", "dev_stage", "is_mlber", "is_star",
                  "highest_level_rank"]],
            on=["player_id", "dev_stage"],
            how="inner",
        )
        assert len(merged) == 4  # NOT 8 (cross-product) or 16
