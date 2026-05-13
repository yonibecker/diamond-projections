"""Tests for the dev_stage picker used at projection time.

Covers the audit-fix-2026-05-12 selection rules:

1. Standard volume floor: highest-rank stage with total_pa ≥ 200 /
   total_ip ≥ 50.
2. Promotion-window override: a thin-sample (≥ 100 PA / 25 IP) stage
   at a HIGHER level than the volume-floor pick wins.
3. Fallback: when nothing clears the floor, pick the max-rank row.
"""

from __future__ import annotations

import pandas as pd
import pytest

from diamond_projections.app_data import (
    _is_promotion_stage,
    _is_trusted_stage,
    _latest_per_player,
    _pick_projection_row,
)


def _row(stage: str, rank: int, pa: float | None = None,
         ip: float | None = None, level: int | None = None,
         player_id: int = 1) -> pd.Series:
    """Build a minimal feature row for picker tests."""
    return pd.Series({
        "player_id": player_id,
        "dev_stage": stage,
        "dev_stage_rank": rank,
        "total_pa": pa,
        "total_ip": ip,
        "highest_level_rank": level,
    })


def _frame(rows: list[pd.Series]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestVolumeFloor:
    def test_passes_at_min_pa(self):
        row = _row("Draft+3", 4, pa=200.0)
        assert _is_trusted_stage(row)

    def test_passes_at_min_ip(self):
        row = _row("Draft+3", 4, ip=50.0)
        assert _is_trusted_stage(row)

    def test_fails_below_pa(self):
        row = _row("Draft+3", 4, pa=199.0)
        assert not _is_trusted_stage(row)

    def test_fails_below_ip(self):
        row = _row("Draft+3", 4, ip=49.0)
        assert not _is_trusted_stage(row)

    def test_nan_treated_as_missing(self):
        row = _row("Draft+3", 4, pa=float("nan"), ip=float("nan"))
        assert not _is_trusted_stage(row)


class TestPromotionStage:
    def test_promotion_higher_level_with_min_pa(self):
        # Comp prior trusted stage was A+ (level 3). Latest stage is
        # AA (level 4) with 100 PA — should count as promotion.
        row = _row("Draft+4", 5, pa=100.0, level=4)
        assert _is_promotion_stage(row, prior_max_level=3)

    def test_promotion_higher_level_with_min_ip(self):
        row = _row("Draft+4", 5, ip=25.0, level=4)
        assert _is_promotion_stage(row, prior_max_level=3)

    def test_same_level_no_promotion(self):
        # Latest stage at AA, prior trusted also AA → no promotion.
        row = _row("Draft+4", 5, pa=100.0, level=4)
        assert not _is_promotion_stage(row, prior_max_level=4)

    def test_below_promotion_floor(self):
        row = _row("Draft+4", 5, pa=99.0, level=4)
        assert not _is_promotion_stage(row, prior_max_level=3)


class TestPickProjectionRow:
    def test_picks_highest_rank_passing_floor(self):
        # Draft+0 thin, Draft+1 full, Draft+2 full at higher rank.
        # Should pick Draft+2.
        feats = _frame([
            _row("Draft+0", 1, pa=50.0, level=1),
            _row("Draft+1", 2, pa=300.0, level=2),
            _row("Draft+2", 3, pa=400.0, level=3),
        ])
        out = _pick_projection_row(feats)
        assert out["dev_stage"] == "Draft+2"

    def test_de_paula_case_promotion_wins(self):
        # Mirrors Josue De Paula 2026-05-12: prior A+ stall stages
        # with full PA, current AA with thin PA. Promotion rule
        # should pick the AA stage.
        feats = _frame([
            _row("Draft+0", 1, pa=200.0, level=1),  # Rookie
            _row("Draft+1", 2, pa=300.0, level=2),  # A
            _row("Draft+2", 3, pa=400.0, level=3),  # A+
            _row("Draft+3", 4, pa=425.0, level=3),  # A+ stall
            _row("Draft+4", 5, pa=147.0, level=4),  # AA promo (thin)
        ])
        out = _pick_projection_row(feats)
        assert out["dev_stage"] == "Draft+4"
        assert out["highest_level_rank"] == 4

    def test_mayer_case_no_promotion(self):
        # Mirrors Marcelo Mayer 2026-05-12: prior trusted stage was
        # already at MLB level. New thin MLB stage isn't a promotion
        # — pick the trusted Draft+4 stage.
        feats = _frame([
            _row("Draft+0", 1, pa=110.0, level=1),
            _row("Draft+1", 2, pa=400.0, level=2),
            _row("Draft+2", 3, pa=350.0, level=3),
            _row("Draft+3", 4, pa=525.0, level=4),
            _row("Draft+4", 5, pa=329.0, level=6),  # MLB, trusted
            _row("Draft+5+", 6, pa=121.0, level=6),  # MLB, thin
        ])
        out = _pick_projection_row(feats)
        assert out["dev_stage"] == "Draft+4"

    def test_fallback_when_no_stage_qualifies(self):
        # All thin samples — fall back to max-rank row.
        feats = _frame([
            _row("Draft+0", 1, pa=50.0, level=1),
            _row("Draft+1", 2, pa=80.0, level=2),
            _row("Draft+2", 3, pa=60.0, level=2),
        ])
        out = _pick_projection_row(feats)
        # Sorted descending by dev_stage_rank, fallback is the first
        # (max-rank) row.
        assert out["dev_stage"] == "Draft+2"

    def test_empty_frame_raises(self):
        with pytest.raises(ValueError):
            _pick_projection_row(pd.DataFrame())


class TestLatestPerPlayer:
    def test_vectorized_matches_per_player_pick(self):
        # Two players: one De-Paula-like (promotion), one Mayer-like
        # (no promotion). _latest_per_player should pick the same
        # rows _pick_projection_row would.
        feats = _frame([
            # Player 1 — De Paula case (promotion).
            _row("Draft+3", 4, pa=425.0, level=3, player_id=1),
            _row("Draft+4", 5, pa=147.0, level=4, player_id=1),
            # Player 2 — Mayer case (no promotion).
            _row("Draft+4", 5, pa=329.0, level=6, player_id=2),
            _row("Draft+5+", 6, pa=121.0, level=6, player_id=2),
        ])
        out = _latest_per_player(feats)
        out_by_pid = {int(r["player_id"]): r["dev_stage"]
                      for _, r in out.iterrows()}
        assert out_by_pid[1] == "Draft+4"   # De Paula picks AA promotion
        assert out_by_pid[2] == "Draft+4"   # Mayer keeps prior trusted

    def test_empty_returns_empty(self):
        out = _latest_per_player(pd.DataFrame())
        assert len(out) == 0
