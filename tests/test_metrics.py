"""Tests for the metrics calculation module."""

import pytest

from diamond_projections.metrics import (
    BattingLine,
    PitchingLine,
    calc_bb_pct,
    calc_fip,
    calc_k_minus_bb_pct,
    calc_k_pct,
    calc_woba,
    calc_wrc_plus,
    FIP_CONSTANT,
    LG_WOBA,
    WOBA_WEIGHTS,
)


class TestCalcWoba:
    def test_basic_calculation(self):
        bl = BattingLine(
            pa=500, ab=450, hits=130, doubles=25, triples=3,
            home_runs=20, walks=40, strikeouts=100, hbp=10,
        )
        woba = calc_woba(bl)
        assert woba is not None
        assert 0.200 < woba < 0.500

    def test_zero_pa_returns_none(self):
        bl = BattingLine(
            pa=0, ab=0, hits=0, doubles=0, triples=0,
            home_runs=0, walks=0, strikeouts=0, hbp=0,
        )
        assert calc_woba(bl) is None

    def test_all_walks(self):
        bl = BattingLine(
            pa=100, ab=0, hits=0, doubles=0, triples=0,
            home_runs=0, walks=100, strikeouts=0, hbp=0,
        )
        woba = calc_woba(bl)
        assert woba == pytest.approx(WOBA_WEIGHTS["bb"], abs=0.001)

    def test_all_home_runs(self):
        bl = BattingLine(
            pa=100, ab=100, hits=100, doubles=0, triples=0,
            home_runs=100, walks=0, strikeouts=0, hbp=0,
        )
        woba = calc_woba(bl)
        assert woba == pytest.approx(WOBA_WEIGHTS["hr"], abs=0.001)

    def test_singles_property(self):
        bl = BattingLine(
            pa=100, ab=90, hits=30, doubles=5, triples=2,
            home_runs=3, walks=8, strikeouts=20, hbp=2,
        )
        assert bl.singles == 30 - 5 - 2 - 3  # 20

    def test_league_average_range(self):
        """A typical MLB line should produce wOBA near league average."""
        bl = BattingLine(
            pa=600, ab=540, hits=145, doubles=30, triples=3,
            home_runs=18, walks=50, strikeouts=130, hbp=10,
        )
        woba = calc_woba(bl)
        assert 0.290 < woba < 0.340


class TestCalcWrcPlus:
    def test_league_average_is_100(self):
        wrc = calc_wrc_plus(LG_WOBA, LG_WOBA)
        assert wrc == pytest.approx(100.0, abs=0.1)

    def test_above_average(self):
        wrc = calc_wrc_plus(0.380, LG_WOBA)
        assert wrc > 100

    def test_below_average(self):
        wrc = calc_wrc_plus(0.250, LG_WOBA)
        assert wrc < 100

    def test_zero_lg_woba(self):
        assert calc_wrc_plus(0.310, 0.0) is None


class TestCalcFip:
    def test_basic_calculation(self):
        pl = PitchingLine(
            ip=180.0, hits_allowed=150, earned_runs=70,
            walks=50, strikeouts=180, home_runs_allowed=20,
        )
        fip = calc_fip(pl)
        assert fip is not None
        assert 2.0 < fip < 6.0

    def test_zero_ip_returns_none(self):
        pl = PitchingLine(
            ip=0, hits_allowed=0, earned_runs=0,
            walks=0, strikeouts=0, home_runs_allowed=0,
        )
        assert calc_fip(pl) is None

    def test_dominant_pitcher(self):
        pl = PitchingLine(
            ip=200.0, hits_allowed=120, earned_runs=40,
            walks=30, strikeouts=250, home_runs_allowed=10,
        )
        fip = calc_fip(pl)
        assert fip < 3.0

    def test_bad_pitcher(self):
        pl = PitchingLine(
            ip=100.0, hits_allowed=120, earned_runs=70,
            walks=60, strikeouts=50, home_runs_allowed=20,
        )
        fip = calc_fip(pl)
        assert fip > 5.0


class TestRateStats:
    def test_k_pct(self):
        assert calc_k_pct(25, 100) == pytest.approx(0.25)

    def test_k_pct_zero(self):
        assert calc_k_pct(0, 0) is None

    def test_bb_pct(self):
        assert calc_bb_pct(10, 100) == pytest.approx(0.10)

    def test_bb_pct_zero(self):
        assert calc_bb_pct(0, 0) is None

    def test_k_minus_bb_pct(self):
        assert calc_k_minus_bb_pct(25, 10, 100) == pytest.approx(0.15)

    def test_k_minus_bb_pct_zero(self):
        assert calc_k_minus_bb_pct(0, 0, 0) is None
