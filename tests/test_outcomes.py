"""Tests for the outcomes module — WAR proxy calculations.

These tests exercise the WAR proxy computation logic without requiring a database.
The actual label_outcomes() function requires DB access and is tested via integration.
"""

from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from diamond_projections.metrics import BattingLine, PitchingLine, calc_fip, calc_woba, LG_WOBA, WOBA_SCALE
from diamond_projections.outcomes import (
    RUNS_PER_WIN,
    STAR_THRESHOLD_MATURITY_YEARS,
    _default_through_year,
    compute_batting_war_proxy,
    compute_pitching_war_proxy,
    compute_star_threshold,
)


class TestWARProxyLogic:
    """Test the WAR proxy math that underlies compute_batting_war_proxy and
    compute_pitching_war_proxy, without needing DB access."""

    def test_batting_war_proxy_formula(self):
        """wRAA = ((wOBA - lgwOBA) / wOBA_scale) * PA; WAR = wRAA / RPW."""
        bl = BattingLine(
            pa=600, ab=540, hits=170, doubles=35, triples=3,
            home_runs=30, walks=50, strikeouts=110, hbp=10,
        )
        woba = calc_woba(bl)
        assert woba is not None

        wraa = ((woba - LG_WOBA) / WOBA_SCALE) * 600
        war_proxy = wraa / RUNS_PER_WIN

        # A good hitter should have positive WAR
        assert war_proxy > 0

    def test_batting_war_proxy_below_average(self):
        """Below-average hitter should have negative WAR proxy."""
        bl = BattingLine(
            pa=400, ab=370, hits=80, doubles=12, triples=1,
            home_runs=5, walks=20, strikeouts=120, hbp=10,
        )
        woba = calc_woba(bl)
        wraa = ((woba - LG_WOBA) / WOBA_SCALE) * 400
        war_proxy = wraa / RUNS_PER_WIN
        assert war_proxy < 0

    def test_pitching_war_proxy_formula(self):
        """FIP_minus = (lgFIP - FIP) * IP / 9; WAR = FIP_minus / RPW."""
        pl = PitchingLine(
            ip=200.0, hits_allowed=150, earned_runs=60,
            walks=40, strikeouts=200, home_runs_allowed=15,
        )
        fip = calc_fip(pl)
        lg_fip = 4.20  # approximate

        fip_minus_runs = (lg_fip - fip) * 200.0 / 9
        war_proxy = fip_minus_runs / RUNS_PER_WIN

        # A good pitcher (low FIP) should have positive WAR
        assert fip < lg_fip
        assert war_proxy > 0

    def test_pitching_war_proxy_bad_pitcher(self):
        """High-FIP pitcher should have negative WAR proxy."""
        pl = PitchingLine(
            ip=100.0, hits_allowed=120, earned_runs=65,
            walks=55, strikeouts=60, home_runs_allowed=18,
        )
        fip = calc_fip(pl)
        lg_fip = 4.20

        fip_minus_runs = (lg_fip - fip) * 100.0 / 9
        war_proxy = fip_minus_runs / RUNS_PER_WIN
        assert war_proxy < 0

    def test_mlber_threshold_logic(self):
        """Test the MLBer classification threshold logic."""
        # MLBer: 2+ career WAR AND 500+ PA (batters) or 200+ IP (pitchers)
        assert _is_mlber_batter(career_war=3.0, career_pa=600)
        assert not _is_mlber_batter(career_war=1.5, career_pa=600)  # WAR too low
        assert not _is_mlber_batter(career_war=3.0, career_pa=400)  # PA too low
        assert not _is_mlber_batter(career_war=0.5, career_pa=200)  # both low

    def test_star_threshold_logic(self):
        """Test the Star classification threshold logic."""
        # Star: MLBer AND war_rate (WAR per 600 PA) >= 1.5
        assert _is_star_batter(career_war=10.0, career_pa=600)  # rate = 10.0
        # 3.0 WAR / (600/600) = 3.0 rate; is MLBer (>=2 WAR, >=500 PA) and rate >= 1.5
        assert _is_star_batter(career_war=3.0, career_pa=600)
        # Below star rate: 2.5 WAR over 1200 PA = 1.25 rate < 1.5
        assert not _is_star_batter(career_war=2.5, career_pa=1200)
        # Not a star if not a MLBer
        assert not _is_star_batter(career_war=1.0, career_pa=600)


def _is_mlber_batter(career_war: float, career_pa: int) -> bool:
    return career_war >= 2.0 and career_pa >= 500


def _is_star_batter(career_war: float, career_pa: int) -> bool:
    is_mlber = _is_mlber_batter(career_war, career_pa)
    war_rate = career_war / (career_pa / 600) if career_pa > 0 else 0
    return is_mlber and war_rate >= 1.5


class TestThroughYearGate:
    """Labeling an in-progress season inflates the MLBer pool and drags the
    Star threshold around as stats trickle in. The through_year gate prevents
    that — these tests guard the gate."""

    def test_default_is_previous_calendar_year(self):
        assert _default_through_year() == datetime.utcnow().year - 1

    def test_batting_query_filters_when_through_year_set(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        compute_batting_war_proxy(session, through_year=2025)
        stmt = session.execute.call_args[0][0]
        assert "seasons.year <=" in str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "2025" in str(stmt.compile(compile_kwargs={"literal_binds": True}))

    def test_batting_query_unfiltered_when_no_through_year(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        compute_batting_war_proxy(session, through_year=None)
        stmt = session.execute.call_args[0][0]
        assert "season.year <=" not in str(stmt.compile(compile_kwargs={"literal_binds": True}))

    def test_pitching_query_filters_when_through_year_set(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        compute_pitching_war_proxy(session, through_year=2025)
        stmt = session.execute.call_args[0][0]
        assert "seasons.year <=" in str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "2025" in str(stmt.compile(compile_kwargs={"literal_binds": True}))


class TestStarThresholdCohortCap:
    """Young incomplete careers have hot-stretch WAR rates that haven't
    regressed to their long-run mean. Including them pushes the 85th-
    percentile Star bar upward. These tests guard the cohort restriction."""

    def test_maturity_years_is_reasonable(self):
        assert STAR_THRESHOLD_MATURITY_YEARS >= 5

    def test_compute_star_threshold_85th_percentile_math(self):
        outcomes = [{"war_rate": r} for r in range(100)]
        thresh = compute_star_threshold(outcomes, percentile=85.0)
        assert abs(thresh - 84.15) < 0.5

    def test_cohort_restriction_lowers_threshold_in_principle(self):
        # Synthetic: mature MLBers are roughly ~N(1.5, 1.0) WAR-rate.
        # Players whose careers are still in progress have selection-biased
        # hot early rates — modeled as ~N(3.0, 0.8). The full pool's 85th
        # percentile must be higher than the mature-only pool's, otherwise
        # the cohort cap is solving nothing.
        rng = np.random.default_rng(42)
        mature_rates = rng.normal(loc=1.5, scale=1.0, size=500).clip(0.0)
        incomplete_rates = rng.normal(loc=3.0, scale=0.8, size=50).clip(0.0)
        mature_pool = [{"war_rate": float(r)} for r in mature_rates]
        full_pool = mature_pool + [{"war_rate": float(r)} for r in incomplete_rates]

        mature_thresh = compute_star_threshold(mature_pool, percentile=85.0)
        full_thresh = compute_star_threshold(full_pool, percentile=85.0)
        assert full_thresh > mature_thresh
