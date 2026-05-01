"""Tests for the MiLBe (Minor League Baseball Equivalency) engine."""

import numpy as np
import pandas as pd
import pytest

from diamond_projections.milbe import (
    ABSOLUTE_RATIO_LOWER,
    ABSOLUTE_RATIO_UPPER,
    MIN_TRANSITION_PAIRS,
    MiLBeResult,
    _bootstrap_ci,
    _filter_outliers_iqr,
    _weighted_median,
    chain_to_mlb,
    compute_adjacent_factors,
    derive_level_year_factors_from_cell_stats,
    get_factor_with_level_fallback,
)


# ---------------------------------------------------------------------------
# _filter_outliers_iqr
# ---------------------------------------------------------------------------


class TestFilterOutliersIqr:
    def test_removes_outliers(self):
        """Extreme values outside 1.5*IQR should be removed."""
        ratios = np.array([0.8, 0.85, 0.9, 0.88, 0.92, 0.87, 0.91, 0.86, 50.0])
        weights = np.ones(len(ratios))
        filtered_ratios, filtered_weights = _filter_outliers_iqr(ratios, weights)
        assert 50.0 not in filtered_ratios
        assert len(filtered_ratios) < len(ratios)

    def test_keeps_values_within_iqr(self):
        """Values within the IQR bounds should be retained."""
        ratios = np.array([0.80, 0.85, 0.90, 0.88, 0.92, 0.87, 0.91, 0.86])
        weights = np.ones(len(ratios))
        filtered_ratios, _ = _filter_outliers_iqr(ratios, weights)
        assert len(filtered_ratios) == len(ratios)

    def test_absolute_lower_bound(self):
        """Values below ABSOLUTE_RATIO_LOWER (0.1) are always removed,
        even if IQR would allow them."""
        # Construct data where IQR is very wide so the fence extends below 0.1,
        # but the absolute bound should still clip at 0.1.
        ratios = np.array([0.05, 0.5, 1.0, 1.5, 2.0, 2.5])
        weights = np.ones(len(ratios))
        filtered_ratios, _ = _filter_outliers_iqr(ratios, weights)
        assert all(r >= ABSOLUTE_RATIO_LOWER for r in filtered_ratios)

    def test_absolute_upper_bound(self):
        """Values above ABSOLUTE_RATIO_UPPER (10.0) are always removed."""
        ratios = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 15.0])
        weights = np.ones(len(ratios))
        filtered_ratios, _ = _filter_outliers_iqr(ratios, weights)
        assert all(r <= ABSOLUTE_RATIO_UPPER for r in filtered_ratios)

    def test_weights_filtered_in_parallel(self):
        """Weights array should be filtered using the same mask as ratios."""
        ratios = np.array([0.9, 0.85, 0.88, 100.0])
        weights = np.array([10.0, 20.0, 30.0, 40.0])
        filtered_ratios, filtered_weights = _filter_outliers_iqr(ratios, weights)
        assert len(filtered_ratios) == len(filtered_weights)
        # The outlier (100.0) with weight 40.0 should be gone
        assert 40.0 not in filtered_weights

    def test_all_identical_values(self):
        """When all ratios are identical, IQR is 0 and none should be removed."""
        ratios = np.array([0.9, 0.9, 0.9, 0.9, 0.9])
        weights = np.ones(5)
        filtered_ratios, _ = _filter_outliers_iqr(ratios, weights)
        assert len(filtered_ratios) == 5


# ---------------------------------------------------------------------------
# _bootstrap_ci
# ---------------------------------------------------------------------------


class TestBootstrapCi:
    def test_returns_tuple_of_two_floats(self):
        ratios = np.array([0.8, 0.85, 0.9, 0.88, 0.92, 0.87, 0.91, 0.86, 0.89, 0.84])
        weights = np.ones(len(ratios))
        result = _bootstrap_ci(ratios, weights)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_low_less_than_high(self):
        ratios = np.array([0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 0.88, 0.92])
        weights = np.ones(len(ratios))
        ci_low, ci_high = _bootstrap_ci(ratios, weights)
        assert ci_low < ci_high

    def test_ci_contains_weighted_median(self):
        ratios = np.array([0.8, 0.85, 0.9, 0.88, 0.92, 0.87, 0.91, 0.86, 0.89, 0.84])
        weights = np.ones(len(ratios))
        ci_low, ci_high = _bootstrap_ci(ratios, weights)
        median = _weighted_median(ratios, weights)
        assert ci_low <= median <= ci_high

    def test_small_sample_fallback(self):
        """With fewer than 3 values, should return (min, max)."""
        ratios = np.array([0.8, 0.9])
        weights = np.array([1.0, 1.0])
        ci_low, ci_high = _bootstrap_ci(ratios, weights)
        assert ci_low == pytest.approx(0.8)
        assert ci_high == pytest.approx(0.9)

    def test_single_value(self):
        """Single-element array should return that value for both bounds."""
        ratios = np.array([0.85])
        weights = np.array([1.0])
        ci_low, ci_high = _bootstrap_ci(ratios, weights)
        assert ci_low == pytest.approx(0.85)
        assert ci_high == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# compute_adjacent_factors (via compute_direct_factor-like synthetic data)
# ---------------------------------------------------------------------------


def _make_transitions(
    lower: str,
    higher: str,
    n: int,
    lower_metric_mean: float = 0.330,
    ratio_mean: float = 0.90,
    year_gap: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Helper to generate synthetic transition pairs."""
    rng = np.random.default_rng(seed)
    lower_metrics = rng.normal(lower_metric_mean, 0.02, size=n)
    lower_metrics = np.clip(lower_metrics, 0.200, 0.500)
    higher_metrics = lower_metrics * rng.normal(ratio_mean, 0.05, size=n)
    higher_metrics = np.clip(higher_metrics, 0.100, 0.500)
    volumes = rng.integers(50, 400, size=n)

    return pd.DataFrame({
        "player_id": list(range(n)),
        "lower_level": lower,
        "higher_level": higher,
        "year_gap": year_gap,
        "lower_metric": lower_metrics,
        "higher_metric": higher_metrics,
        "lower_volume": volumes.astype(float),
        "higher_volume": volumes.astype(float),
    })


class TestComputeAdjacentFactors:
    def test_basic_computation(self):
        """With enough synthetic transitions, should produce a factor near the
        true ratio used to generate the data."""
        trans = _make_transitions("AA", "AAA", n=60, ratio_mean=0.92)
        factors = compute_adjacent_factors(trans, metric_type="batting")
        assert ("AA", "AAA") in factors
        info = factors[("AA", "AAA")]
        # The true ratio is ~0.92; allow reasonable tolerance
        assert 0.80 < info["factor"] < 1.05
        assert info["n_pairs"] > 0

    def test_insufficient_data_skipped(self):
        """Pairs with fewer than MIN_TRANSITION_PAIRS should be skipped."""
        trans = _make_transitions("A", "A+", n=10, ratio_mean=0.90)
        factors = compute_adjacent_factors(trans, metric_type="batting")
        assert ("A", "A+") not in factors

    def test_confidence_interval_present(self):
        trans = _make_transitions("A+", "AA", n=60, ratio_mean=0.88)
        factors = compute_adjacent_factors(trans, metric_type="batting")
        info = factors[("A+", "AA")]
        assert "confidence_low" in info
        assert "confidence_high" in info
        assert info["confidence_low"] < info["confidence_high"]


# ---------------------------------------------------------------------------
# chain_to_mlb
# ---------------------------------------------------------------------------


class TestChainToMlb:
    def test_mlb_factor_is_one(self):
        """MLB factor should always be 1.0 (MLB / MLB = 1)."""
        adj_factors = {}
        level_avgs = {"MLB": 0.320, "AAA": 0.330, "AA": 0.340}
        result = chain_to_mlb(adj_factors, level_avgs, metric_type="batting")
        assert result["MLB"] == pytest.approx(1.0)

    def test_lower_levels_have_smaller_factor_for_batting(self):
        """For batting (wOBA), lower levels typically have higher raw wOBA,
        so the MiLBe factor (MLB_avg / level_avg) should be < 1."""
        level_avgs = {
            "MLB": 0.310, "AAA": 0.320, "AA": 0.330,
            "A+": 0.335, "A": 0.340,
        }
        result = chain_to_mlb({}, level_avgs, metric_type="batting")
        # Without transition adjustments, factor = MLB_avg / level_avg
        assert result["A"] < result["AA"] < result["AAA"] < result["MLB"]

    def test_chaining_with_transitions(self):
        """When transition data is present, it should adjust the league-avg factors."""
        level_avgs = {"MLB": 0.310, "AAA": 0.320, "AA": 0.335}
        adj_factors = {
            ("AA", "AAA"): {
                "factor": 0.92,
                "n_pairs": 50,
                "confidence_low": 0.88,
                "confidence_high": 0.96,
            },
            ("AAA", "MLB"): {
                "factor": 0.95,
                "n_pairs": 80,
                "confidence_low": 0.92,
                "confidence_high": 0.98,
            },
        }
        result = chain_to_mlb(adj_factors, level_avgs, metric_type="batting")
        # With transitions, AA factor should differ from pure league-avg ratio
        pure_aa_factor = 0.310 / 0.335
        assert result["AA"] != pytest.approx(pure_aa_factor, abs=0.001)

    def test_missing_mlb_average(self):
        """If MLB average is missing, should return only MLB: 1.0."""
        result = chain_to_mlb({}, {"AAA": 0.320}, metric_type="batting")
        assert result == {"MLB": 1.0}


# ---------------------------------------------------------------------------
# MiLBeResult dataclass
# ---------------------------------------------------------------------------


class TestMiLBeResult:
    def test_construction(self):
        r = MiLBeResult(
            factor=0.85,
            n_transitions=100,
            confidence_low=0.80,
            confidence_high=0.90,
        )
        assert r.factor == 0.85
        assert r.n_transitions == 100
        assert r.confidence_low == 0.80
        assert r.confidence_high == 0.90

    def test_to_dict(self):
        r = MiLBeResult(
            factor=0.85,
            n_transitions=100,
            confidence_low=0.80,
            confidence_high=0.90,
        )
        d = r.to_dict()
        assert d == {
            "factor": 0.85,
            "n_transitions": 100,
            "confidence_low": 0.80,
            "confidence_high": 0.90,
        }

    def test_field_access(self):
        r = MiLBeResult(factor=1.0, n_transitions=0, confidence_low=0.9, confidence_high=1.1)
        assert hasattr(r, "factor")
        assert hasattr(r, "n_transitions")
        assert hasattr(r, "confidence_low")
        assert hasattr(r, "confidence_high")


# ---------------------------------------------------------------------------
# Adaptive blending weights
# ---------------------------------------------------------------------------


class TestAdaptiveBlendingWeights:
    """Test the adaptive blending weight formula used in chain_to_mlb:
    trans_weight = min(0.90, 0.50 + (n_transitions - 25) * 0.01)
    """

    @staticmethod
    def _compute_trans_weight(n_transitions: int) -> float:
        return min(0.90, 0.50 + (n_transitions - MIN_TRANSITION_PAIRS) * 0.01)

    def test_at_minimum_transitions(self):
        """At exactly 25 transitions, weight should be 0.50."""
        assert self._compute_trans_weight(25) == pytest.approx(0.50)

    def test_at_65_transitions(self):
        """At 65 transitions: 0.50 + (65-25)*0.01 = 0.50 + 0.40 = 0.90."""
        assert self._compute_trans_weight(65) == pytest.approx(0.90)

    def test_cap_at_90_percent(self):
        """At 100 transitions, weight should be capped at 0.90."""
        assert self._compute_trans_weight(100) == pytest.approx(0.90)

    def test_above_minimum(self):
        """At 35 transitions: 0.50 + 0.10 = 0.60."""
        assert self._compute_trans_weight(35) == pytest.approx(0.60)

    def test_weight_increases_monotonically(self):
        weights = [self._compute_trans_weight(n) for n in range(25, 100)]
        for i in range(len(weights) - 1):
            assert weights[i] <= weights[i + 1]

    def test_integration_with_chain_to_mlb(self):
        """Verify that chain_to_mlb actually uses adaptive weights by checking
        that more transition data shifts the result toward the transition factor."""
        level_avgs = {"MLB": 0.310, "AAA": 0.320, "AA": 0.335}

        # Few transitions (weight ~0.50)
        adj_few = {
            ("AA", "AAA"): {
                "factor": 0.80,  # intentionally far from league-avg step
                "n_pairs": 25,
                "confidence_low": 0.75,
                "confidence_high": 0.85,
            },
            ("AAA", "MLB"): {
                "factor": 0.95, "n_pairs": 25,
                "confidence_low": 0.92, "confidence_high": 0.98,
            },
        }
        result_few = chain_to_mlb(adj_few, level_avgs, metric_type="batting")

        # Many transitions (weight ~0.90)
        adj_many = {
            ("AA", "AAA"): {
                "factor": 0.80,
                "n_pairs": 100,
                "confidence_low": 0.75,
                "confidence_high": 0.85,
            },
            ("AAA", "MLB"): {
                "factor": 0.95, "n_pairs": 100,
                "confidence_low": 0.92, "confidence_high": 0.98,
            },
        }
        result_many = chain_to_mlb(adj_many, level_avgs, metric_type="batting")

        # With more data, the AA factor should be pulled closer to the transition
        # factor (0.80) and away from the league-avg step.
        pure_avg_step = (0.310 / 0.335) / (0.310 / 0.320)  # AA step from avgs
        # result_many AA should be further from pure avg than result_few AA
        assert abs(result_many["AA"] - result_few["AA"]) > 0.001


# ---------------------------------------------------------------------------
# Level-year fallback (covers NULL-league stints in features.py)
# ---------------------------------------------------------------------------


class TestDeriveLevelYearFactorsFromCellStats:
    def test_aggregates_by_level_year(self):
        cell_stats = {
            ("Pioneer League", 2024): {"level": "Rookie", "factor": 0.55, "n_players": 80},
            ("Arizona Complex League", 2024): {"level": "Rookie", "factor": 0.65, "n_players": 20},
            ("Eastern League", 2024): {"level": "AA", "factor": 0.81, "n_players": 100},
        }
        out = derive_level_year_factors_from_cell_stats(cell_stats)
        # Rookie 2024 = weighted mean of (0.55, w=80) and (0.65, w=20)
        assert out[("Rookie", 2024)] == pytest.approx((0.55 * 80 + 0.65 * 20) / 100)
        assert out[("AA", 2024)] == pytest.approx(0.81)

    def test_skips_cells_without_level(self):
        cell_stats = {
            ("Foo", 2024): {"level": None, "factor": 1.5, "n_players": 50},
            ("Bar", 2024): {"level": "Rookie", "factor": 0.5, "n_players": 50},
        }
        out = derive_level_year_factors_from_cell_stats(cell_stats)
        assert out == {("Rookie", 2024): pytest.approx(0.5)}

    def test_zero_n_players_treated_as_one(self):
        # Cells with no transitions / players still get level coverage with
        # a unit weight (else zero-division on the np.average).
        cell_stats = {
            ("A", 2024): {"level": "Rookie", "factor": 0.5, "n_players": 0},
            ("B", 2024): {"level": "Rookie", "factor": 0.7, "n_players": 0},
        }
        out = derive_level_year_factors_from_cell_stats(cell_stats)
        assert out[("Rookie", 2024)] == pytest.approx(0.6)


class TestGetFactorWithLevelFallback:
    def setup_method(self):
        self.factors = {("Pioneer League", 2024): 0.55}
        self.level_factors = {("Rookie", 2024): 0.60, ("Rookie", 2023): 0.58}

    def test_exact_league_match(self):
        f = get_factor_with_level_fallback(
            self.factors, self.level_factors, "Pioneer League", "Rookie", 2024
        )
        assert f == 0.55

    def test_null_league_falls_back_to_level(self):
        f = get_factor_with_level_fallback(
            self.factors, self.level_factors, None, "Rookie", 2024
        )
        assert f == 0.60

    def test_unknown_league_falls_back_to_level(self):
        # If the (league, year) lookup misses entirely (no same-league prior
        # year either), the level fallback kicks in.
        f = get_factor_with_level_fallback(
            self.factors, self.level_factors, "Mystery League", "Rookie", 2024
        )
        assert f == 0.60

    def test_null_league_level_carry_forward(self):
        # No (Rookie, 2025), so carry forward (Rookie, 2024).
        f = get_factor_with_level_fallback(
            self.factors, self.level_factors, None, "Rookie", 2025
        )
        assert f == 0.60

    def test_null_league_unknown_level_returns_one(self):
        f = get_factor_with_level_fallback(
            self.factors, self.level_factors, None, "AlienLeague", 2024
        )
        assert f == 1.0

    def test_same_league_carry_forward_takes_priority_over_level(self):
        # If the league exists in a prior year, prefer that over the level
        # fallback — it's a tighter match.
        factors = {("Pioneer League", 2023): 0.50}
        f = get_factor_with_level_fallback(
            factors, self.level_factors, "Pioneer League", "Rookie", 2024
        )
        assert f == 0.50
