"""Tier 8 — observed-outcome adjustment unit tests.

Covers the math in ``observed_outcome.py`` with synthetic likelihood
parameters so the assertions don't depend on the live DB. Integration
behavior against the real DB is exercised by ``test_smoke_app_data``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from diamond_projections.observed_outcome import (
    HITTER_STAT_KEYS,
    PITCHER_STAT_KEYS,
    ObservedOutcomeLikelihood,
    _TierGaussian,
)


def _hand_built_hitter_likelihood() -> ObservedOutcomeLikelihood:
    """Synthetic per-tier Gaussians tuned to roughly match the live fit
    on 2024 data (Bust wide & low, Elite tight & high). Keeps tests
    deterministic and DB-independent.
    """
    lk = ObservedOutcomeLikelihood(
        player_type="hitter",
        stat_keys=HITTER_STAT_KEYS,
    )
    lk.tier_params = {
        "Bust": _TierGaussian(
            n=1000,
            means={"war_per_pa": -0.01, "woba": 0.18, "k_pct": 0.34, "iso": 0.06},
            stds={"war_per_pa": 0.012, "woba": 0.14, "k_pct": 0.25, "iso": 0.08},
        ),
        "Platoon-Bench": _TierGaussian(
            n=300,
            means={"war_per_pa": 0.002, "woba": 0.30, "k_pct": 0.20, "iso": 0.13},
            stds={"war_per_pa": 0.002, "woba": 0.02, "k_pct": 0.06, "iso": 0.04},
        ),
        "Starter": _TierGaussian(
            n=200,
            means={"war_per_pa": 0.003, "woba": 0.31, "k_pct": 0.18, "iso": 0.14},
            stds={"war_per_pa": 0.001, "woba": 0.015, "k_pct": 0.06, "iso": 0.035},
        ),
        "All-Star": _TierGaussian(
            n=160,
            means={"war_per_pa": 0.004, "woba": 0.33, "k_pct": 0.20, "iso": 0.16},
            stds={"war_per_pa": 0.001, "woba": 0.015, "k_pct": 0.05, "iso": 0.034},
        ),
        "Elite": _TierGaussian(
            n=180,
            means={"war_per_pa": 0.0062, "woba": 0.35, "k_pct": 0.18, "iso": 0.19},
            stds={"war_per_pa": 0.002, "woba": 0.021, "k_pct": 0.05, "iso": 0.037},
        ),
    }
    lk.n_fit = 1840
    lk.fit_as_of_year = 2024
    return lk


def _hand_built_pitcher_likelihood() -> ObservedOutcomeLikelihood:
    lk = ObservedOutcomeLikelihood(
        player_type="pitcher",
        stat_keys=PITCHER_STAT_KEYS,
    )
    lk.tier_params = {
        "Bust": _TierGaussian(
            n=800,
            means={"war_per_ip": -0.01, "fip": 6.0, "k_pct": 0.14, "bb_pct": 0.11},
            stds={"war_per_ip": 0.05, "fip": 4.4, "k_pct": 0.075, "bb_pct": 0.07},
        ),
        "Platoon-Bench": _TierGaussian(
            n=450,
            means={"war_per_ip": 0.009, "fip": 4.25, "k_pct": 0.18, "bb_pct": 0.09},
            stds={"war_per_ip": 0.005, "fip": 0.5, "k_pct": 0.045, "bb_pct": 0.022},
        ),
        "Starter": _TierGaussian(
            n=300,
            means={"war_per_ip": 0.012, "fip": 3.9, "k_pct": 0.20, "bb_pct": 0.085},
            stds={"war_per_ip": 0.004, "fip": 0.42, "k_pct": 0.045, "bb_pct": 0.020},
        ),
        "All-Star": _TierGaussian(
            n=100,
            means={"war_per_ip": 0.015, "fip": 3.57, "k_pct": 0.22, "bb_pct": 0.078},
            stds={"war_per_ip": 0.005, "fip": 0.47, "k_pct": 0.047, "bb_pct": 0.020},
        ),
        "Elite": _TierGaussian(
            n=30,
            means={"war_per_ip": 0.017, "fip": 3.42, "k_pct": 0.24, "bb_pct": 0.073},
            stds={"war_per_ip": 0.006, "fip": 0.57, "k_pct": 0.066, "bb_pct": 0.016},
        ),
    }
    lk.n_fit = 1680
    lk.fit_as_of_year = 2024
    return lk


def _flat_prior() -> dict:
    return {
        "Elite": 0.05, "All-Star": 0.10, "Starter": 0.25,
        "Platoon-Bench": 0.20, "Bust": 0.40,
    }


# ---------------------------------------------------------------------------
# Likelihood math
# ---------------------------------------------------------------------------

class TestLogLikelihood:
    def test_returns_none_for_unfit_tier(self):
        lk = _hand_built_hitter_likelihood()
        del lk.tier_params["Elite"]
        assert lk.log_likelihood(
            {"war_per_pa": 0.006, "woba": 0.35, "k_pct": 0.18, "iso": 0.19},
            "Elite",
        ) is None

    def test_skips_missing_stat(self):
        """Missing stat = MCAR; the term is dropped from the sum.
        We don't impute or penalize."""
        lk = _hand_built_hitter_likelihood()
        full = lk.log_likelihood(
            {"war_per_pa": 0.006, "woba": 0.35, "k_pct": 0.18, "iso": 0.19},
            "Elite",
        )
        partial = lk.log_likelihood(
            {"war_per_pa": 0.006, "woba": 0.35, "k_pct": 0.18, "iso": None},
            "Elite",
        )
        assert full is not None and partial is not None
        # Both finite, neither NaN — the missing term simply doesn't
        # contribute. The two values aren't directly comparable
        # (different normalization across the dropped dimension); just
        # check we got real numbers back.
        assert math.isfinite(full)
        assert math.isfinite(partial)

    def test_at_mean_is_max(self):
        """Value AT the tier's mean produces a higher log-likelihood
        than values 2 std away (sanity check that our Gaussian is
        oriented correctly).
        """
        lk = _hand_built_hitter_likelihood()
        center = {"war_per_pa": 0.0062, "woba": 0.35, "k_pct": 0.18, "iso": 0.19}
        off = {"war_per_pa": 0.012, "woba": 0.40, "k_pct": 0.30, "iso": 0.30}
        assert lk.log_likelihood(center, "Elite") > lk.log_likelihood(off, "Elite")


# ---------------------------------------------------------------------------
# Posterior + Bayesian update
# ---------------------------------------------------------------------------

class TestPosterior:
    def test_zero_n_returns_prior(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        post = lk.posterior(prior, {"war_per_pa": 0.0062, "woba": 0.35,
                                     "k_pct": 0.18, "iso": 0.19},
                            n=0, n0=200)
        assert post == prior

    def test_high_n_pulls_toward_likelihood(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        # Elite-centered observed stats
        elite_stats = {"war_per_pa": 0.0062, "woba": 0.35,
                       "k_pct": 0.18, "iso": 0.19}
        weak = lk.posterior(prior, elite_stats, n=20, n0=200)
        strong = lk.posterior(prior, elite_stats, n=2000, n0=200)
        assert weak["Elite"] > prior["Elite"]
        assert strong["Elite"] > weak["Elite"]

    def test_zero_prior_stays_zero(self):
        """A tier with prior=0 cannot gain mass from the update."""
        lk = _hand_built_hitter_likelihood()
        prior = {"Elite": 0.0, "All-Star": 0.5, "Starter": 0.3,
                 "Platoon-Bench": 0.1, "Bust": 0.1}
        post = lk.posterior(prior, {"war_per_pa": 0.0062, "woba": 0.35,
                                     "k_pct": 0.18, "iso": 0.19},
                            n=500, n0=200)
        assert post["Elite"] == 0.0

    def test_normalization(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        post = lk.posterior(prior, {"war_per_pa": 0.005, "woba": 0.34,
                                     "k_pct": 0.18, "iso": 0.18},
                            n=400, n0=200)
        assert pytest.approx(sum(post.values()), abs=1e-9) == 1.0


# ---------------------------------------------------------------------------
# Hard floor + gate
# ---------------------------------------------------------------------------

class TestHardFloor:
    def test_pre_mlb_passthrough_hitter(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        post = lk.update_with_hard_floor(prior, {"mlb_pa": 0, "mlb_war": 0})
        assert post == prior

    def test_pre_mlb_passthrough_pitcher(self):
        lk = _hand_built_pitcher_likelihood()
        prior = _flat_prior()
        post = lk.update_with_hard_floor(prior, {"mlb_ip": 0, "mlb_war": 0})
        assert post == prior

    def test_volume_below_floor_no_zero(self):
        """500-PA-1.5-WAR doesn't cross the floor; Bust still has mass."""
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        stats = {"mlb_pa": 500, "mlb_war": 1.5, "war_per_pa": 0.003,
                 "woba": 0.31, "k_pct": 0.18, "iso": 0.14}
        post = lk.update_with_hard_floor(prior, stats)
        assert post["Bust"] > 0

    def test_floor_zeroes_bust_hitter(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        stats = {"mlb_pa": 600, "mlb_war": 3.0, "war_per_pa": 0.005,
                 "woba": 0.34, "k_pct": 0.20, "iso": 0.18}
        post = lk.update_with_hard_floor(prior, stats)
        assert post["Bust"] == 0.0
        assert pytest.approx(sum(post.values()), abs=1e-9) == 1.0

    def test_floor_zeroes_bust_pitcher(self):
        lk = _hand_built_pitcher_likelihood()
        prior = _flat_prior()
        stats = {"mlb_ip": 220, "mlb_war": 6.0, "war_per_ip": 0.030,
                 "fip": 2.5, "k_pct": 0.32, "bb_pct": 0.06}
        post = lk.update_with_hard_floor(prior, stats)
        assert post["Bust"] == 0.0
        assert post["Elite"] > post["All-Star"]  # Elite-shaped stats win

    def test_volume_above_war_below_no_zero(self):
        """700 PA but only 0.5 WAR — replacement-level career, NOT MLBer."""
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        stats = {"mlb_pa": 700, "mlb_war": 0.5, "war_per_pa": 0.0007,
                 "woba": 0.28, "k_pct": 0.22, "iso": 0.10}
        post = lk.update_with_hard_floor(prior, stats)
        assert post["Bust"] > 0


# ---------------------------------------------------------------------------
# Shrinkage behavior
# ---------------------------------------------------------------------------

class TestDegenerateInputs:
    """Defensive handling for pathological priors. Found in audit
    2026-05-05; without these guards the floor returned 100% Bust on a
    100%-Bust prior (p_mlber=0) instead of forcing p_mlber=1, NaN
    inputs propagated, and empty priors crashed in posterior()."""

    def test_floor_fires_against_100pct_bust_prior(self):
        """A pathological 100% Bust prior + a player who clearly hit
        the floor: post must zero Bust and distribute mass over the
        four MLBer tiers (uniform fallback since the prior gives no
        signal on the subtier)."""
        lk = _hand_built_hitter_likelihood()
        prior = {"Elite": 0.0, "All-Star": 0.0, "Starter": 0.0,
                 "Platoon-Bench": 0.0, "Bust": 1.0}
        stats = {"mlb_pa": 600, "mlb_war": 3.0, "war_per_pa": 0.005,
                 "woba": 0.32, "k_pct": 0.20, "iso": 0.15}
        post = lk.update_with_hard_floor(prior, stats)
        assert post["Bust"] == 0.0
        assert pytest.approx(1.0 - post["Bust"], abs=1e-9) == 1.0
        # Uniform over MLBer tiers
        for tier in ("Elite", "All-Star", "Starter", "Platoon-Bench"):
            assert pytest.approx(post[tier], abs=1e-9) == 0.25

    def test_nan_in_prior_returns_unchanged(self):
        """NaN in the prior must not propagate; pass through verbatim."""
        lk = _hand_built_hitter_likelihood()
        prior = {"Elite": float("nan"), "All-Star": 0.0, "Starter": 0.5,
                 "Platoon-Bench": 0.3, "Bust": 0.2}
        stats = {"mlb_pa": 450, "mlb_war": 1.5, "war_per_pa": 0.003,
                 "woba": 0.30, "k_pct": 0.20, "iso": 0.15}
        post = lk.update_with_hard_floor(prior, stats)
        assert math.isnan(post["Elite"])
        # Other entries must equal the prior — we passed through.
        assert post["Starter"] == 0.5
        assert post["Bust"] == 0.2

    def test_empty_prior_does_not_crash(self):
        lk = _hand_built_hitter_likelihood()
        stats = {"mlb_pa": 450, "mlb_war": 1.5, "war_per_pa": 0.003,
                 "woba": 0.30, "k_pct": 0.20, "iso": 0.15}
        # No floor fires here (war < 2), so the path is just posterior.
        assert lk.update_with_hard_floor({}, stats) == {}


class TestShrinkage:
    def test_n0_higher_means_smaller_update(self):
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        # Use mlb_pa >= soft gate (400 PA) so the Bayesian update
        # actually fires; below the gate it's skipped by design.
        elite = {"mlb_pa": 450, "mlb_war": 1.5, "war_per_pa": 0.006,
                 "woba": 0.35, "k_pct": 0.18, "iso": 0.19}
        soft = lk.update_with_hard_floor(prior, elite, n0=1000)
        firm = lk.update_with_hard_floor(prior, elite, n0=50)
        # Smaller n0 → stronger update → Elite mass moves further
        # from the prior; larger n0 → softer update.
        assert firm["Elite"] > soft["Elite"]
        assert soft["Elite"] > prior["Elite"]

    def test_below_soft_gate_floor_only(self):
        """Below the soft gate, only the hard floor fires; the
        Bayesian update is skipped regardless of rate stats."""
        lk = _hand_built_hitter_likelihood()
        prior = _flat_prior()
        # 100 PA is below the 400 PA soft gate. Even with elite-shaped
        # rate stats, the prior should pass through unchanged.
        elite_low_volume = {
            "mlb_pa": 100, "mlb_war": 0.8, "war_per_pa": 0.008,
            "woba": 0.36, "k_pct": 0.18, "iso": 0.20,
        }
        post = lk.update_with_hard_floor(prior, elite_low_volume)
        assert post == prior
