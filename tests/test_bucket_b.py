"""Unit tests for Bucket B changes (WAR proxy, tier labels, headline,
park factors, self-comp exclusion)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diamond_projections.model import (
    CompModel,
    HITTER_COMP_FEATURES,
    PITCHER_COMP_FEATURES,
    TIER_CAREER_THRESHOLDS,
    TIER_PEAK_THRESHOLDS,
    headline,
    tier_from_outcome,
)
from diamond_projections.park_factors import park_factor, apply_park_factor


# ---------------------------------------------------------------------------
# Tier labels
# ---------------------------------------------------------------------------
class TestTierFromOutcome:
    def test_bust_for_non_mlber_with_no_peak(self):
        assert tier_from_outcome(False, 0.0, 0.0) == "Bust"

    def test_career_elite(self):
        assert tier_from_outcome(True, 32.0, 4.0) == "Elite"

    def test_peak_elite_overrides_low_career(self):
        # Player with a Cy Young-caliber peak but short career
        assert tier_from_outcome(True, 6.0, 6.0) == "Elite"

    def test_allstar_by_career(self):
        assert tier_from_outcome(True, 14.0, 3.0) == "All-Star"

    def test_allstar_by_peak(self):
        assert tier_from_outcome(True, 3.0, 4.5) == "All-Star"

    def test_starter_by_career(self):
        assert tier_from_outcome(True, 5.0, 2.0) == "Starter"

    def test_starter_by_peak(self):
        assert tier_from_outcome(True, 1.0, 3.0) == "Starter"

    def test_platoon_by_mlber_flag(self):
        # Someone with is_mlber set but low WAR — at least Platoon
        assert tier_from_outcome(True, 0.0, 0.0) == "Platoon-Bench"

    def test_platoon_by_small_career(self):
        assert tier_from_outcome(False, 0.6, 0.1) == "Platoon-Bench"


# ---------------------------------------------------------------------------
# Headline logic
# ---------------------------------------------------------------------------
class TestHeadline:
    def test_unlikely_mlber_when_mostly_bust(self):
        hl, tier = headline({
            "Elite": 0.0, "All-Star": 0.02, "Starter": 0.03,
            "Platoon-Bench": 0.10, "Bust": 0.85,
        })
        assert hl == "Unlikely MLBer"
        assert tier == "Bust"

    def test_likely_elite_with_strong_cumulative(self):
        hl, tier = headline({
            "Elite": 0.25, "All-Star": 0.15, "Starter": 0.10,
            "Platoon-Bench": 0.10, "Bust": 0.40,
        })
        assert hl == "Likely Elite"
        assert tier == "Elite"

    def test_possible_allstar_beats_modal_platoon(self):
        # Modal outcome is Platoon-Bench but cumulative P(All-Star+)
        # crosses the threshold — headline should be All-Star not Platoon
        hl, tier = headline({
            "Elite": 0.03, "All-Star": 0.12, "Starter": 0.15,
            "Platoon-Bench": 0.30, "Bust": 0.40,
        })
        assert tier == "All-Star"
        assert hl.endswith("All-Star")

    def test_possible_drops_when_bust_dominates(self):
        # Tier 6C #14: a 5% Elite chance with 77% Bust is not a
        # "Possible Elite" prospect — it's a Bust prospect with a
        # vanishing upside footnote. Headline must NOT advertise the
        # upside tier.
        hl, tier = headline({
            "Elite": 0.05, "All-Star": 0.05, "Starter": 0.06,
            "Platoon-Bench": 0.07, "Bust": 0.77,
        })
        assert "Possible" not in hl
        assert "Elite" not in hl
        # Cumulative P(MLBer)=0.23 still exceeds the 0.20 floor, so we
        # should land on "Potential MLBer", not "Unlikely MLBer".
        assert hl == "Potential MLBer"

    def test_probable_keeps_tier_but_adds_risky_when_bust_high(self):
        # P(Probable Elite) = P(Elite) >= 0.10. With Bust=0.66 (just
        # over the high-bust threshold), the headline keeps "Probable
        # Elite" but appends " · risky" so the contradiction surfaces.
        hl, tier = headline({
            "Elite": 0.12, "All-Star": 0.10, "Starter": 0.05,
            "Platoon-Bench": 0.07, "Bust": 0.66,
        })
        assert tier == "Elite"
        assert hl == "Probable Elite · risky"

    def test_possible_survives_when_bust_below_threshold(self):
        # Bust=0.60 is below 0.65, so "Possible Elite" is allowed.
        hl, tier = headline({
            "Elite": 0.06, "All-Star": 0.10, "Starter": 0.10,
            "Platoon-Bench": 0.14, "Bust": 0.60,
        })
        assert "Possible" in hl
        assert "Elite" in hl
        assert "risky" not in hl


# ---------------------------------------------------------------------------
# Park factors
# ---------------------------------------------------------------------------
class TestParkFactors:
    def test_coors_inflates(self):
        assert park_factor("Colorado Rockies") > 1.10

    def test_petco_deflates(self):
        assert park_factor("San Diego Padres") < 1.0

    def test_unknown_team_neutral(self):
        assert park_factor("Frontier League Florence Y'alls") == 1.0
        assert park_factor(None) == 1.0

    def test_apply_divides_by_park_factor(self):
        # Coors wOBA of .400 should be ~.339 park-neutral (>10% deflation)
        raw = 0.400
        neutral = apply_park_factor(raw, "Colorado Rockies")
        assert neutral < raw
        assert 0.33 < neutral < 0.36


# ---------------------------------------------------------------------------
# CompModel self-exclusion + all-NaN robustness
# ---------------------------------------------------------------------------
def _make_hitter_row(pid, stage="Draft+2", **overrides):
    row = {
        "player_id": pid,
        "dev_stage": stage,
        "dev_stage_rank": 2,
        "year": 2020,
        "is_mlber": False,
        "is_star": False,
        "career_war": 0.0,
        "peak_season_war": 0.0,
        "highest_level": "AAA",
        "tier": "Bust",
        # feature columns
        "milbe_woba": 0.330, "age_adjusted_milbe_woba": 0.330,
        "k_pct": 0.20, "bb_pct": 0.10,
        "injury_il_days_career": 0.0, "injury_il_count_career": 0.0,
        "iso": 0.150, "babip": 0.300, "hr_rate": 0.03,
        # Trajectory deltas (new in Tier 2) — NaN is fine, imputed at fit.
        "milbe_woba_delta": np.nan, "k_pct_delta": np.nan,
        "bb_pct_delta": np.nan,
        "age_vs_level": -1.0, "highest_level_rank": 5,
        "is_catcher": 0.0, "is_middle_if": 0.0,
        "is_corner": 0.0, "is_outfielder": 1.0,
        "height_inches": 72, "weight_lbs": 200,
        "is_international": 0.0,
        "fg_fv": np.nan, "pipeline_fv": np.nan, "fv_blend": np.nan,
        "hit_future": np.nan,
        "raw_future": np.nan, "game_future": np.nan,
        "spd_future": np.nan, "fld_future": np.nan,
        # Tier 6D #22 — signing_bonus_log added to comp distance.
        "signing_bonus_log": np.nan,
        # Step 1d — sample-size signal in comp distance.
        "sample_pa_log": 5.5,
        # Step 4 — defensive proxies in comp distance.
        "pos_def_value": 0.5,
        "position_stickiness": 1.0,
        # Phase C — age at first pro season.
        "signed_age": 22.0,
    }
    row.update(overrides)
    return row


class TestCompModel:
    def test_all_nan_columns_survive(self):
        # Pool rows all have fg_fv = NaN (simulating pre-2015 data)
        rows = [_make_hitter_row(i) for i in range(1, 30)]
        rows[0]["tier"] = "Starter"
        rows[0]["career_war"] = 5.0
        pool = pd.DataFrame(rows)

        model = CompModel("hitter")
        # Should not raise on all-NaN fg_fv column
        model.fit(pool)
        assert "Draft+2" in model.pool_scaled

    def test_self_comp_is_excluded(self):
        rows = [_make_hitter_row(i) for i in range(1, 30)]
        pool = pd.DataFrame(rows)
        model = CompModel("hitter")
        model.fit(pool)

        # Query for a player already in the pool — that row must NOT appear
        # in the returned comps
        query_row = pool.iloc[0]
        comps = model.find_comps(query_row, n_comps=5)
        assert not (comps["player_id"] == int(query_row["player_id"])).any()
