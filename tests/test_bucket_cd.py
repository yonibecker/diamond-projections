"""Tests for Bucket C + D additions and the phase-A/B model refinements
made while building the card:

- Hitter/pitcher tier-threshold split
- Empirical-Bayes shrinkage of tier-conditional WAR
- Age-adjusted career WAR
- Cohort drift (cross-stage delta) surfaced on card
- History (run-over-run snapshot append + delta readback)
- Ensemble GBM blending math (pure function)
- Affiliate → parent resolver

Imports only the functions themselves where possible; full end-to-end
card rendering is not in scope here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Tier thresholds (hitter vs pitcher split)
# ---------------------------------------------------------------------------
class TestHitterPitcherTierSplit:
    def test_pitcher_gets_lower_elite_thresholds(self):
        from diamond_projections.model import tier_from_outcome
        # 22 career WAR / 5.1 peak:
        # - Hitter: below Elite (25 / 5.5 needed) → All-Star
        # - Pitcher: above Elite (20 / 5.0 needed) → Elite
        assert tier_from_outcome(True, 22.0, 5.1, player_type="hitter") == "All-Star"
        assert tier_from_outcome(True, 22.0, 5.1, player_type="pitcher") == "Elite"

    def test_hitter_all_star_boundary(self):
        from diamond_projections.model import tier_from_outcome
        assert tier_from_outcome(True, 11.9, 3.9, player_type="hitter") == "Starter"
        assert tier_from_outcome(True, 12.0, 0.0, player_type="hitter") == "All-Star"
        assert tier_from_outcome(True, 0.0, 4.0, player_type="hitter") == "All-Star"

    def test_pitcher_all_star_boundary(self):
        from diamond_projections.model import tier_from_outcome
        assert tier_from_outcome(True, 9.9, 3.7, player_type="pitcher") == "Starter"
        assert tier_from_outcome(True, 10.0, 0.0, player_type="pitcher") == "All-Star"
        assert tier_from_outcome(True, 0.0, 3.8, player_type="pitcher") == "All-Star"


# ---------------------------------------------------------------------------
# Empirical-Bayes shrinkage (integration with CompModel.project)
# ---------------------------------------------------------------------------
def _make_pool(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "dev_stage": "Draft+2", "dev_stage_rank": 2, "year": 2020,
        "is_mlber": False, "is_star": False, "career_war": 0.0,
        "peak_season_war": 0.0, "highest_level": "AAA",
        "milbe_woba": 0.320, "age_adjusted_milbe_woba": 0.320,
        "k_pct": 0.20, "bb_pct": 0.08,
        "injury_il_days_career": 0.0, "injury_il_count_career": 0.0,
        "iso": 0.150, "babip": 0.300, "hr_rate": 0.03,
        # Trajectory deltas added in Tier 2 — NaN imputed at fit.
        "milbe_woba_delta": np.nan,
        "k_pct_delta": np.nan,
        "bb_pct_delta": np.nan,
        "age_vs_level": -1.0, "highest_level_rank": 5,
        "is_catcher": 0.0, "is_middle_if": 0.0,
        "is_corner": 0.0, "is_outfielder": 1.0,
        "height_inches": 72, "weight_lbs": 200, "is_international": 0.0,
        "fg_fv": np.nan, "pipeline_fv": np.nan, "fv_blend": np.nan,
        "hit_future": np.nan, "raw_future": np.nan,
        "game_future": np.nan, "spd_future": np.nan, "fld_future": np.nan,
        # Tier 6D #22 — signing_bonus_log added to comp distance.
        "signing_bonus_log": np.nan,
        # Step 1d / Step 4 — sample-size + defensive proxies.
        "sample_pa_log": 5.5,
        "pos_def_value": 0.5,
        "position_stickiness": 1.0,
        # Phase C — age at first pro season.
        "signed_age": 22.0,
        "tier": "Platoon-Bench",
    }
    out = []
    for i, r in enumerate(rows):
        d = dict(defaults)
        d["player_id"] = i + 1
        d.update(r)
        out.append(d)
    return pd.DataFrame(out)


class TestEBShrinkage:
    def test_elite_floor_shrunk_toward_lower_tiers(self):
        """When the Elite pool is thin (few comps) AND the lower-tier
        mean is meaningfully lower, EB shrinkage pulls the Elite
        estimate downward."""
        from diamond_projections.model import CompModel
        # Mix: 3 Elite (70 WAR), 10 All-Star (15 WAR), 10 Starter (5 WAR),
        # 7 Bust (0 WAR). All-Star+ mean = 27.7; Elite alone = 70.
        rows = [{"career_war": 70.0, "tier": "Elite"} for _ in range(3)]
        rows += [{"career_war": 15.0, "tier": "All-Star"} for _ in range(10)]
        rows += [{"career_war": 5.0, "tier": "Starter"} for _ in range(10)]
        rows += [{"career_war": 0.0, "tier": "Bust"} for _ in range(7)]
        pool = _make_pool(rows)

        model = CompModel("hitter")
        model.fit(pool)
        proj = model.project(pool.iloc[-1], n_comps=30, age_adjust=False)
        cond = proj.get("tier_conditional_war", {})
        # Elite floor should be shrunk below raw 70 toward All-Star+ (~28).
        elite_career = cond.get("Elite", {}).get("career")
        assert elite_career is not None
        assert elite_career < 70.0, (
            f"expected shrinkage below 70, got {elite_career}"
        )

    def test_tier_conditional_has_all_floors(self):
        from diamond_projections.model import CompModel
        rows = [{"career_war": 10.0, "tier": "Starter",
                 "is_mlber": True} for _ in range(30)]
        pool = _make_pool(rows)
        model = CompModel("hitter")
        model.fit(pool)
        proj = model.project(pool.iloc[-1], n_comps=30, age_adjust=False)
        cond = proj.get("tier_conditional_war", {})
        for floor in ("Platoon-Bench", "Starter", "All-Star", "Elite"):
            assert floor in cond
            assert "career" in cond[floor] and "peak" in cond[floor]


# ---------------------------------------------------------------------------
# Age adjustment
# ---------------------------------------------------------------------------
class TestAgeAdjustment:
    def test_old_mlber_gets_smaller_projection(self):
        """A 25yo and a 30yo with identical features should project
        DIFFERENT career WARs — the older player gets a smaller
        number because more of his career is already in the past."""
        from diamond_projections.model import CompModel
        rows = [{"career_war": 30.0, "peak_season_war": 5.0,
                 "tier": "Elite", "is_mlber": True}
                for _ in range(15)]
        rows += [{"career_war": 0.0, "tier": "Bust"} for _ in range(15)]
        pool = _make_pool(rows)
        model = CompModel("hitter")
        model.fit(pool)

        # Two players with same features except age
        young = pool.iloc[-1].copy(); young["age"] = 22
        old   = pool.iloc[-1].copy(); old["age"] = 30
        p_young = model.project(young, n_comps=30, age_adjust=True)
        p_old   = model.project(old, n_comps=30, age_adjust=True)
        assert p_young["projected_career_war"] > p_old["projected_career_war"]


# ---------------------------------------------------------------------------
# History — round-trip append and readback
# ---------------------------------------------------------------------------
class TestHistory:
    def test_append_and_previous(self, tmp_path, monkeypatch):
        import diamond_projections.history as h
        hp = tmp_path / "hist.jsonl"
        monkeypatch.setattr(h, "HISTORY_PATH", hp)

        # Initial snapshot on day 1
        h.append_snapshot(123, {
            "projected_career_war": 10.0,
            "projected_peak_war": 3.0,
            "headline_tier": "Starter",
        }, run_date="2026-01-01")
        # Day 2 — bigger number
        h.append_snapshot(123, {
            "projected_career_war": 15.0,
            "projected_peak_war": 3.5,
            "headline_tier": "All-Star",
        }, run_date="2026-04-21")

        # Read back delta (called on 2026-04-21, so "previous" is 2026-01-01)
        prev = h.previous_snapshot(123, before_date="2026-04-21")
        assert prev is not None
        assert prev["career_war"] == 10.0

        # Delta against a "current" projection
        d = h.run_over_run_delta(123, {
            "projected_career_war": 18.0, "projected_peak_war": 4.2,
        })
        assert d is not None
        assert abs(d["delta_career_war"] - 8.0) < 0.01  # 18 - 10


# ---------------------------------------------------------------------------
# Cumulative-probability headline (regression)
# ---------------------------------------------------------------------------
class TestHeadlineCumulative:
    def test_returns_tuple_text_tier(self):
        from diamond_projections.model import headline
        out = headline({"Elite": 0.22, "All-Star": 0.18,
                        "Starter": 0.15, "Platoon-Bench": 0.15, "Bust": 0.30})
        assert isinstance(out, tuple) and len(out) == 2
        text, tier = out
        assert tier == "Elite"
        assert "Likely" in text or "Probable" in text


# ---------------------------------------------------------------------------
# Affiliate resolver
# ---------------------------------------------------------------------------
class TestAffiliateResolver:
    def test_parent_mlb_club_passes_through(self):
        from diamond_projections.images import resolve_parent_team
        assert resolve_parent_team("Boston Red Sox") == "Boston Red Sox"

    def test_aa_affiliate_resolves_to_parent(self):
        from diamond_projections.images import resolve_parent_team
        assert resolve_parent_team("Portland Sea Dogs") == "Boston Red Sox"
        assert resolve_parent_team("San Antonio Missions") == "San Diego Padres"

    def test_high_a_affiliate_resolves(self):
        from diamond_projections.images import resolve_parent_team
        assert resolve_parent_team("Great Lakes Loons") == "Los Angeles Dodgers"
        assert resolve_parent_team("Lehigh Valley IronPigs") == "Philadelphia Phillies"

    def test_unknown_team_returns_none(self):
        from diamond_projections.images import resolve_parent_team
        assert resolve_parent_team("Independence Bay Mudcats") is None


# ---------------------------------------------------------------------------
# Model version hash
# ---------------------------------------------------------------------------
class TestModelVersionHash:
    def test_differs_per_player_type(self):
        from diamond_projections.model import model_version_hash
        h = model_version_hash("hitter")
        p = model_version_hash("pitcher")
        assert h != p
        assert len(h) == 8 and len(p) == 8
