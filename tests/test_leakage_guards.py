"""Guards for two leakage vectors in the projection model:

- Outcome columns (is_mlber, career_war, ...) must never appear in a
  model's feature allowlist, or the label leaks into the KNN distance.
  `features.OUTCOME_COLUMNS` is the single source of truth; `CompModel.fit`
  asserts no overlap.
- Walk-forward validation's pool must exclude drafts whose careers are
  still mid-arc. `validate._fit_temporal_pool` now folds a maturity buffer
  into `max_draft_year`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from unittest.mock import MagicMock

from diamond_projections.features import (
    OUTCOME_COLUMNS,
    features_only,
    outcomes_only,
)
from diamond_projections.model import (
    CompModel,
    HITTER_COMP_FEATURES,
    PITCHER_COMP_FEATURES,
)
from diamond_projections import validate as validate_mod
from diamond_projections.milbe import (
    DIRECTION_BALANCE_CAP,
    _balance_direction_weights,
    _build_transition_equations,
    load_batting_seasons_by_league,
    load_pitching_seasons_by_league,
)


class TestOutcomeColumnSeparation:
    def test_hitter_allowlist_has_no_outcomes(self):
        leaked = set(HITTER_COMP_FEATURES) & OUTCOME_COLUMNS
        assert not leaked, f"Outcome columns in hitter allowlist: {leaked}"

    def test_pitcher_allowlist_has_no_outcomes(self):
        leaked = set(PITCHER_COMP_FEATURES) & OUTCOME_COLUMNS
        assert not leaked, f"Outcome columns in pitcher allowlist: {leaked}"

    def test_features_only_strips_outcomes(self):
        df = pd.DataFrame([
            {"player_id": 1, "dev_stage": "Draft+2",
             "milbe_woba": 0.34, "k_pct": 0.22,
             "is_mlber": True, "career_war": 12.3,
             "peak_season_war": 3.1, "has_outcome": True},
        ])
        stripped = features_only(df)
        assert "milbe_woba" in stripped.columns
        assert "k_pct" in stripped.columns
        assert "player_id" in stripped.columns
        for c in OUTCOME_COLUMNS:
            assert c not in stripped.columns

    def test_outcomes_only_keeps_outcomes_and_keys(self):
        df = pd.DataFrame([
            {"player_id": 1, "dev_stage": "Draft+2",
             "milbe_woba": 0.34, "is_mlber": True, "career_war": 12.3},
        ])
        outs = outcomes_only(df)
        assert "player_id" in outs.columns
        assert "dev_stage" in outs.columns
        assert "is_mlber" in outs.columns
        assert "career_war" in outs.columns
        assert "milbe_woba" not in outs.columns

    def test_compmodel_fit_rejects_leaked_allowlist(self, monkeypatch):
        model = CompModel("hitter")
        model.feature_cols = HITTER_COMP_FEATURES + ["is_mlber"]
        pool = pd.DataFrame([
            {"dev_stage": "Draft+2", **{c: 0.0 for c in model.feature_cols},
             "is_mlber": True, "career_war": 10.0, "peak_season_war": 2.0,
             "player_id": 1, "year": 2015, "is_star": False,
             "highest_level": "MLB", "highest_level_rank": 6, "tier": "Starter"},
        ])
        with pytest.raises(ValueError, match="Outcome columns present"):
            model.fit(pool)


class TestWalkForwardMaturity:
    def test_maturity_buffer_is_positive(self):
        assert validate_mod.MATURITY_YEARS > 0

    def test_effective_max_draft_is_capped_by_maturity(self, monkeypatch, caplog):
        """When the user asks to train through a recent year but data only
        runs to `data_max`, effective_max_draft must be pulled back to
        `data_max - maturity`."""
        # Build a minimal features frame; we only care that `year.max()`
        # and `effective_draft_year` let the function run end-to-end.
        features = pd.DataFrame([
            {"player_id": 1, "effective_draft_year": 2012,
             "dev_stage": "Draft+5+", "year": 2020,
             "has_outcome": True, "is_mlber": True,
             "career_war": 15.0, "peak_season_war": 3.5,
             "highest_level_rank": 6},
        ])

        captured = {}

        def fake_pool(features_df, **kwargs):
            captured.update(kwargs)
            return pd.DataFrame()

        monkeypatch.setattr(validate_mod, "build_historical_pool", fake_pool)

        # Ask to train through 2024 with maturity=10 and data only to 2020.
        # Effective max draft should be min(2024, 2020-10) = 2010.
        validate_mod._fit_temporal_pool(
            features, max_year=2024, maturity_years=10,
        )
        assert captured["max_draft_year"] == 2010

    def test_user_cutoff_wins_when_more_restrictive(self, monkeypatch):
        features = pd.DataFrame([
            {"player_id": 1, "effective_draft_year": 2008,
             "dev_stage": "Draft+5+", "year": 2026,
             "has_outcome": True, "is_mlber": True,
             "career_war": 15.0, "peak_season_war": 3.5,
             "highest_level_rank": 6},
        ])
        captured = {}

        def fake_pool(features_df, **kwargs):
            captured.update(kwargs)
            return pd.DataFrame()

        monkeypatch.setattr(validate_mod, "build_historical_pool", fake_pool)

        # User asks for 2010, maturity buffer would permit 2016 (2026-10).
        # min(2010, 2016) = 2010 — user's tighter cutoff wins.
        validate_mod._fit_temporal_pool(
            features, max_year=2010, maturity_years=10,
        )
        assert captured["max_draft_year"] == 2010


class TestMilbeAsOfYearFreeze:
    """Guards the MiLBe factor freeze. Without `as_of_year`, the WLS solve
    uses every season in the DB — so the factor applied to a 2023 Low-A
    prospect was fit partly on that prospect's own season. Walk-forward
    validation calls the loader with `as_of_year=train_until` to simulate
    what we would have known at that cutoff."""

    def test_batting_loader_filters_by_as_of_year(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        load_batting_seasons_by_league(session, as_of_year=2015)
        stmt = session.execute.call_args[0][0]
        sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "seasons.year <=" in sql
        assert "2015" in sql

    def test_pitching_loader_filters_by_as_of_year(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        load_pitching_seasons_by_league(session, as_of_year=2015)
        stmt = session.execute.call_args[0][0]
        sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "seasons.year <=" in sql
        assert "2015" in sql

    def test_loaders_unfiltered_when_no_as_of(self):
        session = MagicMock()
        session.execute.return_value.all.return_value = []
        load_batting_seasons_by_league(session, as_of_year=None)
        stmt = session.execute.call_args[0][0]
        sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "seasons.year <=" not in sql

    def test_validate_uses_frozen_features(self, monkeypatch):
        """When `freeze_factors=True` (the default), validate_model should
        rebuild features with as-of-year factors instead of reading the
        cached DB factors."""
        calls = {"engine": 0, "build_h": 0, "cached_build_h": 0}

        def fake_engine(as_of_year=None, **kwargs):
            calls["engine"] += 1
            calls["as_of_year"] = as_of_year
            return {"batting_factors": {("Foo", 2010): 1.0},
                    "pitching_factors": {}}

        def fake_build_h(batting_factors=None, use_cache=False,
                         force_rebuild=False, persist_cache=True, **_):
            if batting_factors is not None:
                calls["build_h"] += 1
                calls["passed_factors"] = batting_factors
                calls["persist_cache"] = persist_cache
            else:
                calls["cached_build_h"] += 1
            return pd.DataFrame({"year": [2015], "effective_draft_year": [2010],
                                 "has_outcome": [False]})

        def fake_build_p(**_):
            return pd.DataFrame({"year": [2015], "effective_draft_year": [2010],
                                 "has_outcome": [False]})

        def fake_pool(*args, **kwargs):
            return pd.DataFrame()  # empty → validate_model returns early

        monkeypatch.setattr(validate_mod, "run_league_season_engine",
                            fake_engine)
        monkeypatch.setattr(validate_mod, "build_hitter_features",
                            fake_build_h)
        monkeypatch.setattr(validate_mod, "build_pitcher_features",
                            fake_build_p)
        monkeypatch.setattr(validate_mod, "build_historical_pool",
                            fake_pool)

        result = validate_mod.validate_model(
            player_type="hitter", train_until=2015, holdout_years=4,
            freeze_factors=True,
        )
        assert "error" in result  # empty pool is expected
        assert calls["engine"] == 1
        assert calls["as_of_year"] == 2015
        assert calls["build_h"] == 1
        assert calls["cached_build_h"] == 0
        assert calls["passed_factors"] == {("Foo", 2010): 1.0}
        # Regression: frozen features must not pollute the shared cache.
        assert calls["persist_cache"] is False

    def test_validate_without_freeze_uses_cache(self, monkeypatch):
        """Opt-out path: `freeze_factors=False` must skip the engine call
        and use the DB-cached features, preserving the old behavior for
        A/B comparison."""
        calls = {"engine": 0, "build_h": 0, "build_h_cached": 0}

        def fake_engine(**kwargs):
            calls["engine"] += 1
            return {"batting_factors": {}, "pitching_factors": {}}

        def fake_build_h(batting_factors=None, use_cache=False,
                         force_rebuild=False, persist_cache=True, **_):
            if use_cache:
                calls["build_h_cached"] += 1
            else:
                calls["build_h"] += 1
            return pd.DataFrame({"year": [2015], "effective_draft_year": [2010],
                                 "has_outcome": [False]})

        def fake_pool(*args, **kwargs):
            return pd.DataFrame()

        monkeypatch.setattr(validate_mod, "run_league_season_engine",
                            fake_engine)
        monkeypatch.setattr(validate_mod, "build_hitter_features",
                            fake_build_h)
        monkeypatch.setattr(validate_mod, "build_historical_pool",
                            fake_pool)

        validate_mod.validate_model(
            player_type="hitter", train_until=2015, holdout_years=4,
            freeze_factors=False,
        )
        assert calls["engine"] == 0
        assert calls["build_h_cached"] == 1
        assert calls["build_h"] == 0


class TestDirectionBalance:
    """Survivorship fix: the symmetric WLS fit is effectively promotion-only
    at low-level edges (Rookie→A: ~32:1 promo:demo). Upweighting the
    minority direction per edge restores balance. These tests verify the
    mechanics — not the resulting factor direction, which is an emergent
    property of the full solve and tracked by hand-run diagnostics."""

    def _mk_agg(self):
        """Synthetic agg DataFrame with 3 promo and 1 demo transition at
        the Rookie→A edge, same league-year pairs both directions."""
        return pd.DataFrame([
            # Player 1: promoted Rookie 2020 -> A 2021
            {"player_id": 1, "year": 2020, "league": "GCL", "level": "Rookie",
             "woba": 0.350, "pa": 200},
            {"player_id": 1, "year": 2021, "league": "SAL", "level": "A",
             "woba": 0.300, "pa": 300},
            # Player 2: promoted Rookie 2020 -> A 2021
            {"player_id": 2, "year": 2020, "league": "GCL", "level": "Rookie",
             "woba": 0.340, "pa": 180},
            {"player_id": 2, "year": 2021, "league": "SAL", "level": "A",
             "woba": 0.290, "pa": 280},
            # Player 3: promoted Rookie 2020 -> A 2021
            {"player_id": 3, "year": 2020, "league": "GCL", "level": "Rookie",
             "woba": 0.360, "pa": 220},
            {"player_id": 3, "year": 2021, "league": "SAL", "level": "A",
             "woba": 0.310, "pa": 350},
            # Player 4: demoted A 2020 -> Rookie 2021
            {"player_id": 4, "year": 2020, "league": "SAL", "level": "A",
             "woba": 0.260, "pa": 200},
            {"player_id": 4, "year": 2021, "league": "GCL", "level": "Rookie",
             "woba": 0.380, "pa": 150},
        ])

    def test_build_equations_tags_direction_and_edge(self):
        agg = self._mk_agg()
        eqs = _build_transition_equations(agg, "woba", "pa")
        assert "direction" in eqs.columns
        assert "edge" in eqs.columns
        promos = eqs[eqs["direction"] == "promotion"]
        demos = eqs[eqs["direction"] == "demotion"]
        assert len(promos) == 3
        assert len(demos) == 1
        assert (promos["edge"] == "Rookie->A").all()
        assert (demos["edge"] == "Rookie->A").all()

    def test_balance_upweights_minority_direction(self):
        agg = self._mk_agg()
        eqs = _build_transition_equations(agg, "woba", "pa")
        w_promo_total = eqs[eqs["direction"] == "promotion"]["weight"].sum()
        w_demo_total = eqs[eqs["direction"] == "demotion"]["weight"].sum()
        assert w_promo_total > w_demo_total  # pre-balance imbalance

        balanced = _balance_direction_weights(eqs)
        w_promo_new = balanced[balanced["direction"] == "promotion"]["weight"].sum()
        w_demo_new = balanced[balanced["direction"] == "demotion"]["weight"].sum()
        # Promotions unchanged (majority)
        assert abs(w_promo_new - w_promo_total) < 1e-9
        # Demotions upweighted, but capped
        assert w_demo_new > w_demo_total
        expected_mult = min(DIRECTION_BALANCE_CAP, w_promo_total / w_demo_total)
        assert abs(w_demo_new - w_demo_total * expected_mult) < 1e-6

    def test_balance_respects_cap(self):
        # 1 demo vs ~100 equivalent-weight promos → raw multiplier > CAP.
        rows = [
            {"player_id": i, "year": 2020, "league": "GCL", "level": "Rookie",
             "woba": 0.340, "pa": 500}
            for i in range(1, 101)
        ]
        rows += [
            {"player_id": i, "year": 2021, "league": "SAL", "level": "A",
             "woba": 0.290, "pa": 500}
            for i in range(1, 101)
        ]
        # Single demotion
        rows += [
            {"player_id": 999, "year": 2020, "league": "SAL", "level": "A",
             "woba": 0.260, "pa": 300},
            {"player_id": 999, "year": 2021, "league": "GCL", "level": "Rookie",
             "woba": 0.380, "pa": 200},
        ]
        agg = pd.DataFrame(rows)
        eqs = _build_transition_equations(agg, "woba", "pa")
        balanced = _balance_direction_weights(eqs)
        demo_mult = (
            balanced[balanced["direction"] == "demotion"]["weight"].iloc[0]
            / eqs[eqs["direction"] == "demotion"]["weight"].iloc[0]
        )
        assert demo_mult == pytest.approx(DIRECTION_BALANCE_CAP, abs=1e-6)

    def test_balance_no_op_when_directions_even(self):
        # Equal promo and demo volume at the same edge → no rebalance.
        rows = []
        for i in range(1, 4):
            rows += [
                {"player_id": i, "year": 2020, "league": "GCL", "level": "Rookie",
                 "woba": 0.340, "pa": 200},
                {"player_id": i, "year": 2021, "league": "SAL", "level": "A",
                 "woba": 0.290, "pa": 200},
            ]
        for i in range(4, 7):
            rows += [
                {"player_id": i, "year": 2020, "league": "SAL", "level": "A",
                 "woba": 0.260, "pa": 200},
                {"player_id": i, "year": 2021, "league": "GCL", "level": "Rookie",
                 "woba": 0.380, "pa": 200},
            ]
        agg = pd.DataFrame(rows)
        eqs = _build_transition_equations(agg, "woba", "pa")
        balanced = _balance_direction_weights(eqs)
        # All multipliers should be 1.0
        assert (balanced["weight"].values == eqs["weight"].values).all()
