"""Tests for the MLB comp model stack: ingest parsing, pool construction
(features as-of, censoring, debut filter), the kNN model (gated features,
self-exclusion, trajectory output) and the Marcel-WAR baseline.

Everything runs on synthetic frames — no DB, no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diamond_projections import mlb_features as mf
from diamond_projections.mlb_ingest import (
    baseball_ip_to_true,
    parse_fg_batting,
    parse_fg_pitching,
    parse_oaa_csv,
)
from diamond_projections.mlb_model import MLBCompModel, project_frame
from diamond_projections.validate_mlb import MarcelWAR, _metrics


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _bat_row(fg_id, year, age, pa=500, war=2.0, pos="SS", mlbam=None):
    return dict(fg_id=fg_id, mlbam_id=mlbam or fg_id + 1000, year=year,
                name=f"P{fg_id}", team="X", age=age, position=pos, g=120,
                pa=pa, war=war, wrc_plus=100 + 10 * war, woba=0.32,
                k_pct=0.2, bb_pct=0.08, iso=0.15, babip=0.3,
                batting_runs=war * 5, baserunning_runs=0.0,
                fielding_runs=1.0, positional_runs=2.0, framing_runs=None)


def _pit_row(fg_id, year, age, ip=150.0, war=2.0, gs=25):
    return dict(fg_id=fg_id, mlbam_id=fg_id + 1000, year=year, name=f"P{fg_id}",
                team="X", age=age, g=30, gs=gs, ip=ip, tbf=int(ip * 4.2),
                war=war, fip=4.0, fip_minus=100 - 5 * war, era=4.0,
                k_pct=0.22, bb_pct=0.08, hr9=1.1)


def _no_pit():
    return pd.DataFrame(columns=list(_pit_row(0, 0, 0)))


def _empty_side():
    return {k: pd.DataFrame(columns=["mlbam_id", "year"]) for k in
            ("oaa", "injury", "sc_bat", "sc_pit")}


@pytest.fixture
def synth():
    """60 hitters with varied careers, 1996-2020, plus one pre-1995 debut."""
    rng = np.random.default_rng(0)
    bat = []
    for fg in range(1, 61):
        start = 1996 + fg % 10
        length = 3 + fg % 12
        talent = rng.normal(2.0, 1.5)
        for i in range(length):
            y = start + i
            if y > 2020:
                break
            bat.append(_bat_row(fg, y, 23 + i, pa=550, war=talent - 0.1 * i,
                                pos=["SS", "1B", "CF", "C"][fg % 4]))
    # pre-1995 debut — must be excluded from the pool entirely
    for i, y in enumerate(range(1990, 2000)):
        bat.append(_bat_row(999, y, 25 + i))
    bat = pd.DataFrame(bat)
    pit = pd.DataFrame([_pit_row(500, 2000, 25), _pit_row(500, 2001, 26)])
    return bat, pit


# ---------------------------------------------------------------------------
# Ingest parsing
# ---------------------------------------------------------------------------

class TestIngestParsing:
    def test_ip_notation(self):
        assert baseball_ip_to_true("253.2") == pytest.approx(253 + 2 / 3)
        assert baseball_ip_to_true(10.1) == pytest.approx(10 + 1 / 3)
        assert baseball_ip_to_true(None) is None

    def test_parse_fg_batting(self):
        rows = [{"playerid": "1875", "xMLBAMID": 285078, "PlayerName": "Josh Hamilton",
                 "TeamNameAbb": "TEX", "Age": 29.0, "position": "OF", "G": 133,
                 "PA": 571, "WAR": 8.4, "wRC+": 175.0, "wOBA": 0.445, "K%": 0.17,
                 "BB%": 0.075, "ISO": 0.27, "BABIP": 0.39, "Batting": 50.0,
                 "BaseRunning": 1.0, "Fielding": 10.9, "Positional": -4.9,
                 "CFraming": None},
                {"playerid": None}]
        out = parse_fg_batting(rows, 2010)
        assert len(out) == 1
        r = out[0]
        assert r["fg_id"] == 1875 and r["mlbam_id"] == 285078 and r["year"] == 2010
        assert r["war"] == pytest.approx(8.4) and r["fielding_runs"] == pytest.approx(10.9)
        assert r["framing_runs"] is None

    def test_parse_fg_pitching_converts_ip(self):
        out = parse_fg_pitching([{"playerid": 1, "IP": "253.2", "WAR": 8.4,
                                  "FIP-": 60, "GS": 35, "G": 35}], 1996)
        assert out[0]["ip"] == pytest.approx(253.6667, abs=1e-3)
        assert out[0]["fip_minus"] == 60

    def test_parse_oaa_csv_handles_bom(self):
        text = ('﻿"last_name, first_name","player_id","display_team_name","year",'
                '"primary_pos_formatted","fielding_runs_prevented","outs_above_average"\n'
                '"Abreu, José","547989","White Sox","","1B","-2",-3\n')
        out = parse_oaa_csv(text, 2018)
        assert out == [dict(mlbam_id=547989, year=2018, name="Abreu, José",
                            position="1B", oaa=-3.0, fielding_runs_prevented=-2.0)]


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------

class TestPool:
    def test_position_group(self):
        assert mf.position_group("2B/SS") == "MI"
        assert mf.position_group("C") == "C"
        assert mf.position_group("1B/OF") == "CI"
        assert mf.position_group("RF") == "OF"
        assert mf.position_group(None) == "UT"

    def test_pre_1995_debut_excluded(self, synth):
        bat, pit = synth
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=_empty_side())
        assert 999 not in set(pool["fg_id"])
        assert pool["debut_year"].min() >= mf.POOL_MIN_DEBUT

    def test_features_only_use_past(self, synth):
        """Changing a future season must not change any feature of an earlier anchor."""
        bat, pit = synth
        base = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=_empty_side())
        bat2 = bat.copy()
        future = (bat2["fg_id"] == 5) & (bat2["year"] > 2002)
        bat2.loc[future, ["war", "wrc_plus", "pa"]] = [50.0, 300.0, 700]
        alt = mf.build_mlb_pool("hitter", 2020, bat=bat2, pit=pit, side=_empty_side())
        a = base[(base.fg_id == 5) & (base.anchor_year == 2002)][mf.HITTER_FEATURES]
        b = alt[(alt.fg_id == 5) & (alt.anchor_year == 2002)][mf.HITTER_FEATURES]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))

    def test_censoring_active_player(self):
        bat = pd.DataFrame([_bat_row(1, y, 25 + y - 2010) for y in range(2010, 2016)])
        pool = mf.build_mlb_pool("hitter", 2015, bat=bat, pit=_no_pit(),
                                 side=_empty_side())
        r = pool[pool.anchor_year == 2013].iloc[0]
        assert not r["retired"]
        assert r["war_y1"] == pytest.approx(2.0) and r["war_y2"] == pytest.approx(2.0)
        assert np.isnan(r["war_y3"])          # 2016 not observable at data_through=2015
        assert not r["next3_observed"] and np.isnan(r["next3_war"])
        assert not r["roc_observed"]

    def test_retired_player_tail_is_zero(self):
        bat = pd.DataFrame([_bat_row(1, y, 25 + y - 2005, war=3.0) for y in range(2005, 2010)])
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=_no_pit(),
                                 side=_empty_side())
        r = pool[pool.anchor_year == 2007].iloc[0]
        assert r["retired"] and r["roc_observed"]
        assert r["roc_war"] == pytest.approx(6.0)     # 2008 + 2009
        assert r["war_y5"] == 0.0 and r["played_y5"] == 0.0

    def test_gap_season_is_zero_not_missing(self):
        years = [2005, 2006, 2008, 2009]          # missed 2007 entirely
        bat = pd.DataFrame([_bat_row(1, y, 25 + y - 2005) for y in years])
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=_no_pit(),
                                 side=_empty_side())
        r = pool[pool.anchor_year == 2006].iloc[0]
        assert r["war_y1"] == 0.0 and r["played_y1"] == 0.0

    def test_min_anchor_volume(self):
        bat = pd.DataFrame([_bat_row(1, 2005, 25, pa=20), _bat_row(1, 2006, 26, pa=400)])
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=_no_pit(),
                                 side=_empty_side())
        assert list(pool["anchor_year"]) == [2006]

    def test_oaa_gated_to_2016(self):
        bat = pd.DataFrame([_bat_row(1, y, 25 + y - 2014, mlbam=77) for y in range(2014, 2019)])
        side = _empty_side()
        side["oaa"] = pd.DataFrame({"mlbam_id": [77, 77], "year": [2016, 2017],
                                    "oaa": [6.0, 3.0]})
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=_no_pit(), side=side)
        by = pool.set_index("anchor_year")["oaa_rate"]
        assert np.isnan(by[2014]) and np.isnan(by[2015])
        assert by[2016] == pytest.approx(6.0 / 500 * 600)

    def test_oaa_weighted_window(self):
        bat = pd.DataFrame([_bat_row(1, y, 25 + y - 2016, mlbam=77) for y in range(2016, 2019)])
        side = _empty_side()
        side["oaa"] = pd.DataFrame({"mlbam_id": [77, 77], "year": [2016, 2017],
                                    "oaa": [6.0, 3.0]})
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=_no_pit(), side=side)
        r = pool.set_index("anchor_year").loc[2018]
        # y0 (2018) has no OAA row; 2017 weight 4, 2016 weight 3
        expect = (4 * 3.6 + 3 * 7.2) / 7
        assert r["oaa_rate"] == pytest.approx(expect)

    def test_player_type_by_volume(self):
        bat = pd.DataFrame([_bat_row(1, 2005, 25, pa=40)])
        pit = pd.DataFrame([_pit_row(1, 2005, 25, ip=180.0)])
        assert mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=_empty_side()).empty
        assert len(mf.build_mlb_pool("pitcher", 2020, bat=bat, pit=pit, side=_empty_side())) == 1



# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@pytest.fixture
def fitted(synth):
    bat, pit = synth
    pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=_empty_side(),
                             anchor_years=(1995, 2015))
    return pool, MLBCompModel("hitter").fit(pool)


class TestMLBCompModel:
    def test_rejects_target_in_features(self, fitted):
        pool, _ = fitted
        m = MLBCompModel("hitter")
        m.feature_cols = m.feature_cols + ["war_y1"]
        with pytest.raises(ValueError):
            m.fit(pool)

    def test_find_comps_excludes_self(self, fitted):
        pool, m = fitted
        q = pool.iloc[10]
        comps = m.find_comps(q, n_comps=20)
        assert len(comps) == 20
        assert q["fg_id"] not in set(comps["fg_id"])
        assert comps["distance"].is_monotonic_increasing
        assert comps["weight"].sum() == pytest.approx(1.0)

    def test_project_shapes_and_consistency(self, fitted):
        pool, m = fitted
        p = m.project(pool.iloc[5], n_comps=20, n_samples=400, return_samples=True)
        S = p["samples"]
        assert S.shape == (400, mf.HORIZON)
        assert np.isfinite(S).all()               # censored tails were completed
        assert p["roc_p10"] <= p["roc_p50"] <= p["roc_p90"]
        assert p["next3_mean"] == pytest.approx(S[:, :3].sum(axis=1).mean())
        assert p["roc_mean"] == pytest.approx(S.sum(axis=1).mean())

    def test_project_deterministic_with_seed(self, fitted):
        pool, m = fitted
        a = m.project(pool.iloc[3], n_comps=20, n_samples=200, seed=7)
        b = m.project(pool.iloc[3], n_comps=20, n_samples=200, seed=7)
        assert a["roc_p50"] == b["roc_p50"]

    def test_better_player_projects_higher(self, fitted):
        pool, m = fitted
        q = pool.iloc[0].copy()
        lo, hi = q.copy(), q.copy()
        for r, war in ((lo, -1.0), (hi, 6.0)):
            r["war_y0"] = r["raw_war_0"] = war
            r["w_war_rate"] = war / 550 * 600
            r["w_wrc_plus"] = 100 + 10 * war
            r["fg_id"] = -1
        assert (m.project(hi, n_comps=20, n_samples=400)["next3_mean"]
                > m.project(lo, n_comps=20, n_samples=400)["next3_mean"])

    def test_gated_group_median_fill(self, fitted):
        """Comps lacking a gated value get the median term, not zero."""
        pool, _ = fitted
        pool = pool.copy()
        pool["oaa_rate"] = np.nan
        pool.loc[pool.index[:10], "oaa_rate"] = np.linspace(-5, 5, 10)
        m = MLBCompModel("hitter", gated_weights={"oaa": 5.0}).fit(pool)
        q = pool.iloc[20].copy()
        q["oaa_rate"] = 0.0
        d_with = m._distances(q)
        q2 = q.copy()
        q2["oaa_rate"] = np.nan
        d_without = m._distances(q2)
        with np.errstate(invalid="ignore"):
            extra = d_with ** 2 - d_without ** 2
        finite = np.isfinite(extra)
        has = pool["oaa_rate"].notna().to_numpy() & finite
        lacks = ~pool["oaa_rate"].notna().to_numpy() & finite
        assert np.allclose(extra[lacks], np.median(extra[has]))
        assert (extra[has] >= 0).all()

    def test_project_frame(self, fitted):
        pool, m = fitted
        out = project_frame(m, pool.head(5), window=5, n_comps=20, n_samples=100)
        assert len(out) == 5
        assert {"roc_p10", "next3_mean", "window_mean", "proj_war_y1"} <= set(out.columns)


# ---------------------------------------------------------------------------
# Marcel baseline + metrics
# ---------------------------------------------------------------------------

class TestMarcel:
    def test_regresses_toward_mean(self, fitted):
        pool, _ = fitted
        mar = MarcelWAR("hitter").fit(pool)
        r = pool.iloc[0].copy()
        r["raw_war_0"], r["raw_vol_0"] = 12.0, 600
        r["raw_war_1"] = r["raw_war_2"] = 0.0
        r["raw_vol_1"] = r["raw_vol_2"] = 0.0
        y1 = mar.project_row(r)[0]
        assert 0 < y1 < 12.0

    def test_metrics_perfect_prediction(self):
        df = pd.DataFrame({
            "next3_war": np.arange(20.0), "next3_mean": np.arange(20.0),
            "marcel_next3": np.arange(20.0) + 1, "next3_p10": np.arange(20.0) - 1,
            "next3_p90": np.arange(20.0) + 1, "roc_war": np.nan,
        })
        m = _metrics(df)
        assert m["comp_next3_rmse"] == 0.0
        assert m["marcel_next3_rmse"] == pytest.approx(1.0)
        assert m["comp_next3_cov80"] == 1.0
        assert m["comp_next3_rho"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Same-season MiLB line (hitter MiLB level shift)
# ---------------------------------------------------------------------------

class TestMilbLine:
    def _side(self):
        side = _empty_side()
        # P1 (mlbam 1001) spent most of 2010 in the minors; nobody else did.
        side["milb_bat"] = pd.DataFrame([dict(mlbam_id=1001, year=2010,
                                              milb_pa=450, milbe_woba=0.25)])
        return side

    def _bat(self, synth):
        bat, pit = synth
        bat = pd.concat([bat, pd.DataFrame([_bat_row(1, 2010, 30, pa=50)])])
        return bat.drop_duplicates(["fg_id", "year"], keep="last"), pit

    def test_share_and_rate(self, synth):
        bat, pit = self._bat(synth)
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit,
                                 side=self._side(), min_anchor_vol=1)
        r = pool[(pool.fg_id == 1) & (pool.anchor_year == 2010)].iloc[0]
        assert r["milb_share_y0"] == pytest.approx(450 / 500)
        assert r["milbe_woba_y0"] == pytest.approx(0.25)
        other = pool[(pool.fg_id != 1) & (pool.anchor_year >= 2005)]
        assert (other["milb_share_y0"] == 0).all()       # real 0, not missing
        assert other["milbe_woba_y0"].isna().all()
        assert pool[pool.anchor_year < 2005]["milb_share_y0"].isna().all()

    def test_no_milb_table_leaves_columns_missing(self, synth):
        bat, pit = synth
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=_empty_side())
        assert pool["milb_share_y0"].isna().all()

    def test_shift_scales_with_share_and_quality(self):
        m = MLBCompModel("hitter", milb_shift=0.3)
        m.milb_stats = (0.25, 0.05)
        def row(share, woba):
            return pd.Series({"milb_share_y0": share, "milbe_woba_y0": woba})
        assert m.milb_level_shift(row(0.0, 0.40)) == 0.0          # full MLB season
        assert m.milb_level_shift(row(np.nan, 0.40)) == 0.0       # pre-2005
        assert m.milb_level_shift(row(0.5, 0.30)) == pytest.approx(0.3 * 0.5 * 1.0)
        assert m.milb_level_shift(row(1.0, 0.10)) == pytest.approx(0.3 * -3.0)  # clipped
        assert MLBCompModel("pitcher").milb_shift == 0.0

    def test_project_applies_shift_to_played_seasons(self, synth):
        bat, pit = self._bat(synth)
        pool = mf.build_mlb_pool("hitter", 2020, bat=bat, pit=pit, side=self._side())
        q = pool[pool.anchor_year == 2012].iloc[0].copy()
        q["milb_share_y0"], q["milbe_woba_y0"] = 0.9, 0.40
        off = MLBCompModel("hitter", milb_shift=0.0).fit(pool)
        on = MLBCompModel("hitter", milb_shift=0.3).fit(pool)
        on.milb_stats = (0.25, 0.05)
        a = off.project(q, n_samples=200, seed=1, return_samples=True)
        b = on.project(q, n_samples=200, seed=1, return_samples=True)
        shift = on.milb_level_shift(q)
        np.testing.assert_allclose(b["samples"], a["samples"] + shift * a["played_samples"])


def test_usual_playing_time_only_after_il_time():
    import pandas as pd
    from diamond_projections.mlb_model import marcel_level
    base = {"raw_vol_0": 300.0, "raw_vol_1": 650.0, "raw_vol_2": 650.0,
            "raw_war_0": 2.0, "raw_war_1": 5.0, "raw_war_2": 5.0}
    df = pd.DataFrame([dict(base, il_days_y0=60.0), dict(base, il_days_y0=0.0)])
    plain = marcel_level(df, "hitter", 0.01)
    gated = marcel_level(df, "hitter", 0.01, usual_pt=True, usual_pt_min_il=15)
    assert gated[0] > plain[0]                 # injured: anchored at his usual PA
    assert gated[1] == plain[1]                # benched, no IL time: unchanged


def test_hitters_default_to_il_gated_usual_pt():
    from diamond_projections.mlb_model import MLBCompModel, DEFAULT_USUAL_PT_MIN_IL
    h, p = MLBCompModel("hitter"), MLBCompModel("pitcher")
    assert h.usual_pt and h.usual_pt_min_il == DEFAULT_USUAL_PT_MIN_IL
    assert not p.usual_pt
