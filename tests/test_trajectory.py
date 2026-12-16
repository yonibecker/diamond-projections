"""Tests for the Phase 2 trajectory layer and snapshot writer.

Synthetic frames only for the trajectory math; the snapshot-writer test
uses an in-memory SQLite DB built from the ORM metadata.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from diamond_projections import snapshot as SN
from diamond_projections import trajectory as T
from diamond_projections import value as V
from diamond_projections.mlb_features import HORIZON
from diamond_projections.validate_trajectory import fit_mlb_curves, fit_prospect_stack, prorate_short_seasons

G = len(T.MLB_OFFSET_GROUPS)


def _fg(rows, vol):
    cols = ["fg_id", "mlbam_id", "year", "war", vol]
    return pd.DataFrame(rows, columns=cols)


def _hist(bat_rows=(), pit_rows=(), through=2026):
    bat = _fg(list(bat_rows), "pa")
    pit = _fg(list(pit_rows), "ip")
    return T.FGHistory(bat, pit, through)


# ---------------------------------------------------------------------------
# FGHistory.comp_path censoring
# ---------------------------------------------------------------------------

class TestCompPath:
    def test_never_mlb_is_known_zero(self):
        h = _hist()
        war, played, n_obs, retired = h.comp_path("hitter", 1, 2020)
        assert n_obs == HORIZON and retired
        assert war.sum() == 0 and played.sum() == 0

    def test_retired_tail_is_known_zero(self):
        h = _hist([(1, 7, 2015, 3.0, 500), (1, 7, 2016, 2.0, 500)])
        war, played, n_obs, retired = h.comp_path("hitter", 7, 2015)
        assert retired and n_obs == HORIZON
        assert war[:2].tolist() == [3.0, 2.0] and war[2:].sum() == 0
        assert played[:2].tolist() == [1, 1]

    def test_active_comp_censored_after_data_through(self):
        h = _hist([(1, 7, 2025, 3.0, 500), (1, 7, 2026, 2.0, 500)], through=2026)
        war, played, n_obs, retired = h.comp_path("hitter", 7, 2025)
        assert not retired and n_obs == 2
        assert np.isnan(war[2:]).all()

    def test_data_through_hides_future(self):
        h = _hist([(1, 7, 2015, 3.0, 500), (1, 7, 2020, 5.0, 500)], through=2016)
        assert 2020 not in h.seasons("hitter", 7)


# ---------------------------------------------------------------------------
# Sampling + hot-deck
# ---------------------------------------------------------------------------

class TestSamplePaths:
    def test_censored_tails_filled_from_observed_donors(self):
        H = HORIZON
        Y = np.zeros((2, H))
        P = np.zeros((2, H))
        Y[0, :2], P[0, :2] = 1.0, 1.0            # censored after 2 years, active
        Y[0, 2:], P[0, 2:] = np.nan, np.nan
        Y[1, :], P[1, :] = 2.0, 1.0              # fully observed, active
        S, PL = T.sample_paths(Y, P, np.array([2, H]), np.array([0.5, 0.5]), 400,
                               np.random.default_rng(0))
        assert not np.isnan(S).any()
        # draws of comp 0 continue with comp 1's tail
        c0 = S[:, 0] == 1.0
        assert c0.any() and (S[c0, 2:] == 2.0).all()

    def test_inactive_at_cut_borrows_from_inactive_donor(self):
        H = HORIZON
        Y = np.zeros((3, H))
        P = np.zeros((3, H))
        Y[0, 3:] = np.nan                         # out of MLB y1-3, censored
        P[0, 3:] = np.nan
        Y[1, :] = 4.0                             # star, active throughout
        P[1, :] = 1.0
        # comp 2: never in MLB (all zeros), fully observed
        S, _ = T.sample_paths(Y, P, np.array([3, H, H]), np.array([0.98, 0.01, 0.01]),
                              500, np.random.default_rng(1))
        c0 = (S[:, :3] == 0).all(axis=1) & (S[:, 0] == 0)
        # an inactive comp's tail comes from the inactive donor, not the star
        assert (S[c0, 3:] == 0).all()

    def test_weights_respected(self):
        H = HORIZON
        Y = np.vstack([np.full(H, 1.0), np.full(H, 3.0)])
        P = np.ones((2, H))
        S, _ = T.sample_paths(Y, P, np.array([H, H]), np.array([0.9, 0.1]), 5000,
                              np.random.default_rng(2))
        assert abs((S[:, 0] == 3.0).mean() - 0.1) < 0.02


class TestCompDraws:
    def _ctx(self):
        # comp 1 (pid 1 -> mlbam 11) drafted 2010, 4 WAR/yr 2013-2016;
        # comp 2 (pid 2 -> mlbam 22) drafted 2010, 8 WAR/yr 2013-2019
        bat = [(1, 11, y, 4.0, 600) for y in range(2013, 2017)]
        bat += [(2, 22, y, 8.0, 600) for y in range(2013, 2020)]
        h = _hist(bat)
        return T.ProspectContext("hitter", h, {1: 11, 2: 22}, {1: 2010, 2: 2010}, 2027)

    def test_draft_aligned_paths(self):
        ctx = self._ctx()
        comps = pd.DataFrame({"player_id": [1], "year": [2012], "similarity": [1.0]})
        # prospect drafted 2024 -> first projected season 2027 is draft+3,
        # i.e. comp season 2013 (draft 2010 + 3).
        row = pd.Series({"dev_stage": "Draft+2", "year": 2026, "effective_draft_year": 2024})
        S, PL = T.comp_draws(comps, row, ctx, np.random.default_rng(0), n_draws=50)
        assert (S[:, :4] == 4.0).all() and (S[:, 4:] == 0).all()
        assert (PL[:, :4] == 1).all()

    def test_similarity_weights_only(self):
        # no tiers: the draw mix follows similarity^2 (0.9^2 : 0.3^2 = 9 : 1)
        ctx = self._ctx()
        comps = pd.DataFrame({"player_id": [1, 2], "year": [2012, 2012],
                              "similarity": [0.9, 0.3]})
        row = pd.Series({"dev_stage": "Draft+2", "year": 2026, "effective_draft_year": 2024})
        S, _ = T.comp_draws(comps, row, ctx, np.random.default_rng(0), n_draws=4000)
        assert abs((S[:, 0] == 8.0).mean() - 0.1) < 0.02
        assert T.comp_weights(comps) == pytest.approx([0.9, 0.1])


# ---------------------------------------------------------------------------
# Routing / blend / corrections / summaries
# ---------------------------------------------------------------------------

class TestBlend:
    def test_ramp(self):
        r = {"hitter": (100.0, 600.0)}
        assert T.ramp_weight("hitter", 0, r) == 0.0
        assert T.ramp_weight("hitter", 350, r) == pytest.approx(0.5)
        assert T.ramp_weight("hitter", 5000, r) == 1.0

    def test_mixture_share(self):
        H = HORIZON
        pros = (np.zeros((1000, H)), np.zeros((1000, H)))
        mlb = (np.ones((1000, H)), np.ones((1000, H)))
        S, PL = T.blend_draws(pros, mlb, 0.3, np.random.default_rng(0), 1000)
        assert S.shape == (1000, H)
        assert (S[:, 0] == 1).mean() == pytest.approx(0.3, abs=0.001)

    def test_ends(self):
        a = (np.zeros((5, HORIZON)), np.zeros((5, HORIZON)))
        b = (np.ones((5, HORIZON)), np.ones((5, HORIZON)))
        assert T.blend_draws(a, b, 0.0, np.random.default_rng(0), 5) is a
        assert T.blend_draws(a, b, 1.0, np.random.default_rng(0), 5) is b
        assert T.model_source(0) == "prospect" and T.model_source(1) == "mlb"
        assert T.model_source(0.4) == "blend"

    def test_bands_from_summed_draws(self):
        # two independent years: quantile of the sum != sum of quantiles
        rng = np.random.default_rng(0)
        S = np.zeros((4000, HORIZON))
        S[:, 0] = rng.choice([0.0, 4.0], 4000)
        S[:, 1] = rng.choice([0.0, 4.0], 4000)
        s = T.summarize(S, (S != 0).astype(float))
        assert s["roc"]["p50"] == pytest.approx(4.0)
        assert s["war3"]["p90"] == pytest.approx(8.0)
        assert s["p_active"][0] == pytest.approx(0.5, abs=0.05)

    def test_corrections_roundtrip(self):
        ident = {"x": np.array([1.0, 2.0]), "y": np.array([1.0, 2.0])}
        half = {"x": np.array([1.0, 10.0]), "y": np.array([0.5, 5.0])}
        c = T.Corrections(prospect={"hitter": {"intercept": 0.1, "comp": 0.9, "gbm": 0.2}},
                          mlb={"hitter": [[ident] * G, [ident] * G, [half] * G]})
        c2 = T.Corrections.from_json(json.loads(json.dumps(c.to_json())))
        assert c2.mlb_season_targets(np.array([2.0]), 24, "hitter")[0] == pytest.approx(2.0)
        assert c2.mlb_season_targets(np.array([4.0, 4.0]), 36, "hitter") == pytest.approx([2.0, 2.0])
        assert c2.mlb_season_targets(np.array([4.0]), 30, "pitcher") is None
        assert c2.prospect_target(2.0, 5.0, "hitter") == pytest.approx(0.1 + 1.8 + 1.0)
        assert c2.prospect_target(2.0, 5.0, "pitcher") is None

    def test_apply_mlb_rescales_each_season(self):
        half = {"x": np.array([0.1, 10.0]), "y": np.array([0.05, 5.0])}
        c = T.Corrections(mlb={"hitter": [[half] * G] * 3}, player_type="hitter")
        S = np.vstack([np.zeros((500, HORIZON)), np.full((500, HORIZON), 0.8)])
        PL = (S != 0).astype(float)
        S2, PL2 = c.apply_mlb(S, PL, 35)
        assert S2.mean(axis=0) == pytest.approx(S.mean(axis=0) / 2)
        assert ((S2 != 0) == (PL2 != 0)).all()        # zeros stay zeros

    def test_long_tail_correction_leaves_near_term(self):
        # the old 10-yr tilt also cut season 1; per-season curves must not
        ident = {"x": np.array([0.1, 10.0]), "y": np.array([0.1, 10.0])}
        half = {"x": np.array([0.1, 10.0]), "y": np.array([0.05, 5.0])}
        groups = [ident] * 3 + [half] * (G - 3)
        c = T.Corrections(mlb={"hitter": [groups] * 3}, player_type="hitter")
        rng = np.random.default_rng(0)
        S = rng.gamma(2.0, 1.0, (1000, HORIZON))
        S2, _ = c.apply_mlb(S, np.ones_like(S), 31)
        assert S2[:, :3].mean(axis=0) == pytest.approx(S[:, :3].mean(axis=0))
        assert S2[:, 3:].mean(axis=0) == pytest.approx(S[:, 3:].mean(axis=0) / 2)

    def test_rescale_small_or_negative_mean_shifts_played_draws(self):
        s = np.array([0.0, 0.0, -0.2, 0.2])
        played = np.array([0, 0, 1, 1])
        out = T.rescale_season(s, played, -0.5)
        assert out.mean() == pytest.approx(-0.5)
        assert (out[:2] == 0).all()


class TestProspectScale:
    def test_scale_hits_target_and_keeps_zeros(self):
        c = T.Corrections(prospect={"hitter": {"intercept": 0.0, "comp": 1.0, "gbm": 0.1}},
                          player_type="hitter")
        S = np.zeros((1000, HORIZON))
        S[:100, :7] = 1.0     # 7-yr sum 7 on 10% of draws -> mean 0.7
        PL = (S != 0).astype(float)
        S2, PL2 = c.apply_prospect(S, PL, gbm_career=8.0)
        assert S2[:, :7].sum(1).mean() == pytest.approx(0.7 + 0.1 * 8.0)
        # the bust share is untouched: the same 90% of draws stay at 0
        assert (S2[100:] == 0).all() and PL2 is PL

    def test_no_change_without_positive_target_or_mean(self):
        assert T.prospect_scale(0.7, None) == 1.0
        assert T.prospect_scale(0.7, -0.1) == 1.0
        assert T.prospect_scale(0.01, 3.0) == 1.0

    def test_scale_capped(self):
        assert T.prospect_scale(1.0, 50.0) == T.PROSPECT_MAX_SCALE


def test_prorate_2020():
    real = np.ones((2, 5))
    out = prorate_short_seasons(real, 2017)
    assert out[0, 3] == pytest.approx(2.7) and out[0, 2] == 1.0


def test_mlb_curves_by_age_bucket_and_season():
    rng = np.random.default_rng(0)
    n = 200
    ages = np.r_[np.full(n, 24), np.full(n, 36)]
    proj = rng.uniform(0, 5, (2 * n, HORIZON))
    real = proj.copy()
    real[ages >= 34, 3:] *= 0.5            # old players: only seasons 4+ over-projected
    ev = {"frame": pd.DataFrame({"age": ages}), "mean_paths": proj,
          "real_paths": real, "first": 2021}  # 6 observed seasons, none in 2020
    c = fit_mlb_curves([ev])
    young, old = c[0], c[-1]
    for g in young:
        assert np.allclose(g["y"], g["x"], rtol=0.05)
    assert np.allclose(old[0]["y"], old[0]["x"], rtol=0.05)          # season 1 untouched
    assert np.allclose(old[3]["y"], 0.5 * old[3]["x"], rtol=0.05)    # seasons 4-5 halved
    assert c[1][0]["n"] == [0]              # empty bucket -> identity stub


def test_no_age_bucket_cliff_before_30():
    # 26 and 27 used to get different curves (a ~45% jump at one birthday)
    assert len({T.age_bucket_index(a) for a in range(20, 30)}) == 1


def test_corrections_reject_stale_bucket_layout():
    d = {"mlb": {"hitter": {"age_buckets": [[0, 26], [27, 29], [30, 33], [34, 99]],
                            "curves": [{"x": [1.0], "y": [1.0]}] * 4}}}
    with pytest.raises(ValueError, match="age buckets"):
        T.Corrections.from_json(d)


def test_corrections_reject_old_tilt_layout():
    # the 2026-11-12 single 10-yr tilt: one curve per age bucket, no method
    d = {"mlb": {"hitter": {"age_buckets": [list(b) for b in T.MLB_AGE_BUCKETS], "window": 10,
                            "curves": [{"x": [1.0], "y": [1.0]}] * 3}}}
    with pytest.raises(ValueError, match="method"):
        T.Corrections.from_json(d)


# ---------------------------------------------------------------------------
# Contract fields + surplus
# ---------------------------------------------------------------------------

class TestContracts:
    def test_contract_fields(self):
        rows = [V.ContractYear(2027, V.STATUS_GUARANTEED, 20e6),
                V.ContractYear(2028, V.STATUS_GUARANTEED, 22e6),
                V.ContractYear(2029, V.STATUS_CLUB_OPTION, 18e6, buyout=2e6),
                V.ContractYear(2030, V.STATUS_FREE_AGENT)]
        cf = SN.contract_fields(rows, 2027)
        assert cf["status"] == "guaranteed"
        assert cf["guaranteed_through"] == 2028
        assert cf["guaranteed_remaining_m"] == pytest.approx(44.0)
        assert cf["fa_eligible_season"] == 2030
        assert cf["options"] == ["2029 club option $18.0M ($2.0M buyout)"]

    def test_no_next_season_row_is_free_agent(self):
        cf = SN.contract_fields([V.ContractYear(2026, V.STATUS_GUARANTEED, 5e6)], 2027)
        assert cf["status"] == "free_agent" and cf["fa_eligible_season"] is None

    def test_surplus_contract_and_free_agent(self):
        S = np.full((200, HORIZON), 2.0)
        PL = np.ones_like(S)
        rows = [V.ContractYear(2027, V.STATUS_GUARANTEED, 6e6),
                V.ContractYear(2028, V.STATUS_FREE_AGENT)]
        s, _ = SN.surplus_for(S, PL, 2027, rows, modeled_control=False, service=6.0)
        assert s["surplus_m"]["p50"] == pytest.approx(16.0 - 6.0)
        assert s["horizon_through"] == 2027 and s["cost_m"] == pytest.approx(6.0)
        fa, _ = SN.surplus_for(S, PL, 2027, [], modeled_control=False, service=6.0)
        assert fa["surplus_m"]["p50"] == 0 and fa["horizon_through"] == 2026

    def test_modeled_control_groups_by_debut(self):
        S = np.zeros((100, HORIZON))
        PL = np.zeros_like(S)
        S[:50, 2:] = 3.0             # half debut in 2029
        PL[:50, 2:] = 1.0            # half never debut
        s, fa = SN.surplus_for(S, PL, 2027, [], modeled_control=True, service=0.0)
        assert fa == 2035            # 2029 debut + 6 control years
        assert s["horizon_through"] == 2034
        assert s["surplus_m"]["p10"] == 0.0
        assert s["surplus_m"]["p90"] > 0


def test_helpers():
    assert SN.player_key(660271, 5) == "m660271"
    assert SN.player_key(9_500_001, 5) == "p5"
    assert SN.player_key(None, 5) == "p5"
    assert SN.name_search(" Peña ") == "pena"
    assert SN.service_display(2.5)["display"] == "2.086"
    assert SN.season_age(date(2000, 7, 1), 2027) == 26
    assert SN.season_age(date(2000, 6, 30), 2027) == 27
    assert SN.map_level("Rookie", "Dominican Summer League") == "DSL"
    assert SN.map_level("Rookie", "Arizona Complex League") == "CPX"
    assert SN.hitter_position("2B/SS", None) == "2B"
    assert SN.hitter_position("OF", "CF") == "CF"


# ---------------------------------------------------------------------------
# Ranks + snapshot write
# ---------------------------------------------------------------------------

def _item(key, roc, war3, surplus):
    def b(v):
        return {"p10": v - 1, "p50": v, "p90": v + 1, "mean": v}

    row = {"id": key, "name": key, "position": "SS", "player_type": "hitter", "age": 25.0,
           "org": "PIT", "level": "MLB", "status": "mlb", "contract_status": "arb",
           "service_time": SN.service_display(3.1), "roc_war": b(roc), "war_3yr": b(war3),
           "surplus_m": b(surplus), "model_source": "mlb"}
    extra = {"mlb_model_weight": 1.0, "contract": {}, "surplus": {}}
    return {"row": row, "detail_extra": extra, "past": [], "comps": [], "comps_k": 100,
            "projected": [{"season": 2027, "age": 26, "p10": 0.0, "p50": 1.0, "p90": 2.0,
                           "mean": 1.1, "p_active": 0.9}], "player_id": None, "mlbam": None}


def test_rank_ties_break_on_roc_then_id():
    items = [_item("b", 10, 5, 1), _item("a", 10, 5, 1), _item("c", 20, 5, 1)]
    SN.rank_population(items)
    r = {it["row"]["id"]: it["row"]["ranks"] for it in items}
    assert r["c"]["roc_war"] == 1 and r["a"]["roc_war"] == 2 and r["b"]["roc_war"] == 3
    assert r["c"]["war_3yr"] == 1 and r["a"]["war_3yr"] == 2


def test_ranks_use_the_mean_not_the_median():
    # a bust-or-star prospect: median 0, mean 6 -> ranks above a steady 4
    star = _item("star", 0, 0, 0)
    star["row"]["roc_war"] = {"p10": 0.0, "p50": 0.0, "p90": 25.0, "mean": 6.0}
    steady = _item("steady", 4, 0, 0)
    items = [steady, star]
    SN.rank_population(items)
    assert star["row"]["ranks"]["roc_war"] == 1 and steady["row"]["ranks"]["roc_war"] == 2


def test_band_has_mean():
    b = T.band(np.r_[np.zeros(80), np.full(20, 30.0)])
    assert b["p50"] == 0.0 and b["mean"] == pytest.approx(6.0)


def test_write_snapshot_flips_current_and_deltas():
    from diamond_projections.models import Base

    eng = create_engine("sqlite://")
    Base.metadata.create_all(eng)
    items = [_item("m1", 10, 5, 1), _item("m2", 20, 6, 2)]
    SN.rank_population(items)
    SN.write_snapshot(eng, items, {"model_version": "t"}, date(2026, 11, 12))
    items2 = [_item("m1", 30, 7, 3), _item("m2", 20, 6, 2), _item("m3", 1, 1, 1)]
    SN.rank_population(items2)
    s2 = SN.write_snapshot(eng, items2, {"model_version": "t"}, date(2026, 11, 13))
    with eng.connect() as c:
        cur = c.execute(text("select id from projection_snapshots where is_current=1")).all()
        assert cur == [(s2,)]
        rows = {k: (d, dj) for k, d, dj in c.execute(text(
            "select player_key, rank_delta_roc, detail_json from player_projections "
            "where snapshot_id=:s"), {"s": s2})}
        assert rows["m1"][0] == 1          # 2 -> 1
        assert rows["m2"][0] == -1         # 1 -> 2
        assert rows["m3"][0] is None       # new
        assert json.loads(rows["m1"][1])["rank_delta"] == 1
        n_pts = c.execute(text("select count(*) from player_trajectory_points "
                               "where snapshot_id=:s"), {"s": s2}).scalar()
        assert n_pts == 3
    # retention: keep=1 prunes the older snapshot's rows
    SN.write_snapshot(eng, items2, {"model_version": "t"}, date(2026, 11, 14), keep_snapshots=1)
    with eng.connect() as c:
        assert c.execute(text("select count(*) from projection_snapshots")).scalar() == 1
        assert c.execute(text("select count(distinct snapshot_id) from player_projections")).scalar() == 1
    # a partial (--limit) run is written but stays non-current and prunes nothing
    s4 = SN.write_snapshot(eng, items2[:1], {"model_version": "t"}, date(2026, 11, 15),
                           keep_snapshots=1, current=False)
    with eng.connect() as c:
        assert c.execute(text("select count(*) from projection_snapshots")).scalar() == 2
        cur = c.execute(text("select id from projection_snapshots where is_current=1")).scalar()
        assert cur != s4
        assert c.execute(text("select count(*) from player_projection_history "
                              "where snapshot_id=:s"), {"s": s4}).scalar() == 0


def test_short_callup_position_falls_back():
    b = pd.DataFrame({"year": [2026], "pa": [42], "position": ["DH"]})
    assert SN.latest_mlb_position(b) is None
    assert SN.hitter_position(SN.latest_mlb_position(b), "CF") == "CF"
    b2 = pd.DataFrame({"year": [2025, 2026], "pa": [600, 550], "position": ["LF", "DH"]})
    assert SN.latest_mlb_position(b2) == "DH"
    assert SN.latest_mlb_position(b2.iloc[:0]) is None


def test_model_views_only_when_both_models_ran():
    S_p = np.full((10, 20), 1.0)          # prospect: 1 WAR/season
    S_m = np.full((10, 20), 0.1)          # MLB: 0.1 WAR/season
    PL = np.ones((10, 20))
    v = SN.model_views((S_p, PL), (S_m, PL))
    assert v["prospect"]["roc_war"]["p50"] == pytest.approx(20.0)
    assert v["prospect"]["war_3yr"]["p50"] == pytest.approx(3.0)
    assert v["mlb"]["roc_war"]["p50"] == pytest.approx(2.0)
    assert SN.model_views(None, (S_m, PL)) is None
    assert SN.model_views((S_p, PL), None) is None


def test_latest_milb_org_takes_the_last_stint():
    # Zyhir Hope 2026: Tulsa (LAD) stopped updating in May; Erie (DET)
    # kept updating; Erie's org is missing (NaN) and must use the map.
    ss = pd.DataFrame([
        dict(id=278462, year=2026, level="AA", team="Tulsa Drillers",
             org="Los Angeles Dodgers", updated_at="2026-05-06 00:44:23"),
        dict(id=285081, year=2026, level="AA", team="Erie SeaWolves",
             org=np.nan, updated_at="2026-09-14 11:41:25"),
        dict(id=285080, year=2026, level="AA", team="", org=np.nan,
             updated_at="2026-09-14 11:41:26"),        # season total, no team
        dict(id=1, year=2025, level="A+", team="Great Lakes Loons",
             org="Los Angeles Dodgers", updated_at="2025-09-01"),
    ])
    pm = {"Erie SeaWolves": "Detroit Tigers"}
    assert SN.latest_milb_org(ss, pm) == "DET"
    assert SN.latest_milb_org(ss[ss.id != 285081], pm) == "LAD"
    assert SN.latest_milb_org(ss.iloc[:0], pm) is None


def test_two_way_needs_both_sides_in_one_recent_season():
    bat = pd.DataFrame({"mlbam_id": [1, 2, 3, 4], "year": [2026, 2026, 2022, 2025],
                        "pa": [600, 500, 600, 150]})
    pit = pd.DataFrame({"mlbam_id": [1, 2, 3, 4], "year": [2026, 2026, 2022, 2025],
                        "ip": [85.0, 3.0, 130.0, 25.0]})
    # 2: mop-up innings; 3: two-way, but not recently; 4: both, at the floors
    assert SN.two_way_players(bat, pit, 2026) == {1, 4}


def test_combine_sides_adds_war_and_either_side_played():
    S_h, PL_h = np.full((4, HORIZON), 2.0), np.ones((4, HORIZON))
    S_p, PL_p = np.zeros((4, HORIZON)), np.zeros((4, HORIZON))
    S_p[:, :2], PL_p[:, :2] = 1.5, 1.0
    S, PL = SN.combine_sides((S_h, PL_h), (S_p, PL_p))
    assert S[0, 0] == pytest.approx(3.5) and S[0, 5] == pytest.approx(2.0)
    assert (PL == 1).all()
    v = SN.side_views({"hitting": (S_h, PL_h), "pitching": (S_p, PL_p)})
    assert v["pitching"]["war_3yr"]["p50"] == pytest.approx(3.0)
    assert v["hitting"]["roc_war"]["p50"] == pytest.approx(2.0 * HORIZON)


def test_corrections_reject_tier_curve_prospect_layout():
    d = {"prospect": {"hitter": {"x": [0.1, 1.0], "y": [0.05, 2.0], "window": 7}}}
    with pytest.raises(ValueError, match="war_stack"):
        T.Corrections.from_json(d)


def test_prospect_stack_fits_comp_and_gbm():
    rng = np.random.default_rng(0)
    n = 400
    comp = rng.uniform(0, 5, n)
    gbm = rng.uniform(0, 20, n)
    real = 0.5 + 0.8 * comp + 0.1 * gbm
    draws = np.repeat(comp[:, None, None], 3, axis=1) * np.ones((1, 1, 20))
    paths = np.zeros((n, HORIZON))
    paths[:, :7] = (real / 7)[:, None]
    ev = {"frame": pd.DataFrame({"gbm_career": gbm}), "draws": draws, "real_paths": paths,
          "first": 2021}
    st = fit_prospect_stack([ev])
    assert st["intercept"] == pytest.approx(0.5, abs=1e-6)
    assert st["comp"] == pytest.approx(0.8, abs=1e-6) and st["gbm"] == pytest.approx(0.1, abs=1e-6)


def test_comp_model_zero_weight_features():
    from diamond_projections.model import CompModel
    from diamond_projections.prospect_war import SCOUTING_FEATURES
    m = CompModel("hitter", zero_weight_features=SCOUTING_FEATURES)
    zeroed = {c for c, w in zip(m.feature_cols, m._weight_vec) if w == 0}
    assert {"fv_blend", "hit_future"} <= zeroed
    assert "age_vs_level" not in zeroed


def test_p_war2_calibration_roundtrip_and_bounds():
    c = T.Corrections(p_war2={"hitter": {"x": np.array([0.1, 0.5]), "y": np.array([0.05, 0.4])}})
    c2 = T.Corrections.from_json(json.loads(json.dumps(c.to_json())))
    assert c2.calibrate_p_war2(0.5, "hitter") == pytest.approx(0.4)
    assert c2.calibrate_p_war2(0.05, "hitter") == pytest.approx(0.025)   # toward (0, 0)
    assert 0.0 <= c2.calibrate_p_war2(1.0, "hitter") <= 1.0
    assert c2.calibrate_p_war2(0.3, "pitcher") == pytest.approx(0.3)     # no curve: raw


def test_apply_mlb_trims_playing_time_and_keeps_war_target():
    ident = {"x": np.array([0.1, 10.0]), "y": np.array([0.1, 10.0])}
    half = {"x": np.array([0.2, 1.0]), "y": np.array([0.1, 0.5])}     # plays half as often
    c = T.Corrections(mlb={"hitter": [[ident] * G] * 3},
                      mlb_p_active={"hitter": [[half] * G] * 3}, player_type="hitter")
    S = np.full((1000, HORIZON), 2.0)
    PL = np.ones((1000, HORIZON))
    S2, PL2 = c.apply_mlb(S, PL, 27, np.random.default_rng(0))
    assert PL2.mean(axis=0) == pytest.approx(np.full(HORIZON, 0.5))
    assert S2.mean(axis=0) == pytest.approx(S.mean(axis=0))          # WAR target unchanged
    assert (S2[PL2 == 0] == 0).all()                                   # missed seasons are 0 WAR
