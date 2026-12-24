"""Career stat lines (player page) and one-row-per-player comps."""
import types

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from diamond_projections import player_stats as PS
from diamond_projections.ingest import _refresh_games
from diamond_projections.models import (
    Base, BattingStats, FGBattingSeason, PitchingStats, Player, Season,
)
from diamond_projections.snapshot import one_per_player


def test_innings_round_trip():
    assert PS.innings(6.2) == pytest.approx(20 / 3)
    for ip in (0.1, 6.0, 6.2, 163.1):
        assert PS.box_innings(PS.innings(ip)) == ip


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from diamond_projections import milbe

    monkeypatch.setattr(milbe, "load_league_season_factors", lambda *a, **k: {
        "batting": {("Texas League", 2024): 0.8}, "pitching": {}})
    monkeypatch.setattr(milbe, "load_level_year_factors", lambda *a, **k: {})
    monkeypatch.setattr(milbe, "get_factor_with_level_fallback", lambda *a, **k: 0.8)
    e = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    Base.metadata.create_all(e)
    bat = {"ab": 90, "hits": 30, "doubles": 5, "triples": 1, "home_runs": 4, "walks": 10,
           "strikeouts": 20, "hbp": 0, "sb": 3, "cs": 1}
    with Session(e) as s, s.begin():
        s.add(Player(id=1, mlb_id=11, name_first="A", name_last="B", name_full="A B"))
        rows = [(2024, "AA", "Texas League", "Frisco"), (2024, "AA", "Texas League", "Tulsa"),
                (2023, "Rookie", "Dominican Summer League", "DSL Reds"),
                (2025, "MLB", "National League", "Cincinnati Reds")]
        for i, (y, lv, lg, t) in enumerate(rows, 1):
            s.add(Season(id=i, player_id=1, year=y, age=y - 2003, level=lv, league=lg, team=t, games=25))
            s.add(BattingStats(season_id=i, pa=100, **bat))
        s.add(PitchingStats(season_id=4, ip=2.0, hits_allowed=1, earned_runs=0, walks=0,
                            strikeouts=1, home_runs_allowed=0, games_pitched=2, games_started=0))
        s.add(FGBattingSeason(fg_id=5, mlbam_id=11, year=2025, war=2.34, wrc_plus=121.6, pa=100, age=22))
        s.add(FGBattingSeason(fg_id=5, mlbam_id=11, year=2001, war=1.0, wrc_plus=99.0, pa=300, age=21,
                              team="CIN", bb_pct=0.1, k_pct=0.2))
    return e


def test_lines(engine):
    out = PS.build(engine, [("m11", 1, 11, "hitter"), ("p2", 2, None, "pitcher")])
    assert out["p2"] == {"batting": [], "pitching": []}
    bat = out["m11"]["batting"]
    assert [(x["year"], x["level"]) for x in bat] == [
        (2025, "MLB"), (2024, "AA"), (2023, "DSL"), (2001, "MLB")]
    mlb, aa, _, old = bat
    assert (mlb["wrc_plus"], mlb["war"], mlb["mlb_eq"]) == (122, 2.3, None)
    # Two clubs at one level are one line, with rates from the summed counts.
    assert (aa["pa"], aa["teams"], aa["avg"], aa["slg"]) == (200, ["Frisco", "Tulsa"], 0.333, 0.544)
    assert aa["mlb_eq"] is not None and aa["war"] is None
    # Known only from FanGraphs: no box-score line.
    assert (old["pa"], old["avg"], old["wrc_plus"], old["teams"]) == (300, None, 99, ["CIN"])
    # Two mop-up innings don't make him a pitcher.
    assert out["m11"]["pitching"] == []


def test_games_follow_the_season():
    s = types.SimpleNamespace(games=31)
    _refresh_games(s, {"gamesPlayed": 96})
    assert s.games == 96
    _refresh_games(s, {"gamesPlayed": 9})
    assert s.games == 96


def test_comps_list_each_player_once():
    rows = [{"comp_key": "a", "match_season": 2018, "similarity": 0.8, "weight": 0.02},
            {"comp_key": "b", "match_season": 2012, "similarity": 0.7, "weight": 0.01},
            {"comp_key": "a", "match_season": 2017, "similarity": 0.6, "weight": 0.01}]
    out = one_per_player(rows)
    assert [(c["comp_key"], c["match_season"], c["weight"]) for c in out] == [("a", 2018, 0.03), ("b", 2012, 0.01)]
    assert rows[0]["weight"] == 0.02
