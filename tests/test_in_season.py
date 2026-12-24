"""In-season mode, the 40-man contract fix and the DB backup (2026-12-24)."""

import importlib.util
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from diamond_projections import in_season as IS
from diamond_projections import snapshot as SN
from diamond_projections import trajectory as T
from diamond_projections.api import store
from diamond_projections.transaction_ingest import ingest_standings, parse_standings
from diamond_projections.value import ContractYear, surplus_value


class TestCalendar:
    @pytest.mark.parametrize("day,season", [
        (date(2026, 12, 24), 2026), (date(2027, 1, 1), 2026), (date(2027, 7, 4), 2026),
        (date(2027, 10, 4), 2026), (date(2027, 10, 5), 2027)])
    def test_last_complete_season(self, day, season):
        assert IS.last_complete_season(day) == season

    def test_offseason_is_a_full_season_ahead(self):
        p = IS.season_progress(2027, date(2026, 12, 24))
        assert p.remaining == 1.0 and not p.active and p.to_meta() is None

    def test_standings_beat_the_calendar(self):
        st = pd.DataFrame({"org": ["NYY", "BOS"], "season": 2027, "wins": [50, 31], "losses": [31, 50]})
        p = IS.season_progress(2027, date(2027, 7, 1), st)
        assert p.remaining == pytest.approx(0.5)
        assert p.to_meta()["records"]["NYY"] == [50, 31]

    def test_last_years_standings_are_ignored(self):
        st = pd.DataFrame({"org": ["NYY"], "season": 2026, "wins": [90], "losses": [72]})
        assert IS.season_progress(2027, date(2027, 3, 20), st).remaining == 1.0

    def test_calendar_fallback_and_season_over(self):
        assert 0.4 < IS.season_progress(2027, date(2027, 7, 1)).remaining < 0.6
        assert IS.season_progress(2027, date(2027, 11, 1)).remaining == 0.0


def _fg(tmp_path, rows):
    e = create_engine(f"sqlite:///{tmp_path}/t.db")
    pd.DataFrame(rows, columns=["year", "updated_at"]).to_sql("fg_batting_seasons", e, index=False)
    return e


class TestDataThrough:
    def test_partial_season_is_not_treated_as_complete(self, tmp_path):
        e = _fg(tmp_path, [(2026, "2026-11-12"), (2027, "2027-05-20")])
        assert SN.default_data_through(e, date(2027, 5, 20)) == 2026
        # Still partial after the season, until it is pulled again.
        assert SN.default_data_through(e, date(2027, 10, 20)) == 2026

    def test_moves_on_once_the_finished_season_is_pulled(self, tmp_path):
        e = _fg(tmp_path, [(2026, "2026-11-12"), (2027, "2027-10-06 08:00:00")])
        assert SN.default_data_through(e, date(2027, 10, 6)) == 2027


class TestTotals:
    S = np.tile(np.array([4.0, 3.0, 2.0, 1.0]), (10, 1))

    def test_next3_is_continuous(self):
        assert IS.next3(self.S)[0] == 9.0
        assert IS.next3(self.S, 0.999)[0] == pytest.approx(9.0, abs=0.01)
        assert IS.next3(self.S, 0.0)[0] == 6.0   # the three seasons after this one
        assert IS.next3(self.S, 0.5)[0] == 2.0 + 3.0 + 2.0 + 0.5

    def test_summary_counts_what_is_left_but_points_stay_full_season(self):
        s = T.summarize(self.S, np.ones_like(self.S), 0.25)
        assert s["roc_mean"] == pytest.approx(7.0)
        assert s["season_mean"][0] == 4.0
        assert T.summarize(self.S, np.ones_like(self.S))["roc_mean"] == 10.0


class TestSurplusUnderway:
    def test_guaranteed_salary_is_prorated_this_season_only(self):
        c = [ContractYear(2027, "guaranteed", 20e6), ContractYear(2028, "guaranteed", 20e6)]
        r = surplus_value({2027: 1.5, 2028: 3.0}, c, underway=(2027, 0.5))   # 1.5 = half of 3
        assert [b.cost_mean_usd for b in r.by_season] == [10e6, 20e6]
        assert r.point == pytest.approx(12 - 10 + 24 - 20)

    def test_decisions_already_made_are_not_modeled(self):
        for status in ("arb", "club_option", "player_option", "mutual_option", "opt_out"):
            r = surplus_value({2027: 0.0}, [ContractYear(2027, status, 10e6)], underway=(2027, 0.5))
            assert r.point == pytest.approx(-5.0), status
        # Next winter's are.
        c = [ContractYear(2027, "arb", 4e6), ContractYear(2028, "arb", 10e6)]
        r = surplus_value({2027: 1.0, 2028: 0.1}, c, underway=(2027, 0.5))
        assert [b.decision for b in r.by_season] == ["controlled", "non-tendered"]

    def test_payroll_keeps_the_full_salary(self):
        S = np.full((50, 20), 2.0)
        out, _ = SN.surplus_for(S, np.ones_like(S), 2027, [ContractYear(2027, "guaranteed", 20e6)],
                                modeled_control=False, service=4.0, remaining=0.25)
        row = out["by_season"][0]
        assert (row["cost_m"], row["full_cost_m"]) == (5.0, 20.0)
        assert out["surplus_m"]["mean"] == pytest.approx(0.25 * 16 - 5)
        pay = store._payroll([{"surplus": out}], 2027)
        assert pay[0]["cost_m"] == 20.0


P = IS.UpdateParams(mean=-0.01, regress=500.0, horizons=[{"c": 0.5, "K": 100.0}, {"c": 0.4, "K": 100.0}])


class TestUpdate:
    hist = {2026: (600.0, 0.03), 2025: (600.0, 0.03), 2024: (600.0, 0.03)}

    def test_hot_start_moves_up_and_more_with_playing_time(self):
        def shift(n):
            return IS.season_update("hitter", {"n": n, "rel": 0.09}, self.hist, 2027, 0.5, P, 5)["shift"]
        assert 0 < shift(50)[0] < shift(300)[0]
        assert shift(300)[1] < shift(300)[0]            # smaller for later seasons
        assert shift(300)[1] == shift(300)[4]           # last horizon carries on

    def test_as_expected_moves_nothing(self):
        exp = IS.expected_rate(self.hist, 2027, P)
        u = IS.season_update("hitter", {"n": 300, "rel": exp}, self.hist, 2027, 0.5, P, 5)
        assert np.allclose(u["shift"], 0)

    def test_low_fip_is_good(self):
        u = IS.season_update("pitcher", {"n": 90, "rel": -1.0, "starter_share": 1.0}, {}, 2027, 0.5, P, 5)
        assert u["shift"][0] > 0

    def test_a_part_timer_moves_less_than_a_regular(self):
        a = IS.season_update("hitter", {"n": 60, "rel": 0.09}, {}, 2027, 0.5, P, 1)["shift"][0]
        b = IS.season_update("hitter", {"n": 60, "rel": 0.09}, self.hist, 2027, 0.1, P, 1)["shift"][0]
        assert 0 < a < b

    def test_only_draws_in_which_he_plays_move(self):
        S, PL = np.zeros((2, 3)), np.array([[1, 1, 1], [0, 0, 0]])
        assert IS.apply_shift(S, PL, np.ones(5)).tolist() == [[1, 1, 1], [0, 0, 0]]

    def test_shipped_params_beat_both_alternatives_on_held_out_years(self):
        import json
        d = json.loads(IS.PARAMS_PATH.read_text())
        assert set(IS.load_params()) == {"hitter", "pitcher"}
        for pt in ("hitter", "pitcher"):
            for c in d[pt]["check"]:
                assert c["rmse_updated"] < min(c["rmse_preseason"], c["rmse_so_far_only"])


def test_load_lines_sums_stints_and_centres_on_the_league(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/t.db")
    with e.begin() as c:
        c.execute(text("create table players (id, mlb_id)"))
        c.execute(text("create table seasons (id, player_id, year, level)"))
        c.execute(text("create table batting_stats (season_id, pa, hits, doubles, triples, home_runs, walks, hbp)"))
        c.execute(text("insert into players values (1, 101), (2, 102)"))
        c.execute(text("insert into seasons values (1,1,2027,'MLB'),(2,1,2027,'MLB'),(3,2,2027,'MLB'),(4,2,2027,'AAA')"))
        c.execute(text("insert into batting_stats values (1,50,20,0,0,5,5,0),(2,50,20,0,0,5,5,0),"
                       "(3,100,20,0,0,0,5,0),(4,300,150,0,0,50,50,0)"))
    d = IS.load_lines(e, "hitter", 2024, 2027).set_index("mlbam_id")
    assert d.loc[101, "n"] == 100 and d.loc[102, "n"] == 100   # AAA line left out
    assert d.loc[101, "rel"] == pytest.approx(-d.loc[102, "rel"]) and d.loc[101, "rel"] > 0


def _standings():
    names = [n for _, _, n in SN.TEAMS]
    return {"records": [{"teamRecords": [{"team": {"name": n}, "wins": 10, "losses": 8} for n in names]}]}


def test_standings_ingest(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/t.db")
    from diamond_projections.models import MLBStandings
    MLBStandings.__table__.create(e)

    class R:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    class C:
        def __init__(self, body): self.body = body
        def get(self, *a, **k): return R(self.body)

    assert len(parse_standings(_standings(), 2027)) == 30
    assert ingest_standings(e, 2027, client=C(_standings()), today=date(2027, 4, 20)) == 30
    with pytest.raises(RuntimeError):     # a partial pull keeps the last good one
        ingest_standings(e, 2027, client=C({"records": []}))
    st = pd.read_sql("select * from mlb_standings", e)
    assert IS.season_progress(2027, date(2027, 4, 20), st).remaining == pytest.approx(1 - 18 / 162)


class TestFortyMan:
    kw = dict(roster_as_of="2026-12-23", move=None)

    def test_free_agent_or_minor_leaguer_on_a_40_man_is_under_control(self):
        f = SN.apply_40man
        assert f("free_agent", None, roster_org="ATH", service=0.9, **self.kw) == ("pre_arb", "ATH")
        assert f("minor_league", "LAD", roster_org="LAD", service=0.1, **self.kw) == ("pre_arb", "LAD")
        assert f("free_agent", None, roster_org="CLE", service=2.8, **self.kw) == ("arb", "CLE")   # Super Two
        assert f("free_agent", None, roster_org="CLE", service=7.0, **self.kw) == ("guaranteed", "CLE")

    def test_contract_statuses_stand_but_the_club_is_current(self):
        assert SN.apply_40man("guaranteed", "NYM", roster_org="BOS", service=7, **self.kw) == ("guaranteed", "BOS")

    def test_off_every_roster_changes_nothing_unless_outrighted(self):
        assert SN.apply_40man("free_agent", None, roster_org=None, service=3, **self.kw) == ("free_agent", None)
        assert SN.apply_40man("pre_arb", "HOU", roster_org=None, service=1, **self.kw) == ("pre_arb", "HOU")
        mv = {"date": "2026-11-17", "description": "Houston Astros sent LF X outright to Sugar Land."}
        assert SN.apply_40man("pre_arb", "HOU", roster_org=None, service=1, roster_as_of="2026-12-23",
                              move=mv) == ("minor_league", "HOU")

    def test_a_newer_move_or_no_roster_data_wins(self):
        mv = {"date": "2026-12-24", "description": "released"}
        assert SN.apply_40man("free_agent", None, roster_org="ATH", service=1, roster_as_of="2026-12-23",
                              move=mv) == ("free_agent", None)
        assert SN.apply_40man("minor_league", "LAD", roster_org=None, service=1, roster_as_of="",
                              move=None) == ("minor_league", "LAD")


def _backup_module():
    p = Path(__file__).resolve().parent.parent / "scripts" / "backup_db.py"
    spec = importlib.util.spec_from_file_location("backup_db", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_backup_restores_and_leaves_the_source_alone(tmp_path):
    import gzip
    B = _backup_module()
    db = tmp_path / "diamond.db"
    c = sqlite3.connect(db)
    c.execute("create table contracts (id)")
    c.execute("create table player_comps (id)")
    c.execute("insert into contracts values (1)")
    c.execute("insert into player_comps values (1)")
    c.commit()
    out = B.back_up(db, tmp_path / "b", date(2026, 12, 24))
    (tmp_path / "r.db").write_bytes(gzip.decompress(out.read_bytes()))
    r = sqlite3.connect(tmp_path / "r.db")
    assert r.execute("select count(*) from contracts").fetchone() == (1,)
    assert r.execute("select count(*) from player_comps").fetchone() == (0,)
    assert c.execute("select count(*) from player_comps").fetchone() == (1,)


def test_backup_retention():
    B = _backup_module()
    names = [f"diamond-2026-{m:02d}-{d:02d}.db.gz" for m in range(3, 13) for d in (1, 2, 28)] + ["notes.txt"]
    gone = set(B.stale(names))
    left = [n for n in names if n not in gone]
    assert "notes.txt" in left and "diamond-2026-12-28.db.gz" in left
    assert "diamond-2026-07-01.db.gz" in left and "diamond-2026-06-01.db.gz" in gone
    assert len(left) == 1 + 5 + 5   # notes, the five newest, five other months' firsts


def test_backup_stays_out_of_icloud_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("DIAMOND_BACKUP_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "Library/Mobile Documents/com~apple~CloudDocs").mkdir(parents=True)
    assert _backup_module().backup_dir() == tmp_path / "Diamond Projections backups"
