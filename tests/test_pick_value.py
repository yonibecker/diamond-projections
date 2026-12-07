"""pick_value: curve fit, recentring and the /draft-picks body on a toy DB."""

import numpy as np
import pytest
from sqlalchemy import create_engine, text

from diamond_projections import pick_value as PV


def test_recentre_keeps_busts_and_hits_target():
    x = np.array([-2.0, -2.0, 0.0, 10.0, 30.0])
    y = PV._recentre(x, 10.0)
    assert y.mean() == pytest.approx(10.0)
    assert list(y[:3]) == [-2.0, -2.0, 0.0]
    assert y[4] / y[3] == pytest.approx(3.0)


def test_fit_curve_is_non_increasing():
    rng = np.random.default_rng(0)
    pick = rng.integers(1, PV.MAX_PICK + 1, 2000)
    y = 60 * pick ** -0.7 + rng.normal(0, 5, pick.size)
    m = PV._fit_curve(pick, y)
    assert len(m) == PV.MAX_PICK
    assert np.all(np.diff(m) <= 1e-9)
    assert m[0] == pytest.approx(60, rel=0.25)


@pytest.fixture()
def con():
    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE players (mlb_id INT, draft_year INT, draft_pick INT, signing_bonus FLOAT)"))
        c.execute(text("CREATE TABLE fg_batting_seasons (mlbam_id INT, year INT, war FLOAT)"))
        c.execute(text("CREATE TABLE fg_pitching_seasons (mlbam_id INT, year INT, war FLOAT)"))
        rows, bat = [], []
        mid = 1
        for year in PV.DRAFTS:
            for pick in range(1, PV.MAX_PICK + 1):
                rows.append((mid, year, pick, None))
                if pick % 3 == 0:  # a third reach MLB; earlier picks are better
                    for k in range(6):
                        bat.append((mid, year + 3 + k, 6.0 / pick ** 0.5))
                mid += 1
        for year in PV.BONUS_DRAFTS:
            for pick in range(1, PV.MAX_PICK + 1):
                rows.append((mid, year, pick, 8e6 / pick ** 0.5))
                mid += 1
        c.execute(text("INSERT INTO players VALUES (:a,:b,:c,:d)"),
                  [dict(zip("abcd", r)) for r in rows])
        c.execute(text("INSERT INTO fg_batting_seasons VALUES (:a,:b,:c)"),
                  [dict(zip("abc", r)) for r in bat])
        yield c


def test_pick_values_body(con):
    body = PV.pick_values(con, 2026)
    items = body["items"]
    assert [i["pick"] for i in items] == list(range(1, PV.MAX_PICK + 1))
    assert body["drafts"] == [PV.DRAFTS[0], PV.DRAFTS[-1]]
    means = [i["surplus_m"]["mean"] for i in items]
    assert means[0] > means[39] > means[-1]
    first = items[0]
    assert first["bonus_m"] > items[-1]["bonus_m"] > 0
    assert len(first["dist"]["surplus_m"]) == 50
    for i in items:
        b = i["surplus_m"]
        assert b["p10"] <= b["p50"] <= b["p90"]
        assert 0 <= i["p_mlb"] <= 1
