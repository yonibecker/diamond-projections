"""market.py: deal extraction (deferrals, buyouts), the AAV fit and estimates."""

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from diamond_projections import market as M


@pytest.fixture()
def con():
    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE contracts (fg_contract_id INT, mlb_id INT, season INT, salary FLOAT,"
                       " cbt_hit FLOAT, deferral_note TEXT, is_guaranteed BOOL, option_buyout FLOAT,"
                       " contract_type TEXT)"))
        c.execute(text("CREATE TABLE fg_batting_seasons (mlbam_id INT, year INT, war FLOAT)"))
        c.execute(text("CREATE TABLE fg_pitching_seasons (mlbam_id INT, year INT, war FLOAT)"))
        rows = [
            # 2 years x $20M + $2M buyout on a club option year.
            (1, 10, 2026, 20e6, 20e6, None, 1, None, "Free Agent"),
            (1, 10, 2027, 20e6, 20e6, None, 1, None, "Free Agent"),
            (1, 10, 2028, 25e6, None, None, 0, 2e6, "Free Agent"),
            # Deferred: priced at the CBT hit, not the cash.
            (2, 20, 2026, 70e6, 46e6, "deferred", 1, None, "Free Agent"),
            # An extension is not a free-agent deal.
            (3, 30, 2026, 30e6, 30e6, None, 1, None, "Extension"),
        ]
        c.execute(text("INSERT INTO contracts VALUES (:a,:b,:c,:d,:e,:f,:g,:h,:i)"),
                  [dict(zip("abcdefghi", r)) for r in rows])
        c.execute(text("INSERT INTO fg_batting_seasons VALUES (10, 2025, 3.0), (10, 2024, 2.0),"
                       " (10, 2023, 1.0), (20, 2025, 9.0), (30, 2025, 5.0), (20, 2020, 1.0)"))
        yield c


def test_deals(con):
    war = M.season_war(con)
    assert war[(20, 2020)] == pytest.approx(162 / 60)  # 2020 prorated
    d = M.deals(con, war).set_index("cid")
    assert set(d.index) == {1, 2}
    assert d.loc[1, "aav_m"] == pytest.approx(21.0)  # (40 + 2) / 2
    assert d.loc[1, "wwar"] == pytest.approx((5 * 3 + 4 * 2 + 3 * 1) / 12)
    assert d.loc[2, "aav_m"] == pytest.approx(46.0)


def test_fit_and_estimate():
    d = pd.DataFrame({"wwar": [0.2] + [w / 2 for w in range(1, 16)], "first_season": 2026})
    d["aav_m"] = 5 + 4 * d["wwar"]
    d.loc[0, "aav_m"] = 50.0  # below min_wwar: ignored by the fit
    m = M.fit(d)
    assert m["n_deals"] == 15
    assert m["intercept_m"] == pytest.approx(5.0)
    assert m["per_war_m"] == pytest.approx(4.0)
    assert M.estimate(m, 3.0) == {"wwar": 3.0, "aav_m": 17.0}
    assert M.estimate(m, 0.4) is None
    assert M.estimate(None, 3.0) is None
    assert M.fit(d.head(5)) is None
