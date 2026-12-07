from types import SimpleNamespace

import pandas as pd

from diamond_projections import qualifying_offers as QO
from diamond_projections.snapshot import qo_eligible


def test_load_groups_by_player(tmp_path):
    p = tmp_path / "qo.csv"
    p.write_text("offseason,name,club,mlbam_id,decision\n"
                 "2014,Nelson Cruz,BAL,443558,rejected\n"
                 "2013,Nelson Cruz,TEX,443558,rejected\n"
                 "2026,Randy Arozarena,SEA,668227,rejected\n")
    qo = QO.load(p)
    assert [q["club"] for q in qo[443558]] == ["TEX", "BAL"]
    assert qo[668227] == [{"offseason": 2026, "club": "SEA", "decision": "rejected"}]


def test_missing_file_is_empty(tmp_path):
    assert QO.load(tmp_path / "nope.csv") == {}


def test_shipped_list_is_complete():
    qo = QO.load()
    rows = [q for v in qo.values() for q in v]
    assert len(rows) == 165                      # offers 2012-2026 (MLB.com)
    assert sum(q["decision"] == "accepted" for q in rows) == 20
    assert {q["decision"] for q in rows} == {"accepted", "rejected"}


def _inp(qo):
    bat = pd.DataFrame({"mlbam_id": [1, 2], "year": [2026, 2026], "team": ["SEA", "2 Tms"]})
    return SimpleNamespace(qo=qo, bat=bat, pit=bat.iloc[:0], data_through=2026)


def test_prior_qo_makes_ineligible():
    inp = _inp({1: [{"offseason": 2026, "club": "SEA", "decision": "rejected"}]})
    assert qo_eligible(inp, 1) is False


def test_one_club_without_qo_is_eligible():
    inp = _inp({})
    assert qo_eligible(inp, 1) is True
    assert qo_eligible(inp, 2) is False          # traded mid-season
