"""Roster moves from the StatsAPI transactions feed."""
from datetime import date

import pandas as pd

from diamond_projections import transaction_ingest as TI


def _tx(tx_id, d, mlbam, code, desc, to_org=None, from_org=None):
    return {"tx_id": tx_id, "date": date.fromisoformat(d), "mlbam_id": mlbam, "type_code": code,
            "description": desc, "to_org": to_org, "from_org": from_org}


def test_to_rows_resolves_parent_orgs():
    raw = [{"id": 5, "date": "2026-11-03", "effectiveDate": "2026-11-03", "typeCode": "CLW",
            "typeDesc": "Claimed Off Waivers", "person": {"id": 99},
            "fromTeam": {"id": 113}, "toTeam": {"id": 136},
            "description": "Seattle Mariners claimed 1B X off waivers from Cincinnati Reds."},
           {"id": 6, "date": "2026-11-04", "typeCode": "TR", "person": {"id": 98},
            "fromTeam": {"id": 9001}, "toTeam": {"id": 9002}, "description": "winter league"}]
    rows = TI.to_rows(raw, {113: "CIN", 136: "SEA"})
    assert rows[0]["to_org"] == "SEA" and rows[0]["from_org"] == "CIN"
    assert rows[1]["to_org"] is None and rows[1]["from_org"] is None


def test_latest_move_rules():
    tx = pd.DataFrame([
        _tx(1, "2026-10-05", 10, "DFA", "LF A elected free agency.", to_org="KC"),
        _tx(2, "2026-11-10", 10, "SFA", "Seattle Mariners signed free agent LF A.", to_org="SEA"),
        _tx(3, "2026-11-02", 11, "SFA", "Padres signed free agent RHP B to a minor league contract.",
            to_org="SD"),
        _tx(4, "2026-11-05", 12, "TR", "Arizona traded RHP C to St. Louis.", to_org="STL",
            from_org="ARI"),
        _tx(5, "2026-11-06", 13, "RET", "SS D retired.", to_org="SF"),
        _tx(6, "2026-11-07", 14, "TR", "winter league trade"),          # no MLB org: skipped
        _tx(7, "2026-11-08", 15, "SC", "activated from the IL", to_org="NYY"),  # not a move
    ])
    m = TI.latest_moves(tx)
    assert m[10]["kind"] == "signed" and m[10]["org"] == "SEA" and not m[10]["minor"]
    assert m[11]["minor"] and m[11]["org"] == "SD"
    assert m[12] == {**m[12], "kind": "joined", "org": "STL"}
    assert m[13]["kind"] == "retired" and m[13]["org"] is None
    assert 14 not in m and 15 not in m


def test_stale_contract_orgs_since_page_saved():
    con = pd.DataFrame({"mlb_id": [10, 20], "team": ["mariners", "padres"],
                        "as_of": [date(2026, 11, 12), date(2026, 11, 12)]})
    tx = pd.DataFrame([
        _tx(1, "2026-11-10", 30, "TR", "before the save", to_org="SEA"),
        _tx(2, "2026-11-13", 31, "SFA", "Mariners signed free agent RHP E.", to_org="SEA"),
        _tx(3, "2026-11-13", 32, "SFA", "Padres signed RHP F to a minor league contract.",
            to_org="SD"),
        _tx(4, "2026-11-14", 33, "REL", "a minor leaguer released", to_org="SD"),
        _tx(5, "2026-11-14", 20, "REL", "Padres released RHP G.", to_org="SD"),
    ])
    stale = TI.stale_contract_orgs(tx, con)
    assert set(stale) == {"SEA", "SD"}
    assert len(stale["SEA"]) == 1 and len(stale["SD"]) == 1   # minor-league deal / non-page release ignored


def test_mlb_il_days_from_placements_and_activations():
    tx = pd.DataFrame([
        {"tx_id": 1, "date": "2026-04-04", "effective_date": "2026-04-04", "mlbam_id": 7,
         "to_team_id": 121, "from_team_id": None,
         "description": "New York Mets placed RF X on the 10-day injured list."},
        {"tx_id": 2, "date": "2026-04-20", "effective_date": "2026-04-20", "mlbam_id": 7,
         "to_team_id": 121, "from_team_id": None,
         "description": "New York Mets transferred RF X from the 10-day to the 60-day injured list."},
        {"tx_id": 3, "date": "2026-05-24", "effective_date": "2026-05-24", "mlbam_id": 7,
         "to_team_id": 121, "from_team_id": None,
         "description": "New York Mets activated RF X from the 60-day injured list."},
        {"tx_id": 4, "date": "2026-09-01", "effective_date": "2026-09-01", "mlbam_id": 8,
         "to_team_id": 121, "from_team_id": None,
         "description": "New York Mets placed LHP Y on the 15-day injured list."},
        {"tx_id": 5, "date": "2026-06-01", "effective_date": "2026-06-01", "mlbam_id": 9,
         "to_team_id": 505, "from_team_id": None,   # a minor-league club: not MLB IL time
         "description": "Syracuse Mets placed C Z on the 7-day injured list."},
    ])
    il = TI.mlb_il_days(tx).set_index("mlbam_id")["il_days"]
    assert il[7] == 50          # Apr 4 -> May 24; the 60-day transfer continues the stint
    assert il[8] == 30          # open stint runs to season's end (Oct 1)
    assert 9 not in il.index


def _otx(rows):
    df = pd.DataFrame([_tx(i, d, m, c, "") for i, (d, m, c) in enumerate(rows)])
    df["effective_date"] = None
    return df


def test_option_years_needs_20_days_and_spans_seasons():
    tx = _otx([
        ("2023-04-26", 1, "OPT"), ("2023-06-02", 1, "CU"),   # 37 days: used
        ("2024-05-01", 1, "OPT"), ("2024-05-05", 1, "CU"),   # 4 days ...
        ("2024-09-20", 1, "OPT"),                            # + 11 = 15 in 2024: not used
        ("2025-04-25", 1, "CU"),                             # ... + 36 in 2025: 2025 used
        ("2022-06-01", 2, "SE"), ("2022-06-10", 2, "OPT"), ("2022-08-01", 2, "OUT"),
        ("2021-05-01", 3, "CU"),                             # never optioned
    ])
    assert TI.option_years(tx) == {1: [2023, 2025], 2: [2022]}
    assert TI.option_years(pd.DataFrame()) == {}


def test_options_summary():
    o = TI.options_summary([2023, 2024], True, 2.4)
    assert o == {"on_40man": True, "used": [2023, 2024], "left": 1, "optionable": True}
    assert TI.options_summary([2019, 2020, 2021, 2022], True, 3.0)["left"] == 0
    assert TI.options_summary([], True, 5.2)["optionable"] is False
