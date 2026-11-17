"""Team-page helpers in api/store.py: payroll, non-tenders, Rule 5."""

from diamond_projections.api import store


def _p(pid, *, status="mlb", contract="arb", roc=5.0, rule5=None, seasons=()):
    band = {"p10": 0.0, "p50": roc, "p90": roc, "mean": roc}
    minors = contract == "minor_league"
    return {
        "id": pid, "name": pid, "position": "SS", "player_type": "hitter", "age": 25.0,
        "org": "NYY", "level": "AA" if minors else "MLB", "status": status, "contract_status": contract,
        "service_time": {"years": 0 if minors else 3, "days": 0, "decimal": 0.0 if minors else 3.0,
                         "display": "0.000" if minors else "3.000"},
        "ranks": {"roc_war": 1, "war_3yr": 1, "surplus": 1}, "rank_delta": None,
        "roc_war": band, "war_3yr": band, "surplus_m": band, "model_source": "mlb",
        "rule5_eligible_season": rule5, "surplus": {"by_season": list(seasons)},
    }


def _s(season, decision, cost, value=8.0, cbt=None, status="arb"):
    row = {"season": season, "status": status, "decision": decision, "war": value / 8,
           "value_m": value, "cost_m": cost, "surplus_m": value - cost}
    if cbt is not None:
        row["cbt_m"] = cbt
    return row


def test_payroll_counts_paid_seasons_only():
    players = [
        _p("a", seasons=[_s(2027, "guaranteed", 20.0, cbt=15.0, status="guaranteed")]),
        _p("b", seasons=[_s(2027, "controlled", 5.0), _s(2028, "non-tendered", 9.0)]),
        _p("c", seasons=[_s(2027, "declined", 1.0, status="club_option")]),  # buyout is paid
    ]
    pay = store._payroll(players, 2027)
    assert pay[0] == {"season": 2027, "cost_m": 26.0, "cbt_m": 21.0}
    assert pay[1] == {"season": 2028, "cost_m": 0.0, "cbt_m": 0.0}
    assert len(pay) == store.PAYROLL_YEARS


def test_non_tender_flags_thin_and_modeled_non_tenders():
    roster = [
        _p("thin", seasons=[_s(2027, "controlled", 7.0, value=8.0)]),    # 88% of value
        _p("fine", seasons=[_s(2027, "controlled", 3.0, value=8.0)]),    # 38%
        _p("cut", seasons=[_s(2027, "non-tendered", 9.0, value=4.0)]),
        _p("pre", seasons=[_s(2027, "controlled", 0.8, value=0.8, status="pre_arb")]),
    ]
    out = store._non_tender(roster, 2027)
    assert [r["id"] for r in out] == ["cut", "thin"]  # worst margin first
    assert out[0]["next"]["decision"] == "non-tendered"


def test_rule5_lists_eligible_minor_leaguers_off_the_40_man():
    players = [
        _p("new", contract="minor_league", status="prospect", roc=3.0, rule5=2026),
        _p("old", contract="minor_league", status="prospect", roc=6.0, rule5=2024),
        _p("later", contract="minor_league", status="prospect", roc=9.0, rule5=2027),
        _p("on40", contract="pre_arb", status="prospect", roc=9.0, rule5=2025),
    ]
    out = store._rule5(players, 2027)  # the December 2026 draft
    assert [r["id"] for r in out] == ["old", "new"]
    assert [r["newly_eligible"] for r in out] == [False, True]


def test_rule5_first_eligible():
    from diamond_projections.snapshot import rule5_first_eligible

    assert rule5_first_eligible(2022, 18) == 2026   # HS draftee / young IFA: 4 drafts later
    assert rule5_first_eligible(2023, 21) == 2026   # college draftee: 3
    assert rule5_first_eligible(None, 20) is None


def test_rule5_skips_players_already_protected():
    debuted = _p("debuted", contract="minor_league", status="prospect", rule5=2024)
    debuted["level"] = "MLB"
    added = _p("added", contract="minor_league", status="prospect", rule5=2024)
    added["level"], added["service_time"]["decimal"] = "AAA", 0.0
    added["latest_move"] = {"date": "2026-11-14", "description": "Yankees selected the contract of X."}
    eligible = _p("eligible", contract="minor_league", status="prospect", rule5=2024)
    eligible["level"], eligible["service_time"]["decimal"] = "AAA", 0.0
    assert [r["id"] for r in store._rule5([debuted, added, eligible], 2027)] == ["eligible"]


def test_availability_tracks_unresolved_moves():
    import pandas as pd
    from diamond_projections.transaction_ingest import availability

    tx = pd.DataFrame([
        # designated, then outrighted: resolved
        {"tx_id": 1, "mlbam_id": 1, "date": "2026-11-01", "type_code": "DES", "from_org": None, "to_org": "NYY", "description": "a"},
        {"tx_id": 2, "mlbam_id": 1, "date": "2026-11-05", "type_code": "OUT", "from_org": None, "to_org": "NYY", "description": "b"},
        # designated, still pending
        {"tx_id": 3, "mlbam_id": 2, "date": "2026-11-06", "type_code": "DES", "from_org": None, "to_org": "SEA", "description": "c"},
        # elected free agency
        {"tx_id": 4, "mlbam_id": 3, "date": "2026-10-30", "type_code": "DFA", "from_org": "DET", "to_org": None, "description": "d"},
    ])
    a = availability(tx)
    assert set(a) == {2, 3}
    assert a[2]["kind"] == "designated" and a[2]["from_org"] == "SEA"
    assert a[3]["kind"] == "elected_fa" and a[3]["from_org"] == "DET"
