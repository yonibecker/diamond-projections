"""Tests for contract ingest (FG RosterResource parsing) and surplus value.

Parsing runs against a trimmed real payroll page
(``fixtures/fg_payroll_yankees_trimmed.html``, fetched 2026-11-12) and
needs no network. The valuation tests exercise ``value.surplus_value``
edge cases: negative surplus, each option type, opt-outs, and players
with no contract on file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from diamond_projections import contract_ingest as ci
from diamond_projections import value as V
from diamond_projections.models import Base, Contract, Player
from diamond_projections.value import ContractYear, surplus_value

FIXTURE = Path(__file__).parent / "fixtures" / "fg_payroll_yankees_trimmed.html"
M = 1e6


@pytest.fixture(scope="module")
def parsed():
    season, records = ci.extract_payroll(FIXTURE.read_text())
    rows, skipped = ci.parse_contract_records(records, "yankees", season)
    return season, rows, skipped


def _rows_for(rows, name_id, season):
    return [r for r in rows if r["mlb_id"] == name_id and r["season"] == season]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
class TestParsing:
    STANTON, BELLINGER, VOLPE, SCHLITTLER = 519317, 641355, 683011, 693645

    def test_page_season_and_records(self, parsed):
        season, rows, skipped = parsed
        assert season == 2027
        assert not skipped
        assert {r["mlb_id"] for r in rows} >= {self.STANTON, self.VOLPE}

    def test_club_option_with_buyout(self, parsed):
        (r,) = _rows_for(parsed[1], self.STANTON, 2028)
        assert r["status"] == V.STATUS_CLUB_OPTION
        assert r["option_type"] == "club"
        assert r["salary"] == 25_000_000
        assert r["option_buyout"] == 10_000_000
        assert r["is_guaranteed"] is False

    def test_opt_out_and_post_opt_out_both_map_to_opt_out(self, parsed):
        rows = parsed[1]
        assert _rows_for(rows, self.BELLINGER, 2028)[0]["status"] == V.STATUS_OPT_OUT
        assert _rows_for(rows, self.BELLINGER, 2030)[0]["raw_type"] == "POST OPT OUT"
        assert _rows_for(rows, self.BELLINGER, 2030)[0]["status"] == V.STATUS_OPT_OUT
        assert _rows_for(rows, self.BELLINGER, 2031)[0]["status"] == V.STATUS_FREE_AGENT

    def test_arb_projection_used_as_salary(self, parsed):
        (r,) = _rows_for(parsed[1], self.VOLPE, 2027)
        assert r["status"] == V.STATUS_ARB and r["arb_year"] == 2
        assert r["salary"] == 4_000_000
        assert r["salary_source"] == "fg_arb_projection"
        # A later arb year has no figure, so it's left for the valuation to model.
        (later,) = _rows_for(parsed[1], self.VOLPE, 2028)
        assert later["salary"] is None and later["arb_year"] == 3

    def test_pre_arb_gets_league_minimum(self, parsed):
        (r,) = _rows_for(parsed[1], self.SCHLITTLER, 2027)
        assert r["status"] == V.STATUS_PRE_ARB
        assert r["salary"] == V.league_minimum(2027)
        assert r["salary_source"] == "modeled_league_min"

    def test_service_time_parsed(self, parsed):
        (r,) = _rows_for(parsed[1], self.VOLPE, 2027)
        assert r["service_time_raw"] == "3.000"
        assert r["service_years"] == pytest.approx(3.0)

    def test_unknown_type_is_skipped_and_counted(self):
        rec = {"contractSummary": {"MLBAMID": 1, "ContractId": 9, "ContractType": "X"},
               "contractYears": [{"Season": 2027, "Type": "WEIRD NEW TYPE", "Salary": 1}]}
        rows, skipped = ci.parse_contract_records([rec], "t", 2027)
        assert rows == [] and skipped["type:WEIRD NEW TYPE"] == 1

    @pytest.mark.parametrize("raw, status, guaranteed", [
        ("VESTING", V.STATUS_VESTING_OPTION, False),
        ("VESTING/CLUB", V.STATUS_VESTING_OPTION, False),
        ("CLUB OPTION (NON-GUARANT", V.STATUS_CLUB_OPTION, False),
        ("PRE-ARB (PLACEHOLDER)", V.STATUS_PRE_ARB, False),
        ("FREE AGENT (DISPLAYED)", V.STATUS_FREE_AGENT, False),
        ("FREE AGENT (NOT DISPLAYE", V.STATUS_FREE_AGENT, False),
        ("NOT 40 MAN", V.STATUS_GUARANTEED, True),
    ])
    def test_2027_label_variants_map(self, raw, status, guaranteed):
        rec = {"contractSummary": {"MLBAMID": 1, "ContractId": 9, "ContractType": "X"},
               "contractYears": [{"Season": 2028, "Type": raw, "Salary": 5_000_000}]}
        rows, skipped = ci.parse_contract_records([rec], "t", 2027)
        assert not skipped
        (r,) = rows
        assert r["status"] == status and r["is_guaranteed"] is guaranteed
        assert r["raw_type"] == raw

    def test_chrome_view_source_save_is_unwrapped(self):
        raw = FIXTURE.read_text()
        import html as _html
        cells = "".join(
            f'<tr><td class="line-number" value="{i}"></td><td class="line-content">'
            f'<span class="html-tag">{_html.escape(line)}</span><br></td></tr>'
            for i, line in enumerate(raw.split("\n"), 1))
        wrapped = f"<html><body><div class=\"source-container\"><table><tbody>{cells}</tbody></table></div></body></html>"
        assert ci.extract_payroll(wrapped) == ci.extract_payroll(raw)

    def test_schema_change_raises(self):
        html = ('<script id="__NEXT_DATA__">{"props":{"pageProps":{"dehydratedState":'
                '{"queries":[{"state":{"data":{"dataContract":[{"contractSummary":{},'
                '"contractYears":[]}]}}}]}}}}</script>')
        with pytest.raises(RuntimeError, match="schema changed"):
            ci.extract_payroll(html)

    def test_cloudflare_challenge_detected(self):
        html = "<html><title>Just a moment...</title><script>window._cf_chl_opt={}</script>"
        with pytest.raises(ci.FetchBlocked):
            ci.extract_payroll(html)


class TestServiceTime:
    @pytest.mark.parametrize("raw,expected", [
        ("3.000", 3.0), ("2.103", 2 + 103 / 172), ("0.082", 82 / 172),
        ("1.1", 1 + 100 / 172), (None, None), ("", None), ("abc", None),
    ])
    def test_parse(self, raw, expected):
        got = V.parse_service_time(raw)
        assert got == (pytest.approx(expected) if expected is not None else None)


# ---------------------------------------------------------------------------
# DB persistence
# ---------------------------------------------------------------------------
class TestIngestPersistence:
    def test_from_dir_snapshot_replace(self, tmp_path, monkeypatch):
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        Sess = sessionmaker(bind=engine)
        s = Sess()
        s.add(Player(id=1, mlb_id=519317, name_first="Giancarlo",
                   name_last="Stanton", name_full="Giancarlo Stanton"))
        # A stale row that the snapshot should wipe.
        s.add(Contract(mlb_id=519317, season=2035, status="guaranteed",
                       fg_contract_id=1))
        s.commit()
        s.close()
        monkeypatch.setattr(ci, "Session", Sess)
        (tmp_path / "yankees.html").write_text(FIXTURE.read_text())

        counts = ci.ingest_contracts(("yankees", "mets"), from_dir=tmp_path)
        assert counts["teams_ok"] == ["yankees"]
        assert counts["teams_failed"] == ["mets"]
        assert counts["players"] == 5 and counts["matched_players"] == 1

        s = Sess()
        assert s.query(Contract).filter_by(season=2035).count() == 0
        rows = (s.query(Contract).filter(Contract.mlb_id == 519317, Contract.season >= 2027)
                .order_by(Contract.season).all())
        assert [c.status for c in rows] == ["guaranteed", "club_option"]
        assert s.query(Contract).filter_by(mlb_id=519317).first().player_id == 1
        s.close()


# ---------------------------------------------------------------------------
# Valuation
# ---------------------------------------------------------------------------
class TestSurplusValue:
    def test_dollars_per_war_is_flat_8m(self):
        assert V.DOLLARS_PER_WAR == 8_000_000

    def test_guaranteed_positive_and_negative(self):
        c = [ContractYear(2027, "guaranteed", 20 * M), ContractYear(2028, "guaranteed", 20 * M)]
        r = surplus_value({2027: 4.0, 2028: 1.0}, c)
        assert r.point == pytest.approx((32 - 20) + (8 - 20))  # 12 - 12 = 0
        r = surplus_value({2027: 0.5, 2028: 0.5}, c)
        assert r.point == pytest.approx(-32.0)

    def test_dead_money_when_projection_ends(self):
        c = [ContractYear(2027, "guaranteed", 30 * M), ContractYear(2028, "guaranteed", 30 * M)]
        r = surplus_value({2027: 2.0}, c)
        assert r.point == pytest.approx(16 - 30 - 30)

    def test_free_agent_year_ends_control(self):
        c = [ContractYear(2027, "guaranteed", 10 * M), ContractYear(2028, "free_agent")]
        r = surplus_value({2027: 2.0, 2028: 5.0, 2029: 5.0}, c)
        assert r.point == pytest.approx(6.0) and r.controlled_seasons == 1

    def test_club_option_exercised_when_value_exceeds_salary(self):
        c = [ContractYear(2027, "club_option", 15 * M, buyout=2 * M)]
        r = surplus_value({2027: 3.0}, c)
        assert r.by_season[0].decision == "exercised"
        assert r.point == pytest.approx(24 - 15)

    def test_club_option_declined_pays_buyout_and_ends_control(self):
        c = [ContractYear(2027, "club_option", 25 * M, buyout=10 * M),
             ContractYear(2028, "club_option", 25 * M, buyout=0)]
        r = surplus_value({2027: 1.0, 2028: 5.0}, c)
        assert r.by_season[0].decision == "declined"
        assert len(r.by_season) == 1  # 2028 never reached
        assert r.point == pytest.approx(-10.0)

    def test_player_option_only_hurts_club(self):
        c = [ContractYear(2027, "player_option", 20 * M, buyout=1 * M)]
        # Player is worth more than the option → declines, takes buyout.
        assert surplus_value({2027: 4.0}, c).point == pytest.approx(-1.0)
        # Player is worth less → opts in, club eats the overpay.
        assert surplus_value({2027: 1.0}, c).point == pytest.approx(8 - 20)

    def test_mutual_option_always_bought_out(self):
        c = [ContractYear(2027, "mutual_option", 10 * M, buyout=1.5 * M)]
        assert surplus_value({2027: 3.0}, c).point == pytest.approx(-1.5)

    def test_opt_out_player_walks_when_underpaid(self):
        c = [ContractYear(2027, "guaranteed", 20 * M),
             ContractYear(2028, "opt_out", 20 * M), ContractYear(2029, "opt_out", 20 * M)]
        r = surplus_value({2027: 4.0, 2028: 4.0, 2029: 4.0}, c)
        assert r.by_season[-1].decision == "opted-out"
        assert r.point == pytest.approx(32 - 20)

    def test_opt_out_player_stays_when_overpaid(self):
        c = [ContractYear(2027, "opt_out", 20 * M), ContractYear(2028, "opt_out", 20 * M)]
        r = surplus_value({2027: 1.0, 2028: 1.0}, c)
        assert r.point == pytest.approx(2 * (8 - 20))

    def test_arb_modeled_from_war_share(self):
        c = [ContractYear(2027, "arb", None, arb_year=2)]
        r = surplus_value({2027: 3.0}, c)
        assert r.point == pytest.approx(24 * (1 - V.ARB_SHARE_OF_VALUE[2]))

    def test_arb_known_salary_used_and_non_tender(self):
        c = [ContractYear(2027, "arb", 4 * M, arb_year=1), ContractYear(2028, "arb", 6 * M)]
        r = surplus_value({2027: 2.0, 2028: 0.2}, c)
        assert r.by_season[-1].decision == "non-tendered"
        assert r.point == pytest.approx(16 - 4)

    def test_no_contract_uses_default_schedule(self):
        # 0 service: 3 pre-arb at league minimum, then 3 arb, then FA.
        war = {2027 + i: 2.0 for i in range(8)}
        r = surplus_value(war, None)
        assert r.controlled_seasons == 6
        lm = V.league_minimum(2027)
        pre = 3 * (16 * M - lm)
        arb = sum(16 * M * (1 - V.ARB_SHARE_OF_VALUE[n]) for n in (1, 2, 3))
        assert r.point == pytest.approx((pre + arb) / M)

    def test_no_contract_with_service_time(self):
        sched = V.default_control_schedule(2027, service_years=4.5)
        assert [(c.status, c.arb_year) for c in sched] == [
            ("arb", 1), ("arb", 2), ("free_agent", None)]

    def test_samples_give_bands(self):
        c = [ContractYear(2027, "guaranteed", 16 * M)]
        r = surplus_value({2027: [0.0, 1.0, 2.0, 3.0, 4.0]}, c)
        assert r.point == pytest.approx(0.0)
        assert r.p10 < r.p50 < r.p90
        assert r.p50 == pytest.approx(0.0)

    def test_option_decision_uses_mean_not_per_sample(self):
        # Mean 2.5 WAR = $20M > $15M option, so it's exercised for every
        # sample, including the 0-WAR one.
        c = [ContractYear(2027, "club_option", 15 * M, buyout=1 * M)]
        r = surplus_value({2027: [0.0, 5.0]}, c)
        assert r.by_season[0].decision == "exercised"
        assert r.p10 < 0

    def test_mismatched_sample_lengths_raise(self):
        with pytest.raises(ValueError):
            surplus_value({2027: [1, 2], 2028: [1, 2, 3]}, None)

    def test_empty_projection_no_contract_is_zero(self):
        assert surplus_value({}, None).point == 0.0

    def test_bad_status_rejected(self):
        with pytest.raises(ValueError):
            ContractYear(2027, "not_a_status")

    def test_league_minimum_carries_forward(self):
        assert V.league_minimum(2030) == V.LEAGUE_MINIMUM_BY_SEASON[2026]


class TestDeferrals:
    def _rec(self, short=None, long=None):
        summ = {"MLBAMID": 660271, "ContractId": 4011, "ContractType": "Free Agent",
                "ContractSummaryPayrollNote": short, "LongContractSummaryPayrollNote": long}
        return {"contractSummary": summ,
                "contractYears": [{"Season": 2027, "Type": "GUARANTEED", "Salary": 70_000_000,
                                   "TotalCBTHit": 46_078_769}]}

    def test_deferral_note_and_cbt_hit_ingested(self):
        long = "$68 million deferred annually, to be paid 10 years after the contract year"
        rows, _ = ci.parse_contract_records([self._rec("Deferrals lower AAV", long)], "dodgers", 2027)
        (r,) = rows
        assert r["deferral_note"] == long
        assert r["cbt_hit"] == pytest.approx(46_078_769)
        assert r["salary"] == pytest.approx(70_000_000)      # cash figure unchanged

    def test_no_deferral_note_without_deferrals(self):
        rows, _ = ci.parse_contract_records([self._rec("Full no-trade clause", None)], "t", 2027)
        assert rows[0]["deferral_note"] is None

    def test_short_note_alone_counts(self):
        assert ci.deferral_note({"ContractSummaryPayrollNote": "Deferrals lower AAV"}) == \
            "Deferrals lower AAV"


class TestIncentives:
    def test_empty_lists_give_none(self):
        assert ci.incentive_note({"incentives": [], "incentivesAll": []}) is None
        assert ci.incentive_note({}) is None

    def test_strings_and_dicts_joined(self):
        rec = {"incentivesAll": ["$250K for 150 IP", {"Description": "$500K for Cy Young"},
                                 "$250K for 150 IP"]}
        assert ci.incentive_note(rec) == "$250K for 150 IP; $500K for Cy Young"

    def test_unknown_dict_kept_as_json(self):
        assert ci.incentive_note({"incentives": [{"amt": 1}]}) == '{"amt": 1}'

    def test_stored_on_every_season_row(self):
        rec = TestDeferrals()._rec()
        rec["incentivesAll"] = ["$1M for 500 PA"]
        rows, _ = ci.parse_contract_records([rec], "t", 2027)
        assert rows[0]["incentive_note"] == "$1M for 500 PA"


def test_contract_fields_report_cash_and_present_value():
    from diamond_projections.snapshot import contract_fields
    rows = [ContractYear(season=s, status=V.STATUS_GUARANTEED, salary=46_000_000,
                         nominal_salary=70_000_000) for s in (2027, 2028)]
    cf = contract_fields(rows, 2027)
    assert cf["guaranteed_remaining_m"] == pytest.approx(140.0)     # nominal
    assert cf["aav_m"] == pytest.approx(70.0)
    assert cf["guaranteed_remaining_pv_m"] == pytest.approx(92.0)   # present value
    plain = contract_fields([ContractYear(season=2027, status=V.STATUS_GUARANTEED,
                                          salary=10_000_000)], 2027)
    assert plain["guaranteed_remaining_pv_m"] is None


def test_deferred_deal_costs_present_value_in_surplus():
    war = {2027: 5.0}
    pv = surplus_value(war, [ContractYear(2027, V.STATUS_GUARANTEED, salary=46_000_000,
                                          nominal_salary=70_000_000)], start_season=2027)
    cash = surplus_value(war, [ContractYear(2027, V.STATUS_GUARANTEED, salary=70_000_000)],
                         start_season=2027)
    assert pv.point == pytest.approx(cash.point + 24.0)   # $70M cash vs $46M present value


def test_super_two_inferred_for_players_who_cross_into_the_band():
    # 1.9 years (1 yr 155 days) reaches 2.9 after 2027, Super Two: 2028 is arb year 1.
    s = V.default_control_schedule(2027, service_years=1.9)
    assert [c.status for c in s] == ["pre_arb", "arb", "arb", "arb", "arb", "free_agent"]
    # 1.5 years reaches 2.5: not Super Two, three pre-arb years in all.
    s = V.default_control_schedule(2027, service_years=1.5)
    assert [c.status for c in s][:3] == ["pre_arb", "pre_arb", "arb"]
    assert [c.arb_year for c in s if c.status == "arb"] == [1, 2, 3]


def test_super_two_inferred_from_service():
    # 2.140 of service after the season: Super Two, so four arb years.
    s = V.default_control_schedule(2027, service_years=2 + 140 / V.SERVICE_DAYS_PER_YEAR)
    assert [c.status for c in s] == [V.STATUS_ARB] * 4 + [V.STATUS_FREE_AGENT]
    # 2.100: below the cutoff, one more pre-arb year then three arb years.
    s = V.default_control_schedule(2027, service_years=2 + 100 / V.SERVICE_DAYS_PER_YEAR)
    assert [c.status for c in s] == [V.STATUS_PRE_ARB] + [V.STATUS_ARB] * 3 + [V.STATUS_FREE_AGENT]
    # Explicit flag still wins.
    s = V.default_control_schedule(2027, service_years=2.9, super_two=False)
    assert s[0].status == V.STATUS_PRE_ARB


def test_history_rows_written_only_on_moves():
    from datetime import date
    from diamond_projections.snapshot import history_rows

    def row(k, roc, war3=1.0, sur=5.0):
        return {"player_key": k, "roc_mean": roc, "war3_mean": war3, "surplus_mean": sur,
                "rank_roc": 1, "rank_war3": 1, "rank_surplus": 1, "org": "NYY",
                "contract_status": "arb"}

    last = {"a": (10.0, 1.0, 5.0, "4.1.0"), "b": (10.0, 1.0, 5.0, "4.1.0"),
            "c": (10.0, 1.0, 5.0, "4.0.0"), "d": (10.0, 1.0, 5.0, "4.1.0")}
    rows = history_rows(9, date(2026, 11, 16), "4.1.0",
                        [row("a", 10.05), row("b", 10.2), row("c", 10.0), row("d", 10.0, sur=5.6),
                         row("new", 3.0)], last)
    # a: noise; b: RoC moved; c: new model version; d: surplus moved; new: first row
    assert [r["player_key"] for r in rows] == ["b", "c", "d", "new"]
