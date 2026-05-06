"""Tests for the BR register-page parser used by international ingest.

Pins the parser against a captured Yu Darvish register page, which has
seven NPB pitching seasons + seven NPB batting seasons (NPB had
pitchers bat in pre-DH years for Pacific League rules) and a long
MLB tail. The fixture exercises:
  - league code filtering (only JPPL/JPCL/KBO/CPBL/LMB rows are kept)
  - separate batting / pitching table extraction
  - integer / float field coercion
  - team_ID with embedded ``&nbsp;`` (Nippon&nbsp;Ham → "Nippon Ham")
"""

from __future__ import annotations

from pathlib import Path

from diamond_projections.international_ingest import (
    IntlSeasonRow,
    TARGET_LEAGUES,
    parse_register_page,
)

FIXTURE = Path(__file__).parent / "fixtures" / "bref_darvish_register.html"


class TestParseRegisterPage:
    def test_extracts_npb_pitching(self):
        """Darvish pitched in NPB 2005-2011 — 7 seasons. The parser
        must extract all 7 with non-null IP / ERA from the
        standard_pitching table."""
        rows = parse_register_page(FIXTURE.read_text())
        pitch = [r for r in rows if r.stat_kind == "pitching"]
        assert len(pitch) == 7, f"expected 7 NPB pitching seasons, got {len(pitch)}"
        # Years 2005-2011 inclusive
        years = sorted(r.year for r in pitch)
        assert years == list(range(2005, 2012))
        for r in pitch:
            assert r.league_code == "JPPL"
            assert r.team == "Nippon Ham", \
                f"team should strip nbsp: got {r.team!r}"
            assert r.ip is not None
            assert r.era is not None

    def test_marquee_pitching_values(self):
        """Pin a few specific rows so a parser regression fails loud:
        2008 (200.2 IP, 1.88 ERA — his Sawamura year), 2011
        (232.0 IP, 1.44 ERA — his last NPB year before the post)."""
        rows = parse_register_page(FIXTURE.read_text())
        by_year = {r.year: r for r in rows if r.stat_kind == "pitching"}
        r2008 = by_year[2008]
        assert r2008.ip == 200.2
        assert r2008.era == 1.88
        assert r2008.strikeouts_p == 208
        r2011 = by_year[2011]
        assert r2011.ip == 232.0
        assert r2011.era == 1.44
        assert r2011.walks_p == 36

    def test_extracts_npb_batting_too(self):
        """NPB pitchers batted in pre-DH years; Darvish has 7 batting
        rows (one per pitching year). Verify they show up too with
        the right stat_kind tag."""
        rows = parse_register_page(FIXTURE.read_text())
        bat = [r for r in rows if r.stat_kind == "batting"]
        assert len(bat) == 7
        for r in bat:
            assert r.league_code == "JPPL"
            assert r.year in range(2005, 2012)

    def test_skips_mlb_seasons(self):
        """No row with lg_ID outside TARGET_LEAGUES should leak through.
        Darvish has years of AL pitching (lg_ID=AL) which should NOT
        appear in the parsed output."""
        rows = parse_register_page(FIXTURE.read_text())
        for r in rows:
            assert r.league_code in TARGET_LEAGUES, \
                f"non-target league leaked: {r.league_code}"

    def test_returns_typed_dataclasses(self):
        rows = parse_register_page(FIXTURE.read_text())
        assert rows and all(isinstance(r, IntlSeasonRow) for r in rows)

    def test_position_and_games_populated(self):
        """Position comes from the standard_fielding table, games from
        the row's own G cell. Darvish is a pure pitcher across all 7
        NPB seasons; pos must be 'P' and games must be a positive int
        on every pitching row."""
        rows = parse_register_page(FIXTURE.read_text())
        pitch = [r for r in rows if r.stat_kind == "pitching"]
        for r in pitch:
            assert r.position == "P", (
                f"Darvish pitching season {r.year}: pos={r.position!r}"
            )
            assert r.games is not None and r.games > 0, (
                f"Darvish pitching season {r.year}: games={r.games}"
            )

    def test_pitcher_position_falls_back_when_no_fielding_row(self):
        """A pitching row whose (year, league, team) cell isn't in the
        fielding table still gets position='P' from the parser
        default — protects against BR pages where the fielding table
        is missing or sparse."""
        from diamond_projections.international_ingest import (
            _parse_pitching_row,
        )
        row_html = (
            '<tr>'
            '<td data-stat="year_ID">2020</td>'
            '<td data-stat="lg_ID">JPPL</td>'
            '<td data-stat="team_ID">Orix</td>'
            '<td data-stat="IP">180.0</td>'
            '<td data-stat="G">25</td>'
            '</tr>'
        )
        parsed = _parse_pitching_row(row_html)
        assert parsed is not None
        assert parsed.position == "P"
        assert parsed.games == 25


class TestParseEdgeCases:
    def test_empty_html_returns_empty_list(self):
        assert parse_register_page("") == []

    def test_no_target_league_rows(self):
        """A register page that has only MLB rows (no foreign-pro)
        should return an empty list."""
        html = """
        <table id="standard_pitching">
        <tr><td data-stat="year_ID">2020</td>
            <td data-stat="lg_ID">AL</td>
            <td data-stat="team_ID">Tex</td>
            <td data-stat="IP">180.0</td></tr>
        </table>"""
        assert parse_register_page(html) == []

    def test_year_id_required(self):
        """A row without year_ID should be skipped (header row,
        career-totals row, etc.)."""
        html = """
        <table id="standard_pitching">
        <tr><td data-stat="lg_ID">JPPL</td>
            <td data-stat="team_ID">Nippon Ham</td>
            <td data-stat="IP">200.2</td></tr>
        </table>"""
        assert parse_register_page(html) == []
