"""Tests for the BR bonus-backfill scraper.

Pins parser behavior against a captured BR round-1 page. The fixture
covers the 2014 first round — Brady Aiken (pick 1, didn't sign, no
bonus row), Tyler Kolek (pick 2, $6M), Carlos Rodón (pick 3, $6.58M),
plus accented-name handling (Rodón).
"""

from __future__ import annotations

from pathlib import Path

from diamond_projections.bonus_backfill import DraftPick, _normalize_name, parse_page

FIXTURE = Path(__file__).parent / "fixtures" / "bref_2014_round1.html"


def _by_pick(picks):
    return {p.pick_in_round: p for p in picks}


class TestParseBrefPage:
    def test_extracts_round_one_picks(self):
        html = FIXTURE.read_text()
        picks = parse_page(html, year=2014)
        # Round 1 of 2014 had 41 selections; Brady Aiken (pick 1) didn't
        # sign so has no bonus and is correctly skipped — leaves 40.
        assert len(picks) == 40, f"expected 40 picks with bonus, got {len(picks)}"
        assert all(isinstance(p, DraftPick) for p in picks)

    def test_marquee_picks_match_known_values(self):
        """Pin specific (name, bonus) pairs so a parser regression
        fails loudly. Values are from the captured page, which mirrors
        BR's published bonuses for 2014 first-round picks."""
        picks = _by_pick(parse_page(FIXTURE.read_text(), year=2014))
        # Tyler Kolek — pick 2, signed $6M with the Marlins
        assert picks[2].name == "Tyler Kolek"
        assert picks[2].bonus == 6_000_000
        # Carlos Rodón — pick 3, signed $6.582M with the White Sox.
        # Pinning the accented name catches encoding regressions.
        assert picks[3].name == "Carlos Rodón"
        assert picks[3].bonus == 6_582_000
        # Kyle Schwarber — pick 4, $3.125M with the Cubs
        assert picks[4].name == "Kyle Schwarber"
        assert picks[4].bonus == 3_125_000

    def test_year_and_round_attached(self):
        """Caller passes ``year``; round comes from the row's
        draft_round cell. Verify both land on the DraftPick."""
        picks = parse_page(FIXTURE.read_text(), year=2014)
        for p in picks:
            assert p.year == 2014
            assert p.draft_round == 1

    def test_skips_unsigned_picks(self):
        """Brady Aiken (pick 1, 2014) didn't sign — BR shows him with
        an empty bonus cell. Parser must omit him rather than emit a
        zero-bonus row."""
        picks = parse_page(FIXTURE.read_text(), year=2014)
        names = {p.name for p in picks}
        assert "Brady Aiken" not in names

    def test_strips_minors_majors_parenthetical(self):
        """BR appends ``(minors)`` / ``(majors)`` after some names —
        parser strips the trailing parenthetical so the canonical name
        matches Player.name_full."""
        picks = parse_page(FIXTURE.read_text(), year=2014)
        for p in picks:
            assert "(" not in p.name
            assert ")" not in p.name

    def test_strips_handedness_and_hof_prefix(self):
        """BR prefixes names with *  (LHP / LHB), # (switch hitter),
        and + (HOFer). The prefix-strip is what makes Mike Trout
        (LHB; 2009 r1 #25) and Aaron Judge (RHB but somehow
        prefixed; 2013 r1 #32) match Player.name_full instead of
        being silently dropped from the backfill."""
        # Synthetic row directly testing the prefix strip — fixture
        # is 2014 round 1 which doesn't include a starred name.
        synthetic = """<table>
        <tr>
          <td data-stat="draft_round">1</td>
          <td data-stat="round_pick">25</td>
          <td data-stat="player">*Mike Trout</td>
          <td data-stat="bonus">$1,215,000</td>
        </tr>
        <tr>
          <td data-stat="draft_round">1</td>
          <td data-stat="round_pick">10</td>
          <td data-stat="player">#Switchy McSwitch</td>
          <td data-stat="bonus">$500,000</td>
        </tr>
        <tr>
          <td data-stat="draft_round">2</td>
          <td data-stat="round_pick">3</td>
          <td data-stat="player">+Cooperstown Bound</td>
          <td data-stat="bonus">$2,000,000</td>
        </tr>
        </table>"""
        picks = parse_page(synthetic, year=2009)
        names = {p.name for p in picks}
        assert "Mike Trout" in names
        assert "Switchy McSwitch" in names
        assert "Cooperstown Bound" in names
        # And no marker character leaked through
        for p in picks:
            assert not p.name.startswith(("*", "#", "+"))

    def test_picks_are_ordered_within_round(self):
        """Round-pick numbers within the same round should be unique
        and form a contiguous-ish sequence (gaps OK from skipped
        unsigned picks)."""
        picks = parse_page(FIXTURE.read_text(), year=2014)
        pick_nums = [p.pick_in_round for p in picks]
        assert len(set(pick_nums)) == len(pick_nums), \
            "duplicate pick numbers in single round"
        assert min(pick_nums) >= 1
        # Round 1 of 2014 had 41 selections; Aiken at pick 1 is missing
        # so the lowest seen pick is 2.
        assert min(pick_nums) == 2
        assert max(pick_nums) <= 41


class TestNormalizeName:
    """The matcher's pass-2 normalization handles the case where BR
    drops a generational suffix that our DB carries (Albert Almora ↔
    Albert Almora Jr.) — without those, ~3-5% of bonus picks fail to
    match despite being the same person.
    """

    def test_strips_jr(self):
        assert _normalize_name("Albert Almora Jr.") == "Albert Almora"
        assert _normalize_name("Cal Ripken Jr") == "Cal Ripken"

    def test_strips_sr(self):
        assert _normalize_name("Ken Griffey Sr.") == "Ken Griffey"

    def test_strips_roman_numerals(self):
        assert _normalize_name("Cedric Mullins II") == "Cedric Mullins"
        assert _normalize_name("Robert Smith III") == "Robert Smith"
        assert _normalize_name("Henry Davis IV") == "Henry Davis"

    def test_no_suffix_unchanged(self):
        assert _normalize_name("Mike Trout") == "Mike Trout"
        assert _normalize_name("Albert Almora") == "Albert Almora"

    def test_preserves_middle_names(self):
        assert _normalize_name("Robert Lee Smith") == "Robert Lee Smith"

    def test_does_not_strip_mid_name_match(self):
        """'III' should only strip when it's a trailing suffix, not
        when it appears mid-name (e.g., "III" as part of a longer
        word should be left alone). This is a degenerate test — no
        real player has 'III' mid-name — but it locks in the
        trailing-only intent."""
        assert _normalize_name("Iiimothy Smith") == "Iiimothy Smith"


class TestParseEdgeCases:
    def test_empty_html_returns_empty_list(self):
        assert parse_page("", year=2014) == []
        assert parse_page("<html><body></body></html>", year=2014) == []

    def test_table_without_bonus_column_returns_empty(self):
        """If the HTML is a draft page that doesn't carry the bonus
        column (e.g., very old years), the parser returns no picks
        rather than emitting bogus zeros."""
        html = """<table>
        <tr><th data-stat="player">Name</th><th data-stat="draft_round">Round</th></tr>
        <tr><td data-stat="player">A Player</td><td data-stat="draft_round">1</td></tr>
        </table>"""
        assert parse_page(html, year=2010) == []
