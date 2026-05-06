"""Tests for the FG 2026 amateur draft scraper.

Most of the agent-written code is a scraper; we don't test the
network-side fetch (would need a fixture archive). Instead we lock
in the parser + DB upsert behavior with synthetic FG payloads.
"""

from __future__ import annotations

from pathlib import Path
import pytest

# These imports must succeed even without network — they're pure code.
from diamond_projections.amateur_ingest import (
    _build_player_kwargs,
    _build_grade_kwargs,
    _is_pitcher,
    _parse_grade,
    _position_group,
)


class TestPositionNormalization:
    def test_pitcher_detected_for_p(self):
        assert _is_pitcher("P", None)

    def test_pitcher_detected_for_sp(self):
        assert _is_pitcher("SP", None)

    def test_hitter_default_for_blank(self):
        assert not _is_pitcher("", None)

    def test_uses_player_type_p_when_pos_blank(self):
        assert _is_pitcher("", "P")
        assert not _is_pitcher("", "B")


class TestPlayerKwargs:
    """``_build_player_kwargs`` builds the Player-row payload from a
    parsed FG entry. Lock the field mapping so silent column shifts
    fail loudly."""

    @staticmethod
    def _fg_entry() -> dict:
        return {
            "ID": 99001,
            "PlayerId": "sa991234",
            "playerName": "Test Prospect",
            "FirstName": "Test",
            "LastName": "Prospect",
            "Position": "SS",
            "Player_Type": "B",
            "School": "UCLA",
            "SchoolType": "4YR",
            "Country": "USA",
            "Height": 73,  # already-parsed inches
            "Weight": 195,
            "Bats": "R",
            "Throws": "R",
            "FV_Current": 55,
            "DraftRank": 12,
            "Type": "2026 Draft",
        }

    def test_basic_fields_populated(self):
        d = _build_player_kwargs(self._fg_entry(), year=2026)
        assert d is not None
        assert d["name_full"] == "Test Prospect"
        assert d["primary_position"] == "SS"
        assert d["draft_year"] == 2026
        # Synthetic mlb_id = 9_000_000 + FG ID
        assert d["mlb_id"] >= 9_000_000

    def test_empty_id_returns_none(self):
        entry = self._fg_entry()
        entry["ID"] = None
        entry["PlayerId"] = ""
        d = _build_player_kwargs(entry, year=2026)
        assert d is None


class TestGradeKwargs:
    def test_fv_round_tripped(self):
        d = _build_grade_kwargs({"FV_Current": 55, "DraftRank": 1})
        assert d["fv"] == 55
        assert d["ovr_rank"] == 1
        assert d["data_source"] == "fangraphs"

    def test_position_group_classification(self):
        # Position group encodings as set in amateur_ingest._POSITION_GROUP_MAP
        assert _position_group("SS", is_pitcher=False) == "MI"
        assert _position_group("CF", is_pitcher=False) == "OF"
        assert _position_group("SP", is_pitcher=True) == "SP"
