"""Tests for the data ingestion pipeline — pure functions only (no DB or network)."""

import json

import pytest

from diamond_projections.ingest import (
    _calc_age,
    _level_code_from_sport,
    _level_from_league_name,
    _parse_season_year,
    _safe_float,
    _safe_int,
    _validate_batting_stats,
    _validate_pitching_stats,
)


# ---------------------------------------------------------------------------
# _validate_batting_stats
# ---------------------------------------------------------------------------


class TestValidateBattingStats:
    def test_valid_stats(self):
        stat = {"plateAppearances": 500, "atBats": 450, "hits": 130}
        assert _validate_batting_stats(stat) is True

    def test_empty_dict_is_valid(self):
        assert _validate_batting_stats({}) is True

    def test_negative_pa(self):
        stat = {"plateAppearances": -1, "atBats": 0, "hits": 0}
        assert _validate_batting_stats(stat) is False

    def test_negative_ab(self):
        stat = {"plateAppearances": 100, "atBats": -5, "hits": 0}
        assert _validate_batting_stats(stat) is False

    def test_ab_greater_than_pa(self):
        stat = {"plateAppearances": 100, "atBats": 150, "hits": 50}
        assert _validate_batting_stats(stat) is False

    def test_hits_greater_than_ab(self):
        stat = {"plateAppearances": 500, "atBats": 450, "hits": 460}
        assert _validate_batting_stats(stat) is False

    def test_missing_pa_key(self):
        stat = {"atBats": 100, "hits": 30}
        assert _validate_batting_stats(stat) is True

    def test_missing_ab_key(self):
        stat = {"plateAppearances": 100, "hits": 30}
        assert _validate_batting_stats(stat) is True

    def test_missing_hits_key(self):
        stat = {"plateAppearances": 100, "atBats": 90}
        assert _validate_batting_stats(stat) is True

    def test_none_values_are_valid(self):
        stat = {"plateAppearances": None, "atBats": None, "hits": None}
        assert _validate_batting_stats(stat) is True

    def test_zero_pa_is_valid(self):
        stat = {"plateAppearances": 0, "atBats": 0, "hits": 0}
        assert _validate_batting_stats(stat) is True

    def test_string_values_treated_as_none(self):
        stat = {"plateAppearances": "not_a_number", "atBats": 100, "hits": 30}
        assert _validate_batting_stats(stat) is True


# ---------------------------------------------------------------------------
# _validate_pitching_stats
# ---------------------------------------------------------------------------


class TestValidatePitchingStats:
    def test_valid_stats(self):
        stat = {"inningsPitched": 150.0, "era": 3.45}
        assert _validate_pitching_stats(stat) is True

    def test_empty_dict_is_valid(self):
        assert _validate_pitching_stats({}) is True

    def test_negative_ip(self):
        stat = {"inningsPitched": -5.0, "era": 3.00}
        assert _validate_pitching_stats(stat) is False

    def test_negative_era(self):
        stat = {"inningsPitched": 100.0, "era": -1.5}
        assert _validate_pitching_stats(stat) is False

    def test_missing_ip_key(self):
        stat = {"era": 3.50}
        assert _validate_pitching_stats(stat) is True

    def test_missing_era_key(self):
        stat = {"inningsPitched": 100.0}
        assert _validate_pitching_stats(stat) is True

    def test_none_values_are_valid(self):
        stat = {"inningsPitched": None, "era": None}
        assert _validate_pitching_stats(stat) is True

    def test_zero_ip_is_valid(self):
        stat = {"inningsPitched": 0.0, "era": 0.0}
        assert _validate_pitching_stats(stat) is True

    def test_string_ip_treated_as_none(self):
        stat = {"inningsPitched": "abc", "era": 3.00}
        assert _validate_pitching_stats(stat) is True


# ---------------------------------------------------------------------------
# Ingest progress file round-trip
# ---------------------------------------------------------------------------


class TestIngestProgress:
    """Test _load_ingest_progress, _save_ingest_progress, _clear_ingest_progress.

    These functions use a module-level path constant, so we monkeypatch it
    to point at a tmp_path location.
    """

    @pytest.fixture(autouse=True)
    def _patch_progress_path(self, tmp_path, monkeypatch):
        self.progress_path = tmp_path / "ingest_queue.json"
        monkeypatch.setattr(
            "diamond_projections.ingest._INGEST_PROGRESS_PATH",
            self.progress_path,
        )

    def test_load_returns_empty_set_when_no_file(self):
        from diamond_projections.ingest import _load_ingest_progress

        assert _load_ingest_progress() == set()

    def test_save_then_load_round_trip(self):
        from diamond_projections.ingest import (
            _load_ingest_progress,
            _save_ingest_progress,
        )

        ids = {100, 200, 300}
        _save_ingest_progress(ids)
        loaded = _load_ingest_progress()
        assert loaded == ids

    def test_save_creates_parent_directories(self, tmp_path, monkeypatch):
        from diamond_projections.ingest import _save_ingest_progress

        nested = tmp_path / "a" / "b" / "ingest_queue.json"
        monkeypatch.setattr(
            "diamond_projections.ingest._INGEST_PROGRESS_PATH", nested
        )
        _save_ingest_progress({1, 2, 3})
        assert nested.exists()

    def test_save_writes_sorted_json(self):
        from diamond_projections.ingest import _save_ingest_progress

        _save_ingest_progress({300, 100, 200})
        data = json.loads(self.progress_path.read_text())
        assert data == {"completed": [100, 200, 300]}

    def test_clear_removes_file(self):
        from diamond_projections.ingest import (
            _clear_ingest_progress,
            _save_ingest_progress,
        )

        _save_ingest_progress({1})
        assert self.progress_path.exists()
        _clear_ingest_progress()
        assert not self.progress_path.exists()

    def test_clear_noop_when_no_file(self):
        from diamond_projections.ingest import _clear_ingest_progress

        # Should not raise
        _clear_ingest_progress()

    def test_load_handles_corrupt_json(self):
        from diamond_projections.ingest import _load_ingest_progress

        self.progress_path.write_text("{bad json!!!")
        assert _load_ingest_progress() == set()


# ---------------------------------------------------------------------------
# _level_from_league_name / _level_code_from_sport
# ---------------------------------------------------------------------------


class TestLevelMapping:
    def test_level_code_from_sport_known_id(self):
        assert _level_code_from_sport({"id": 1}) == "MLB"
        assert _level_code_from_sport({"id": 11}) == "AAA"
        assert _level_code_from_sport({"id": 12}) == "AA"
        assert _level_code_from_sport({"id": 13}) == "A+"
        assert _level_code_from_sport({"id": 14}) == "A"

    def test_level_code_from_sport_unknown_id_uses_abbreviation(self):
        result = _level_code_from_sport({"id": 9999, "abbreviation": "NPB"})
        assert result == "NPB"

    def test_level_code_from_sport_none(self):
        assert _level_code_from_sport(None) is None

    def test_level_code_from_sport_empty_dict(self):
        assert _level_code_from_sport({}) is None

    def test_level_from_league_name_dsl(self):
        assert _level_from_league_name("Dominican Summer League", None) == "Rookie"

    def test_level_from_league_name_fcl(self):
        assert _level_from_league_name("Florida Complex League", None) == "Rookie"

    def test_level_from_league_name_acl(self):
        assert _level_from_league_name("Arizona Complex League", None) == "Rookie"

    def test_level_from_league_name_college(self):
        assert _level_from_league_name("NCAA D1 Baseball", None) == "College"

    def test_level_from_league_name_unknown(self):
        assert _level_from_league_name("Some Unknown League", None) is None

    def test_level_from_league_name_none(self):
        assert _level_from_league_name(None, None) is None

    def test_level_from_league_name_sport_takes_priority(self):
        # When sport dict has a known id, it should be used over league_name
        result = _level_from_league_name("Dominican Summer League", {"id": 1})
        assert result == "MLB"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


class TestSafeFloat:
    def test_valid_float(self):
        assert _safe_float(3.14) == 3.14

    def test_int_to_float(self):
        assert _safe_float(5) == 5.0

    def test_string_number(self):
        assert _safe_float("2.5") == 2.5

    def test_none(self):
        assert _safe_float(None) is None

    def test_invalid_string(self):
        assert _safe_float("abc") is None


class TestSafeInt:
    def test_valid_int(self):
        assert _safe_int(42) == 42

    def test_float_to_int(self):
        assert _safe_int(5.9) == 5

    def test_string_number(self):
        assert _safe_int("10") == 10

    def test_none(self):
        assert _safe_int(None) is None

    def test_invalid_string(self):
        assert _safe_int("abc") is None


class TestCalcAge:
    def test_basic_age(self):
        from datetime import date

        assert _calc_age(date(2000, 6, 15), 2024) == 24

    def test_none_birth_date(self):
        assert _calc_age(None, 2024) is None


class TestParseSeasonYear:
    def test_simple_year(self):
        assert _parse_season_year("2023") == 2023

    def test_year_with_decimal(self):
        assert _parse_season_year("2018.1") == 2018

    def test_none(self):
        assert _parse_season_year(None) == 0

    def test_empty_string(self):
        assert _parse_season_year("") == 0

    def test_integer_input(self):
        assert _parse_season_year(2022) == 2022
