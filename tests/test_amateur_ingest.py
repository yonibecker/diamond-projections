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


class TestAsteriskDedup:
    """FG marks already-signed prior-year draftees on the current draft
    board with a trailing asterisk on FirstName / LastName / playerName
    (e.g. "Chris Rembert*"). The asterisk previously blocked name-based
    dedup against the existing real-MLB-ID Player and produced parallel
    synthetic + real rows for the same human (4 instances on the 2026
    board: Rembert / Curiel / Strosnider / Bell). Lock in the strip."""

    def test_asterisk_stripped_from_name_full(self):
        entry = {
            "ID": 2723126,
            "FirstName": "Chris",
            "LastName": "Rembert*",
            "playerName": "Chris Rembert*",
            "Position": "SS",
            "Player_Type": "B",
            "BirthDate": 38538,  # 2005-07-05
        }
        d = _build_player_kwargs(entry, year=2026)
        assert d is not None
        assert d["name_first"] == "Chris"
        assert d["name_last"] == "Rembert"
        assert d["name_full"] == "Chris Rembert"

    def test_find_existing_matches_real_mlb_id_through_asterisk(self):
        """``_find_existing_player`` must strip the asterisk too —
        otherwise the lookup key has the asterisk and misses the
        existing real-MLB-ID Player row."""
        from datetime import date
        from types import SimpleNamespace
        from diamond_projections.amateur_ingest import _find_existing_player

        real_player = SimpleNamespace(
            id=49286, mlb_id=807300, name_full="Chris Rembert",
            birth_date=date(2005, 7, 5),
        )
        name_lookup = {"chris rembert": [real_player]}
        fg = {
            "ID": 2723126,
            "FirstName": "Chris",
            "LastName": "Rembert*",
            "playerName": "Chris Rembert*",
            "BirthDate": 38538,  # 2005-07-05
        }

        # synthetic mlb_id ISN'T in the session — force the fallback path
        # by passing a stub session whose .execute() returns None.
        class _NoSession:
            def execute(self, _stmt):
                return SimpleNamespace(scalar_one_or_none=lambda: None)
        found = _find_existing_player(
            _NoSession(), fg, synthetic_mlb_id=11_723_126,
            name_lookup=name_lookup,
        )
        assert found is real_player


class TestFetchBlocked:
    """A 403 is FanGraphs' Cloudflare challenge: fail at once, no retries."""

    def _run(self, monkeypatch, code: str):
        import subprocess
        from diamond_projections import amateur_ingest as ai

        calls, sleeps = [], []

        def fake_run(args, **kw):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, stdout="<html>" + code, stderr="")

        monkeypatch.setattr(ai.subprocess, "run", fake_run)
        monkeypatch.setattr(ai.time, "sleep", sleeps.append)
        return ai, calls, sleeps

    def test_403_raises_without_retry(self, monkeypatch):
        ai, calls, sleeps = self._run(monkeypatch, "403")
        with pytest.raises(ai.BoardBlockedError):
            ai._fetch_draft_board(2026)
        assert len(calls) == 1 and sleeps == []

    def test_other_errors_still_retry(self, monkeypatch):
        ai, calls, sleeps = self._run(monkeypatch, "503")
        with pytest.raises(RuntimeError):
            ai._fetch_draft_board(2026)
        assert len(calls) == ai._RETRY_ATTEMPTS
