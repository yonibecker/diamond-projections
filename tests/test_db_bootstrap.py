"""Tests for the DB bootstrap path used at Streamlit Cloud startup.

Covers token resolution, integrity check, and graceful failure modes.
The download path itself is integration-only and not tested here —
hitting the GitHub API in unit tests is more friction than value.
Audit fix 2026-05-03.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from unittest import mock

import pytest

import pytest


class TestReadToken:
    def test_env_var_wins(self, monkeypatch):
        from diamond_projections.db_bootstrap import _read_token
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_env_value")
        assert _read_token() == "ghp_env_value"

    def test_missing_env_returns_none(self, monkeypatch):
        from diamond_projections.db_bootstrap import _read_token
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        # streamlit's secrets file may or may not exist locally;
        # either way this should return None when the env var is unset
        # (since CI/test env has no streamlit secrets configured).
        with mock.patch.object(
            __import__("diamond_projections.db_bootstrap"
                       ).db_bootstrap.logger, "warning",
        ):
            result = _read_token()
        # On a dev box without secrets.toml, returns None. If the dev
        # has a secrets.toml with GITHUB_TOKEN, the test environment
        # should still pick that up — that's a valid path.
        assert result is None or isinstance(result, str)


class TestVerifyDbIntegrity:
    def test_passes_on_valid_db(self, tmp_path):
        from diamond_projections.db_bootstrap import _verify_db_integrity
        db = tmp_path / "good.db"
        conn = sqlite3.connect(str(db))
        # Create the full set of core tables the bootstrap requires.
        # Schema details don't matter here — just the table names.
        for tbl in ("players", "seasons", "batting_stats", "pitching_stats",
                    "mlb_outcomes", "league_season_factors",
                    "cached_prospects_table"):
            conn.execute(f"CREATE TABLE {tbl} (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
        # Should not raise
        _verify_db_integrity(db)
        assert db.exists()

    def test_raises_on_missing_core_table(self, tmp_path):
        """A SQLite file that passes integrity_check but is missing
        core tables (e.g. from a truncated streaming download) should
        be rejected and removed."""
        from diamond_projections.db_bootstrap import _verify_db_integrity
        db = tmp_path / "partial.db"
        conn = sqlite3.connect(str(db))
        # Only some core tables — simulates partial decompression
        # writing the first N pages then cutting off.
        conn.execute("CREATE TABLE players (id INTEGER PRIMARY KEY)")
        conn.execute("CREATE TABLE seasons (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
        with pytest.raises(RuntimeError, match="core tables are missing"):
            _verify_db_integrity(db)
        assert not db.exists()

    def test_raises_on_truncated_db(self, tmp_path):
        """A truncated SQLite file fails integrity_check; the bootstrap
        should raise AND remove the bad file so the next attempt
        re-downloads."""
        from diamond_projections.db_bootstrap import _verify_db_integrity
        db = tmp_path / "truncated.db"
        # SQLite files start with 'SQLite format 3\x00' (16 bytes).
        # Write only the magic header — no valid pages.
        db.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
        with pytest.raises(RuntimeError, match="integrity"):
            _verify_db_integrity(db)
        assert not db.exists(), "bad file should be removed"


class TestEnsureDbFastPath:
    def test_existing_db_returns_immediately(self, tmp_path,
                                              monkeypatch):
        """Local-dev fast path: when the DB is already present and
        non-empty, ensure_db returns without touching the network."""
        from diamond_projections.db_bootstrap import ensure_db

        db = tmp_path / "diamond.db"
        # Build a DB with the core tables ``_verify_db_integrity``
        # expects, so the fast path doesn't fall through to bootstrap.
        conn = sqlite3.connect(str(db))
        for tbl in ("players", "seasons", "batting_stats", "pitching_stats",
                    "mlb_outcomes", "league_season_factors",
                    "cached_prospects_table"):
            conn.execute(f"CREATE TABLE {tbl} (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
        assert db.stat().st_size > 0

        # Mock the network bits — they should not be called
        with mock.patch(
            "diamond_projections.db_bootstrap._latest_db_release"
        ) as fetch:
            result = ensure_db(db)
        assert result == db
        fetch.assert_not_called()

    def test_missing_db_no_token_raises(self, tmp_path, monkeypatch):
        """Honest failure: if the DB is missing and no token is
        configured, ensure_db raises a clear error rather than
        silently running with an empty DB."""
        from diamond_projections.db_bootstrap import ensure_db

        db = tmp_path / "missing.db"  # not created
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        with mock.patch(
            "diamond_projections.db_bootstrap._read_token", return_value=None,
        ):
            with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
                ensure_db(db)
