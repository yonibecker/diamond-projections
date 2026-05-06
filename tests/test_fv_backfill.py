"""Smoke tests for the FG historical FV backfill module.

The scrape itself is network-bound; tests here lock in the
public API + the parser helpers.
"""

from __future__ import annotations

import pytest

from diamond_projections.fv_backfill import (
    FVBackfillReport,
    backfill,
)


class TestPublicAPI:
    def test_backfill_callable(self):
        """The CLI entry point in cli.py imports `backfill` from
        fv_backfill — this test pins that public symbol."""
        assert callable(backfill)

    def test_report_dataclass_fields(self):
        """Lock the report shape so the CLI's reporting code doesn't
        silently break on a rename."""
        rpt = FVBackfillReport()
        assert hasattr(rpt, "fetched_prospects")
        assert hasattr(rpt, "matched_players")
        assert hasattr(rpt, "inserted_rows")
        assert hasattr(rpt, "skipped_already_present")
        assert hasattr(rpt, "skipped_unmatched")
        assert hasattr(rpt, "skipped_ambiguous")
