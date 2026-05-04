"""Smoke tests for the user-facing data layer.

These don't replace the careful unit tests in ``test_calibrate_*`` or
``test_milbe.py`` — they pin the integration boundary so a regression
in one of the layers below (features, comp model, calibrator) doesn't
silently corrupt what the Streamlit app reads. Audit fix 2026-05-03.

Run cost: each test does a full DB read + feature build + comp
projection. ~30s end-to-end on the live DB. Skip in CI if needed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

# All these tests need a live data/diamond.db. Skip cleanly when the
# DB isn't on disk so a CI runner without the snapshot doesn't fail.
DB_PATH = Path(__file__).resolve().parents[1] / "data" / "diamond.db"
pytestmark = pytest.mark.skipif(
    not DB_PATH.exists() or DB_PATH.stat().st_size == 0,
    reason="data/diamond.db not present (CI / fresh clone)",
)


@pytest.fixture(scope="module")
def prospects_df():
    """Build the prospects table once per test module; the build is
    ~30s end-to-end and the same DataFrame serves every assertion."""
    from diamond_projections.app_data import build_prospects_table
    return build_prospects_table()


class TestBuildProspectsTable:
    def test_returns_non_empty(self, prospects_df):
        assert len(prospects_df) > 0

    def test_required_columns_present(self, prospects_df):
        """Pin the schema the Streamlit app + cards depend on."""
        df = prospects_df
        required = {
            "player_id", "name", "player_type",
            "p_mlber", "p_star", "p_bust",
            "projected_career_war", "projected_peak_war",
            "headline", "headline_tier", "role_tier",
            "is_rookie_eligible", "is_strict_prospect",
            "highest_level", "dev_stage",
            "current_year_pa", "current_year_ip",
            "has_current_year_qualifying_sample",
        }
        missing = required - set(df.columns)
        assert not missing, f"missing columns: {missing}"

    def test_probabilities_in_range(self, prospects_df):
        df = prospects_df
        for col in ("p_mlber", "p_star", "p_bust"):
            assert df[col].between(0, 1).all(), f"{col} out of [0,1]"
        # Star ≤ MLBer invariant (post-calibration)
        assert (df["p_star"] <= df["p_mlber"] + 1e-9).all()

    def test_no_collapsed_plateau(self, prospects_df):
        """Post-Tier-6 calibrator should not produce huge tied
        clusters at the top. Earlier behavior had 3,352 prospects at
        identical p_bust=0.9425 (37%); current calibrator's sigmoid
        asymptote naturally clusters bottom-of-pool prospects but
        nowhere near that bad. Threshold 25% catches a regression
        while accepting healthy sigmoid behavior."""
        top_cluster = prospects_df["p_bust"].round(4).value_counts().iloc[0]
        assert top_cluster < 0.25 * len(prospects_df), (
            f"largest p_bust cluster {top_cluster} of "
            f"{len(prospects_df)} suggests plateau-collapse regression"
        )


class TestBuildCardPayload:
    def test_top_prospect_payload_round_trips(self, prospects_df):
        """Build the card payload for the highest-ranked prospect and
        verify it has the keys the renderer expects."""
        from diamond_projections.app_data import build_card_payload
        top = prospects_df.nlargest(1, "p_mlber").iloc[0]
        payload = build_card_payload(int(top["player_id"]),
                                     top["player_type"])
        assert payload is not None
        assert "player_data" in payload
        assert "projection" in payload
        assert payload["player_data"]["name"]
        # Projection invariants — top-level keys for the renderer
        proj = payload["projection"]
        assert 0 <= proj["p_mlber"] <= 1
        assert 0 <= proj["p_star"] <= 1
        assert proj["p_star"] <= proj["p_mlber"] + 1e-9
        assert proj["headline"]
        assert proj["headline_tier"]
        # Bust comes via tier_probs["Bust"] (residual of MLBer)
        assert 0 <= proj["tier_probs"]["Bust"] <= 1

    def test_missing_player_returns_none(self):
        from diamond_projections.app_data import build_card_payload
        # Player ID 0 should never exist
        assert build_card_payload(0, "hitter") is None
