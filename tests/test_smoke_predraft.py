"""Smoke tests for the pre-draft model + amateur projection path.

Pin the integration boundary so a regression in features / scouting
grades / amateur ingest doesn't silently break the draft tab. Run
cost: each test does a full pickled-model load + projection on real
DB rows. ~10s end-to-end on the live DB. Skip cleanly when DB or
predraft pickles are absent (CI).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "diamond.db"
HITTER_PKL = (
    Path(__file__).resolve().parents[1]
    / "data" / "models" / "hitter_predraft.pkl"
)
PITCHER_PKL = (
    Path(__file__).resolve().parents[1]
    / "data" / "models" / "pitcher_predraft.pkl"
)
pytestmark = pytest.mark.skipif(
    not DB_PATH.exists()
    or not HITTER_PKL.exists()
    or not PITCHER_PKL.exists(),
    reason=(
        "needs data/diamond.db + data/models/{hitter,pitcher}_predraft.pkl"
    ),
)


@pytest.fixture(scope="module")
def amateur_df() -> pd.DataFrame:
    """Project the 2026 amateur class once per module — ~10s."""
    from diamond_projections.predraft import predict_amateur_class
    return predict_amateur_class(draft_year=2026)


class TestAmateurProjection:
    def test_returns_non_empty(self, amateur_df):
        """At least one 2026 amateur projected. The exact count depends
        on FG board state; lower bound 30 catches a regression."""
        assert len(amateur_df) >= 30

    def test_required_columns_present(self, amateur_df):
        required = {
            "player_id", "name", "player_type", "primary_position",
            "school_type", "fg_fv", "ovr_rank",
            "p_mlber", "p_star", "projected_career_war",
            "projected_peak_war", "tier_probs", "role_tier",
        }
        missing = required - set(amateur_df.columns)
        assert not missing, f"missing columns: {missing}"

    def test_probabilities_in_range(self, amateur_df):
        for col in ("p_mlber", "p_star"):
            assert amateur_df[col].between(0, 1).all(), f"{col} out of [0,1]"
        # P(Star) ≤ P(MLBer) invariant
        assert (
            amateur_df["p_star"] <= amateur_df["p_mlber"] + 1e-9
        ).all(), "P(Star) > P(MLBer) for some row"

    def test_signed_pros_excluded(self, amateur_df):
        """Signed pro prospects (Andrew Painter $3.9M, Noah Schultz
        $2.8M) must NOT appear in the 2026 amateur cohort. T27 fix."""
        names = set(amateur_df["name"].tolist())
        # If the FG board ever genuinely lists these guys for 2026
        # again, this lock will need a stronger filter (DOB tie-break).
        assert "Andrew Painter" not in names
        assert "Noah Schultz" not in names

    def test_role_tier_non_bust_for_high_p_mlber(self, amateur_df):
        """Audit fix A7: prospects with P(MLBer) ≥ 0.50 should NOT
        be labeled Bust in role_tier. Bust on 13-WAR projections was
        misleading."""
        high = amateur_df[amateur_df["p_mlber"] >= 0.50]
        if len(high) == 0:
            pytest.skip("no high-P(MLBer) prospects in cohort")
        assert (high["role_tier"] != "Bust").all(), (
            f"{(high['role_tier'] == 'Bust').sum()} prospects with "
            f"P(MLBer)≥0.5 still labeled Bust"
        )

    def test_consensus_rank_sane(self, amateur_df):
        """FG ovr_rank in [1, 1000] OR NaN. The 1000 ceiling allows
        batch-rank placeholders (Hacopian=901)."""
        ranks = amateur_df["ovr_rank"].dropna()
        assert (ranks >= 1).all() and (ranks <= 1000).all()


class TestPredraftModel:
    def test_models_pickled_and_loadable(self):
        """Both hitter and pitcher predraft pickles round-trip."""
        from diamond_projections.predraft import load_predraft
        h = load_predraft("hitter")
        p = load_predraft("pitcher")
        assert h is not None
        assert p is not None
        assert h.player_type == "hitter"
        assert p.player_type == "pitcher"
        assert h.pool_scaled is not None
        assert p.pool_scaled is not None

    def test_pitcher_has_full_tool_grade_panel(self):
        """T28: pitcher predraft features include the 5-tool grade panel
        (fb_grade, cb_grade, sl_grade, ch_grade, cmd_grade)."""
        from diamond_projections.predraft import (
            PREDRAFT_FEATURES_PITCHER,
        )
        for tool in ("fb_grade", "cb_grade", "sl_grade", "ch_grade",
                     "cmd_grade"):
            assert tool in PREDRAFT_FEATURES_PITCHER

    def test_hitter_has_full_tool_grade_panel(self):
        from diamond_projections.predraft import (
            PREDRAFT_FEATURES_HITTER,
        )
        for tool in ("hit_future", "raw_future", "game_future",
                     "spd_future", "fld_future"):
            assert tool in PREDRAFT_FEATURES_HITTER
