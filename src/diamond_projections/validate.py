"""Walk-forward cohort helpers for the prospect model's validation.

Honest walk-forward semantics: we simulate being at the end of
``as_of_year``. Pool members must have been mature at that point (drafted
≤ ``as_of_year - maturity_buffer``); holdout members were drafted in the
recent window before ``as_of_year`` and have since matured, so their
outcomes are known today. All features use seasons ≤ ``as_of_year``, and
MiLBe factors are refit on those seasons only. No future leakage.

``validate_trajectory`` is the caller. The tier pipeline's own validation
(``validate_model``, the e2e and stratified runs and the knob sweeps) was
removed with the tier pipeline on 2026-12-16; it is in git history.
"""

from __future__ import annotations

import logging

import pandas as pd

from diamond_projections.features import build_hitter_features, build_pitcher_features
from diamond_projections.milbe import run_league_season_engine
from diamond_projections.model import build_historical_pool

logger = logging.getLogger(__name__)

DEFAULT_HOLDOUT_LOOKBACK = 5
DEFAULT_MATURITY_BUFFER = 8


def _pool_max_draft(
    as_of_year: int, holdout_lookback: int, maturity_buffer: int,
) -> int:
    """Latest draft year admissible to the historical pool.

    Pool members must (a) be mature at ``as_of_year`` and (b) not
    overlap with the holdout window. The tighter of the two
    constraints wins. With the defaults (lookback=5, maturity=8),
    maturity dominates: pool ≤ as_of_year - 8.
    """
    return min(
        as_of_year - holdout_lookback,
        as_of_year - maturity_buffer,
    )


def _fit_temporal_pool(
    features: pd.DataFrame,
    as_of_year: int,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    player_type: str = "hitter",
) -> pd.DataFrame:
    """Pool of drafts ≤ ``_pool_max_draft(...)``."""
    pool_max = _pool_max_draft(as_of_year, holdout_lookback, maturity_buffer)
    logger.info(
        "Temporal pool (%s): as_of=%d, lookback=%d, maturity=%d "
        "→ pool drafts ≤ %d",
        player_type, as_of_year, holdout_lookback, maturity_buffer, pool_max,
    )
    # Step 8.6 — pool floor lowered 2005 → 1995 to admit a deeper
    # back catalog of comp signal. 1990s drafts are well-attested in
    # the DB (1271 MiLB-stat players) and provide additional starter
    # / reliever variety. Pitchers especially benefit (small comp
    # pool was a known limitation).
    return build_historical_pool(
        features,
        min_draft_year=1995,
        max_draft_year=pool_max,
        min_years_matured=0,  # already folded into pool_max
        player_type=player_type,
    )


def _holdout_window(
    as_of_year: int, holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
) -> tuple[int, int]:
    """``(min_draft, max_draft)`` for the holdout cohort. Inclusive
    on max, exclusive on min — drafts ``(as_of - lookback, as_of]``."""
    return (as_of_year - holdout_lookback + 1, as_of_year)


def _holdout_rows(
    features: pd.DataFrame,
    as_of_year: int,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
) -> pd.DataFrame:
    """One row per holdout player using the SAME picker as production —
    `_latest_per_player` from `app_data` (volume-floor + promotion-
    window rule). This makes walk-forward AUC measure the model's
    discrimination on the rows users actually see, not idxmax-picked
    rows that may diverge from production for thin-MLB-stint or
    never-reached players (audit fix 2026-05-12).
    """
    from diamond_projections.app_data import _latest_per_player
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    mask = (
        (features["effective_draft_year"] >= lo)
        & (features["effective_draft_year"] <= hi)
        & features["has_outcome"]
    )
    held = features[mask].copy()
    if held.empty:
        return held
    return _latest_per_player(held)


def _build_frozen_features(
    player_type: str,
    as_of_year: int,
) -> pd.DataFrame:
    """Rebuild features with MiLBe factors AND seasons frozen at
    ``as_of_year``. The DB cache holds factors from all data; using
    those would leak post-cutoff seasons into the translation of pool
    and holdout players alike.
    """
    logger.info(
        "Computing as-of-%d MiLBe factors for walk-forward %s validation",
        as_of_year, player_type,
    )
    engine_out = run_league_season_engine(as_of_year=as_of_year)
    cell_stats = engine_out.get("cell_stats", {})
    from diamond_projections.milbe import derive_level_year_factors_from_cell_stats

    if player_type == "hitter":
        return build_hitter_features(
            batting_factors=engine_out.get("batting_factors", {}),
            batting_level_factors=derive_level_year_factors_from_cell_stats(
                cell_stats.get("batting", {})
            ),
            use_cache=False,
            force_rebuild=True,
            persist_cache=False,
            as_of_year=as_of_year,
        )
    return build_pitcher_features(
        pitching_factors=engine_out.get("pitching_factors", {}),
        pitching_level_factors=derive_level_year_factors_from_cell_stats(
            cell_stats.get("pitching", {})
        ),
        pitching_kbb_level_factors=derive_level_year_factors_from_cell_stats(
            cell_stats.get("pitching_kbb", {})
        ),
        use_cache=False,
        force_rebuild=True,
        persist_cache=False,
        as_of_year=as_of_year,
    )
