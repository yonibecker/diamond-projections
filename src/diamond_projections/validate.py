"""Walk-forward validation for the comp-based projection model.

Honest walk-forward semantics (Design A): we simulate being at the
end of ``as_of_year``. Pool members must have been mature at that
point (drafted ≤ ``as_of_year - maturity_buffer``); holdout members
were drafted in the recent window before ``as_of_year`` and have
since matured (so we can label outcomes today). All features use
seasons ≤ ``as_of_year``; MiLBe factors are re-fit using only those
seasons. No future leakage.

Default cohort is ``as_of_year=2018, holdout_lookback=5, maturity_
buffer=8`` — pool ≤ 2010 (matured at 2018), holdout 2014-2018
(8-12 years matured by 2026).

Usage from CLI:
    python -m diamond_projections.cli validate --as-of-year 2018
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from diamond_projections.config import DATA_DIR
from diamond_projections.features import build_hitter_features, build_pitcher_features
from diamond_projections.milbe import run_league_season_engine
from diamond_projections.model import (
    CompModel,
    build_historical_pool,
    predict_prospects,
)

logger = logging.getLogger(__name__)


# Default walk-forward cohort. as_of_year=2018 trades a slightly
# shorter pool (drafts ≤ 2010) for a much richer modern feature set
# (Statcast at MLB, FG prospect lists, complete intl ingest).
DEFAULT_AS_OF_YEAR = 2018
DEFAULT_HOLDOUT_LOOKBACK = 5
DEFAULT_MATURITY_BUFFER = 8


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney U AUC without importing sklearn."""
    y_true = np.asarray(y_true).astype(bool)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true]
    neg = y_score[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(all_scores) + 1)
    pos_rank_sum = ranks[: len(pos)].sum()
    return float(
        (pos_rank_sum - len(pos) * (len(pos) + 1) / 2)
        / (len(pos) * len(neg))
    )


def _bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray,
    n_bootstrap: int = 200, seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95% confidence interval on AUC.

    Returns ``(point_estimate, lo_2.5%, hi_97.5%)``. Resamples the
    paired (y_true, y_score) array with replacement; AUC is invariant
    to scaling so we don't standardize. ~200 iterations gives stable
    95% CIs at our holdout sizes (500-700 rows). Returns NaN for the
    interval when one class becomes empty under resampling.
    """
    y_true = np.asarray(y_true).astype(bool)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = _auc(y_true, y_score)
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        a = _auc(y_true[idx], y_score[idx])
        if not np.isnan(a):
            aucs.append(a)
    if not aucs:
        return point, float("nan"), float("nan")
    arr = np.asarray(aucs)
    return point, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true.astype(float)) ** 2))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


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
    """One row per holdout player at their most mature dev stage at
    ``as_of_year``. Companion to the stratified variant.
    """
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    mask = (
        (features["effective_draft_year"] >= lo)
        & (features["effective_draft_year"] <= hi)
        & features["has_outcome"]
    )
    held = features[mask].copy()
    if held.empty:
        return held
    idx = held.groupby("player_id")["dev_stage_rank"].idxmax()
    return held.loc[idx]


def _holdout_rows_stratified(
    features: pd.DataFrame,
    as_of_year: int,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
) -> pd.DataFrame:
    """Holdout with one row per (player_id, dev_stage). Matches the
    production calibrator regime, which fits on every stage a player
    passed through. Per-stage AUC is reported via this set.
    """
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    mask = (
        (features["effective_draft_year"] >= lo)
        & (features["effective_draft_year"] <= hi)
        & features["has_outcome"]
    )
    return features[mask].copy()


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


def validate_model(
    player_type: str = "hitter",
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> dict:
    """Walk-forward validation for one player type. Headline regime —
    one row per holdout player at their most mature dev stage. See
    ``validate_model_stratified`` for the per-stage version that
    matches production calibration.
    """
    if freeze_factors:
        features = _build_frozen_features(player_type, as_of_year=as_of_year)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    pool = _fit_temporal_pool(
        features, as_of_year, holdout_lookback, maturity_buffer,
        player_type=player_type,
    )
    if pool.empty:
        return {"error": f"empty pool for {player_type} at as_of={as_of_year}"}
    model = CompModel(player_type)
    model.fit(pool)

    holdout = _holdout_rows(features, as_of_year, holdout_lookback)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    logger.info("%s: %d pool rows, %d holdout rows (drafts %d-%d)",
                player_type, len(pool), len(holdout), lo, hi)

    preds = predict_prospects(model, holdout, n_comps=n_comps)
    actual = holdout.set_index("player_id")[
        ["is_mlber", "is_star", "career_war"]
    ]
    merged = preds.set_index("player_id").join(actual, how="inner")
    if merged.empty:
        return {"error": "no merged rows"}

    y_mlber = merged["is_mlber"].astype(bool).values
    y_star  = merged["is_star"].astype(bool).values
    y_war   = merged["career_war"].values

    mlber_pt, mlber_lo, mlber_hi = _bootstrap_auc_ci(
        y_mlber, merged["p_mlber"].values,
    )
    star_pt, star_lo, star_hi = _bootstrap_auc_ci(
        y_star, merged["p_star"].values,
    )

    # Position-stratified breakdown — useful for surfacing whether
    # specific position groups (catcher, MI, SP, RP) are predicted
    # better/worse than the headline. Hitters use the C/MI/CI/OF
    # split; pitchers use SP (is_starter≥0.5) vs RP. Falls back to
    # an empty dict if the columns aren't present in the holdout.
    by_position: dict[str, dict] = {}
    if player_type == "hitter" and "position_group" in holdout.columns:
        pos_lookup = holdout.set_index("player_id")["position_group"]
        merged_pos = merged.copy()
        merged_pos["position_group"] = merged_pos.index.map(pos_lookup)
        for grp_name, grp in merged_pos.groupby("position_group", dropna=True):
            if len(grp) < 20:
                continue
            yt_m = grp["is_mlber"].astype(bool).values
            yt_s = grp["is_star"].astype(bool).values
            by_position[str(grp_name)] = {
                "n": int(len(grp)),
                "mlber_rate": float(yt_m.mean()),
                "p_mlber_auc": _auc(yt_m, grp["p_mlber"].values),
                "p_star_auc": _auc(yt_s, grp["p_star"].values),
            }
    elif player_type == "pitcher" and "is_starter" in holdout.columns:
        starter_lookup = holdout.set_index("player_id")["is_starter"]
        merged_pos = merged.copy()
        merged_pos["sp_rp"] = merged_pos.index.map(
            lambda pid: "SP"
            if (pd.notna(starter_lookup.get(pid))
                and float(starter_lookup.get(pid, 0)) >= 0.5)
            else "RP"
        )
        for grp_name, grp in merged_pos.groupby("sp_rp"):
            if len(grp) < 20:
                continue
            yt_m = grp["is_mlber"].astype(bool).values
            yt_s = grp["is_star"].astype(bool).values
            by_position[str(grp_name)] = {
                "n": int(len(grp)),
                "mlber_rate": float(yt_m.mean()),
                "p_mlber_auc": _auc(yt_m, grp["p_mlber"].values),
                "p_star_auc": _auc(yt_s, grp["p_star"].values),
            }

    return {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "holdout_drafts": f"{lo}-{hi}",
        "n_pool": int(len(pool)),
        "n_holdout": int(len(merged)),
        "mlber_base_rate": float(y_mlber.mean()),
        "star_base_rate": float(y_star.mean()),
        "p_mlber_auc": mlber_pt,
        "p_mlber_auc_lo": mlber_lo,
        "p_mlber_auc_hi": mlber_hi,
        "p_mlber_brier": _brier(y_mlber, merged["p_mlber"].values),
        "p_star_auc": star_pt,
        "p_star_auc_lo": star_lo,
        "p_star_auc_hi": star_hi,
        "p_star_brier": _brier(y_star, merged["p_star"].values),
        "career_war_rmse": _rmse(y_war, merged["projected_career_war"].values),
        "career_war_mae": float(np.mean(
            np.abs(merged["projected_career_war"].values - y_war)
        )),
        "by_position": by_position,
    }


def validate_model_stratified(
    player_type: str = "hitter",
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> dict:
    """Per-stage walk-forward — every dev_stage of every holdout player
    treated as an independent row. Matches the production
    ``TierCalibrator`` regime (fit on all stages). Different from the
    idxmax-per-player headline AUC; reports both pooled AUC across
    stages and a per-stage breakdown.
    """
    if freeze_factors:
        features = _build_frozen_features(player_type, as_of_year=as_of_year)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    pool = _fit_temporal_pool(
        features, as_of_year, holdout_lookback, maturity_buffer,
        player_type=player_type,
    )
    if pool.empty:
        return {"error": f"empty pool for {player_type}"}
    model = CompModel(player_type)
    model.fit(pool)

    holdout = _holdout_rows_stratified(features, as_of_year, holdout_lookback)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}

    preds = predict_prospects(model, holdout, n_comps=n_comps)
    actual = holdout[
        ["player_id", "dev_stage", "is_mlber", "is_star", "career_war"]
    ]
    merged = preds.merge(
        actual, on=["player_id", "dev_stage"], how="inner",
        suffixes=("", "_actual"),
    )
    if merged.empty:
        return {"error": "no merged rows"}

    by_stage: dict[str, dict] = {}
    for stage, sub in merged.groupby("dev_stage"):
        y_mlber = sub["is_mlber"].astype(bool).values
        y_star = sub["is_star"].astype(bool).values
        by_stage[str(stage)] = {
            "n": int(len(sub)),
            "mlber_rate": float(y_mlber.mean()) if len(y_mlber) else float("nan"),
            "p_mlber_auc": _auc(y_mlber, sub["p_mlber"].values),
            "p_star_auc": _auc(y_star, sub["p_star"].values),
            "p_mlber_brier": _brier(y_mlber, sub["p_mlber"].values),
            "career_war_rmse": _rmse(
                sub["career_war"].values, sub["projected_career_war"].values,
            ),
        }

    y_mlber = merged["is_mlber"].astype(bool).values
    y_star = merged["is_star"].astype(bool).values
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    return {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "holdout_drafts": f"{lo}-{hi}",
        "n_pool": int(len(pool)),
        "n_holdout_stratified": int(len(merged)),
        "n_unique_players": int(merged["player_id"].nunique()),
        "p_mlber_auc_pooled": _auc(y_mlber, merged["p_mlber"].values),
        "p_star_auc_pooled": _auc(y_star, merged["p_star"].values),
        "by_stage": by_stage,
    }


def validate_tier8_effect(
    player_type: str = "hitter",
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    n0: float | None = None,
    freeze_factors: bool = True,
    likelihood_maturity_years: int = 5,
) -> dict:
    """Walk-forward measurement of the Tier-8 observed-outcome update.

    Same comp-model fit as ``validate_model`` (raw output), then
    additionally fits an ``ObservedOutcomeLikelihood`` at
    ``as_of_year`` and applies the Bayesian update to each holdout
    prospect using their MLB rate stats *as observed today*. Reports
    raw vs adjusted P(MLBer) AUC side-by-side.

    The honesty argument: the likelihood model itself sees no data
    after ``as_of_year``. The observed stats it conditions on for
    each holdout player are real career stats — knowing them in 2026
    is fair game when we're asking "if we had this signal, would the
    model be better at scoring the holdout cohort?". The is_mlber
    label is the eventual outcome we're trying to predict.
    """
    from diamond_projections.observed_outcome import (
        ObservedOutcomeLikelihood, HITTER_STAT_KEYS, PITCHER_STAT_KEYS,
        compute_observed_mlb_batting, compute_observed_mlb_pitching,
    )
    from diamond_projections.outcomes import (
        compute_batting_war_proxy, compute_pitching_war_proxy,
    )
    from diamond_projections.db import Session

    if freeze_factors:
        features = _build_frozen_features(player_type, as_of_year=as_of_year)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    pool = _fit_temporal_pool(
        features, as_of_year, holdout_lookback, maturity_buffer,
        player_type=player_type,
    )
    if pool.empty:
        return {"error": f"empty pool for {player_type} at as_of={as_of_year}"}
    model = CompModel(player_type)
    model.fit(pool)

    holdout = _holdout_rows(features, as_of_year, holdout_lookback)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}

    sess = Session()
    try:
        if player_type == "hitter":
            stats_df = compute_observed_mlb_batting(sess, as_of_year=as_of_year)
            war_df = compute_batting_war_proxy(sess, through_year=as_of_year)
            stat_keys = HITTER_STAT_KEYS
        else:
            stats_df = compute_observed_mlb_pitching(sess, as_of_year=as_of_year)
            war_df = compute_pitching_war_proxy(sess, through_year=as_of_year)
            stat_keys = PITCHER_STAT_KEYS

        if stats_df.empty or war_df.empty:
            return {"error": f"no MLB data through {as_of_year} for {player_type}"}

        likelihood = ObservedOutcomeLikelihood(
            player_type=player_type, stat_keys=stat_keys,
        ).fit(stats_df=stats_df, outcomes_df=war_df,
              as_of_year=as_of_year,
              maturity_years=likelihood_maturity_years)

        if player_type == "hitter":
            current_stats = compute_observed_mlb_batting(sess, as_of_year=None)
        else:
            current_stats = compute_observed_mlb_pitching(sess, as_of_year=None)
    finally:
        sess.close()

    obs_by_pid = {}
    if not current_stats.empty:
        for _, r in current_stats.iterrows():
            obs_by_pid[int(r["player_id"])] = {
                k: (None if pd.isna(v) else float(v))
                for k, v in r.items() if k != "player_id"
            }

    preds = predict_prospects(model, holdout, n_comps=n_comps)
    actual = holdout.set_index("player_id")[
        ["is_mlber", "is_star", "career_war"]
    ]
    merged = preds.set_index("player_id").join(actual, how="inner")
    if merged.empty:
        return {"error": "no merged rows"}

    raw_p_mlber = merged["p_mlber"].values
    raw_p_star = merged["p_star"].values
    adj_p_mlber = []
    adj_p_star = []
    n_fired = 0
    for pid, row in merged.iterrows():
        prior = {
            "Elite": float(row.get("p_elite", 0) or 0),
            "All-Star": float(row.get("p_allstar", 0) or 0),
            "Starter": float(row.get("p_starter", 0) or 0),
            "Platoon-Bench": float(row.get("p_platoon", 0) or 0),
            "Bust": float(row.get("p_bust", 0) or 0),
        }
        s = sum(prior.values())
        if s > 0:
            prior = {k: v / s for k, v in prior.items()}
        obs = obs_by_pid.get(int(pid))
        if obs is not None:
            updated = likelihood.update_with_hard_floor(prior, obs, n0=n0)
            n_fired += 1
        else:
            updated = prior
        adj_p_mlber.append(1.0 - updated.get("Bust", 0.0))
        adj_p_star.append(updated.get("Elite", 0.0) + updated.get("All-Star", 0.0))

    adj_p_mlber = np.asarray(adj_p_mlber)
    adj_p_star = np.asarray(adj_p_star)
    y_mlber = merged["is_mlber"].astype(bool).values
    y_star = merged["is_star"].astype(bool).values
    lo, hi = _holdout_window(as_of_year, holdout_lookback)

    return {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "holdout_drafts": f"{lo}-{hi}",
        "n_holdout": int(len(merged)),
        "n_tier8_fired": int(n_fired),
        "mlber_base_rate": float(y_mlber.mean()),
        "raw_p_mlber_auc": _auc(y_mlber, raw_p_mlber),
        "tier8_p_mlber_auc": _auc(y_mlber, adj_p_mlber),
        "raw_p_mlber_brier": _brier(y_mlber, raw_p_mlber),
        "tier8_p_mlber_brier": _brier(y_mlber, adj_p_mlber),
        "raw_p_star_auc": _auc(y_star, raw_p_star),
        "tier8_p_star_auc": _auc(y_star, adj_p_star),
        "raw_p_star_brier": _brier(y_star, raw_p_star),
        "tier8_p_star_brier": _brier(y_star, adj_p_star),
        "n0": float(n0) if n0 is not None else None,
    }


def run_all(
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> pd.DataFrame:
    """Both player types under the headline (idxmax) regime."""
    results = []
    for ptype in ("hitter", "pitcher"):
        r = validate_model(
            ptype, as_of_year=as_of_year,
            holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer,
            n_comps=n_comps, freeze_factors=freeze_factors,
        )
        results.append(r)
    return pd.DataFrame(results)


def run_multi_as_of(
    as_of_years: list[int],
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> pd.DataFrame:
    """Run headline walk-forward at multiple ``as_of_year`` values.

    Reports per-cohort AUC + 95% bootstrap CIs so the reader can
    judge whether a single-cohort gain (e.g., Step 8.1's pitcher
    P(Star) +0.172 at as_of=2018) holds across cohorts or might be
    cohort-specific. Each as_of year uses its own MiLBe factor freeze
    and pool/holdout split (no leakage between cohorts).
    """
    rows = []
    for y in as_of_years:
        df = run_all(
            as_of_year=y,
            holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer,
            n_comps=n_comps,
            freeze_factors=freeze_factors,
        )
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def run_all_stratified(
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> dict:
    """Both player types under the stratified (per-stage) regime.
    Returns a dict keyed by player_type with the full per-stage
    breakdown (not flattened to a DataFrame because the by-stage
    structure is nested).
    """
    return {
        ptype: validate_model_stratified(
            ptype, as_of_year=as_of_year,
            holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer,
            n_comps=n_comps, freeze_factors=freeze_factors,
        )
        for ptype in ("hitter", "pitcher")
    }


def run_tier8(
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
    n0_hitter: float | None = None,
    n0_pitcher: float | None = None,
    freeze_factors: bool = True,
    likelihood_maturity_years: int = 5,
) -> pd.DataFrame:
    results = []
    for ptype, n0 in [("hitter", n0_hitter), ("pitcher", n0_pitcher)]:
        r = validate_tier8_effect(
            ptype, as_of_year=as_of_year,
            holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer,
            n_comps=n_comps, n0=n0, freeze_factors=freeze_factors,
            likelihood_maturity_years=likelihood_maturity_years,
        )
        results.append(r)
    return pd.DataFrame(results)


def write_report(
    headline: pd.DataFrame,
    stratified: dict | None = None,
    tier8: pd.DataFrame | None = None,
    out_path: Path | None = None,
) -> Path:
    """Write the walk-forward markdown report.

    ``headline`` is the idxmax-per-player AUC (one row per player at
    their most mature stage). ``stratified`` is the per-stage
    breakdown (matches production calibrator). ``tier8`` is the
    Tier-8-vs-raw comparison. All three optional but ``headline``
    is required.
    """
    if out_path is None:
        out_path = DATA_DIR / "validation" / "walk_forward.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Walk-forward validation",
        "",
        f"Generated: {pd.Timestamp.now().date().isoformat()}",
        "",
        "Honest Design A walk-forward — pool members matured by "
        "``as_of_year``, holdout drafts in (as_of − lookback, as_of], "
        "all features and MiLBe factors frozen at ``as_of_year``. "
        "No future leakage from the holdout cohort or post-cutoff "
        "seasons into the pool.",
        "",
        "## Headline (idxmax-per-player)",
        "",
        "One row per holdout player at their most mature dev stage.",
        "",
        "| metric | hitter | pitcher |",
        "|---|---|---|",
    ]
    if len(headline) != 2:
        lines.append("_Could not compute both types._")
    else:
        h = headline[headline["player_type"] == "hitter"].iloc[0]
        p = headline[headline["player_type"] == "pitcher"].iloc[0]
        def _ci_cell(row, key) -> str:
            v = row.get(key)
            lo = row.get(f"{key}_lo")
            hi = row.get(f"{key}_hi")
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "—"
            if (lo is None or hi is None
                    or (isinstance(lo, float) and np.isnan(lo))
                    or (isinstance(hi, float) and np.isnan(hi))):
                return f"{v:.3f}"
            return f"{v:.3f}  [{lo:.3f}, {hi:.3f}]"

        for key, label in [
            ("as_of_year",       "as_of_year"),
            ("holdout_drafts",   "Holdout drafts"),
            ("n_pool",           "Pool size"),
            ("n_holdout",        "Holdout size"),
            ("mlber_base_rate",  "MLBer base rate"),
            ("star_base_rate",   "Star base rate"),
            ("p_mlber_auc",      "P(MLBer) AUC [95% CI]"),
            ("p_mlber_brier",    "P(MLBer) Brier"),
            ("p_star_auc",       "P(Star) AUC [95% CI]"),
            ("p_star_brier",     "P(Star) Brier"),
            ("career_war_rmse",  "Career WAR RMSE"),
            ("career_war_mae",   "Career WAR MAE"),
        ]:
            if key.endswith("_auc"):
                lines.append(f"| {label} | {_ci_cell(h, key)} | {_ci_cell(p, key)} |")
                continue
            hv = h[key]
            pv = p[key]
            if isinstance(hv, float):
                lines.append(f"| {label} | {hv:.3f} | {pv:.3f} |")
            else:
                lines.append(f"| {label} | {hv} | {pv} |")

    if stratified is not None:
        lines += [
            "",
            "## Stage-stratified (matches production calibrator)",
            "",
            "Production ``TierCalibrator`` is fit on every stage a "
            "historical player passed through. The headline above "
            "uses one row per player at their most mature stage, "
            "which over-weights AAA/MLB-stage prospects. Per-stage "
            "AUC shows the model's actual difficulty curve.",
            "",
        ]
        for ptype in ("hitter", "pitcher"):
            res = stratified.get(ptype, {})
            if "error" in res:
                lines.append(f"**{ptype.title()}**: {res['error']}")
                lines.append("")
                continue
            lines += [
                f"**{ptype.title()}** (pool {res['n_pool']}, "
                f"{res['n_holdout_stratified']} stratified rows / "
                f"{res['n_unique_players']} unique players):",
                "",
                "| stage | n | P(MLBer) AUC | P(Star) AUC |",
                "|---|---|---|---|",
            ]
            stage_order = ["Draft+0", "Draft+1", "Draft+2",
                           "Draft+3", "Draft+4", "Draft+5+"]
            by_stage = res.get("by_stage", {})
            for stage in stage_order:
                if stage not in by_stage:
                    continue
                s = by_stage[stage]
                lines.append(
                    f"| {stage} | {s['n']} | {s['p_mlber_auc']:.3f} | "
                    f"{s['p_star_auc']:.3f} |"
                )
            lines.append(
                f"| **pooled** | {res['n_holdout_stratified']} | "
                f"**{res['p_mlber_auc_pooled']:.3f}** | "
                f"**{res['p_star_auc_pooled']:.3f}** |"
            )
            lines.append("")

    # Position-stratified breakdown — only the headline (idxmax) regime
    # carries this dict (the stratified regime collapses across stages
    # which is orthogonal to position). Surfaces where the model is
    # better/worse by position group: catchers, MIs, SP, RP, etc.
    has_pos_data = (
        len(headline) == 2
        and (headline.iloc[0].get("by_position", {}) or {})
    )
    if has_pos_data:
        lines += [
            "",
            "## Position-stratified",
            "",
            "P(MLBer) and P(Star) AUC broken down by position group. "
            "Hitters split C / MI / CI / OF; pitchers split SP / RP. "
            "Buckets with fewer than 20 holdout rows are dropped to "
            "avoid noise. Useful for catching cases where one position "
            "(e.g., catcher Star prediction) lags the headline AUC.",
            "",
        ]
        for ptype in ("hitter", "pitcher"):
            row = headline[headline["player_type"] == ptype]
            if row.empty:
                continue
            row = row.iloc[0]
            by_pos = row.get("by_position", {}) or {}
            if not by_pos:
                continue
            lines += [
                f"**{ptype.title()}**:",
                "",
                "| position | n | P(MLBer) AUC | P(Star) AUC | MLBer rate |",
                "|---|---|---|---|---|",
            ]
            order = (["C", "MI", "CI", "OF"] if ptype == "hitter"
                     else ["SP", "RP"])
            for pos in order:
                if pos not in by_pos:
                    continue
                s = by_pos[pos]
                lines.append(
                    f"| {pos} | {s['n']} | {s['p_mlber_auc']:.3f} | "
                    f"{s['p_star_auc']:.3f} | {s['mlber_rate']:.3f} |"
                )
            lines.append("")

    if tier8 is not None and len(tier8) == 2:
        lines += [
            "## Tier 8 effect",
            "",
            "Raw comp output as prior, observed-outcome likelihood "
            "fitted at ``as_of_year``, applied to the same holdout "
            "with rate stats from today's data. Tier 8's hard floor "
            "(≥500 PA / 200 IP, ≥2 WAR → P(MLBer)=1) drives most of "
            "the lift; soft Bayesian update is gated to ≥400 PA / "
            "50 IP.",
            "",
            "| metric | hitter raw | hitter Tier 8 | pitcher raw | pitcher Tier 8 |",
            "|---|---|---|---|---|",
        ]
        h = tier8[tier8["player_type"] == "hitter"].iloc[0]
        p = tier8[tier8["player_type"] == "pitcher"].iloc[0]
        lines.append(
            f"| P(MLBer) AUC | {h['raw_p_mlber_auc']:.3f} | "
            f"**{h['tier8_p_mlber_auc']:.3f}** | "
            f"{p['raw_p_mlber_auc']:.3f} | "
            f"**{p['tier8_p_mlber_auc']:.3f}** |"
        )
        lines.append(
            f"| P(Star) AUC | {h['raw_p_star_auc']:.3f} | "
            f"**{h['tier8_p_star_auc']:.3f}** | "
            f"{p['raw_p_star_auc']:.3f} | "
            f"**{p['tier8_p_star_auc']:.3f}** |"
        )
        lines.append(
            f"| Tier 8 fired | — | {int(h['n_tier8_fired'])}/"
            f"{int(h['n_holdout'])} | — | "
            f"{int(p['n_tier8_fired'])}/{int(p['n_holdout'])} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.",
        "- **Brier** is MSE of probabilities. Lower is better.",
        "- **Career WAR RMSE** should improve as comp pool and features improve.",
        "- Tier 8 Brier is mechanically higher than raw because Tier 8 produces "
        "extreme values (1.0 for floor cases). AUC is the preferred ranking metric.",
    ]

    out_path.write_text("\n".join(lines))
    logger.info("Wrote validation report to %s", out_path)
    return out_path
