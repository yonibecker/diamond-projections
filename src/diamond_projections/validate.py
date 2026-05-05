"""Walk-forward validation for the comp-based projection model.

Usage from CLI:
    python -m diamond_projections.cli validate --train-until 2015

We build the historical pool using only drafts ≤ `train_until`, then
project every player drafted in years ``(train_until, train_until + 4]``
(holdout) whose outcomes have since stabilized. We compare each
holdout player's predicted tier probabilities and projected career WAR
against their actual outcomes and report:

  - **P(MLBer) AUC**  — how well the model ranks future MLBers.
  - **P(Star) AUC**   — same for Stars.
  - **Brier score**   — calibration quality for both.
  - **Career WAR RMSE** — regression error on the WAR projection.

These numbers are not expected to be high — predicting MLB outcomes
from draft-year/MiLB performance has a noise floor. The goal is to
track whether each model revision improves them.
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

# Minimum years post-draft before a pool comp is considered "mature". Pool
# rows whose careers haven't had this long to play out pull projected-career-
# WAR toward their in-progress totals and inflate the P(Star) base rate.
MATURITY_YEARS = 10


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney U AUC without importing sklearn."""
    y_true = np.asarray(y_true).astype(bool)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true]
    neg = y_score[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based AUC
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(all_scores) + 1)
    pos_rank_sum = ranks[: len(pos)].sum()
    return float(
        (pos_rank_sum - len(pos) * (len(pos) + 1) / 2)
        / (len(pos) * len(neg))
    )


def _brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true.astype(float)) ** 2))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _fit_temporal_pool(
    features: pd.DataFrame,
    max_year: int,
    player_type: str = "hitter",
    maturity_years: int = MATURITY_YEARS,
) -> pd.DataFrame:
    """Pool with max_draft_year forced AND a maturity buffer.

    Requires each pool row's draft to be at least ``maturity_years`` before
    the latest year of data we have. Without this, the pool includes
    partially-matured careers (e.g. a 2019 draftee in 2026) whose labels are
    still shifting, which biases the fit and evaluation.
    """
    data_max_year = int(features["year"].max())
    effective_max_draft = min(max_year, data_max_year - maturity_years)
    logger.info(
        "Temporal pool: train_until=%d, maturity_years=%d "
        "(data through %d) → effective_max_draft=%d",
        max_year, maturity_years, data_max_year, effective_max_draft,
    )
    return build_historical_pool(
        features,
        min_draft_year=2005,
        max_draft_year=effective_max_draft,
        min_years_matured=0,  # already folded into effective_max_draft
        player_type=player_type,
    )


def _holdout_rows(features: pd.DataFrame,
                  train_until: int,
                  holdout_years: int = 4) -> pd.DataFrame:
    """Rows for players drafted in the window just after train_until.

    Returns one row per player at their most mature dev stage. Used by
    the published walk-forward AUC. See ``_holdout_rows_stratified``
    for the regime that matches production calibration (per-stage rows).
    """
    mask = (
        (features["effective_draft_year"] > train_until)
        & (features["effective_draft_year"] <= train_until + holdout_years)
        & features["has_outcome"]
    )
    held = features[mask].copy()
    idx = held.groupby("player_id")["dev_stage_rank"].idxmax()
    return held.loc[idx]


def _holdout_rows_stratified(features: pd.DataFrame,
                             train_until: int,
                             holdout_years: int = 4) -> pd.DataFrame:
    """Holdout with one row per (player_id, dev_stage).

    Production ``TierCalibrator`` (post-Tier-6A) fits on all stages a
    historical player passed through, not just their most mature one.
    Validating with ``_holdout_rows`` (idxmax) under-represents
    early-stage difficulty because Draft+0/+1 rows of eventual MLBers
    are excluded entirely from the comparison. This stratified variant
    keeps every stage so the per-stage AUC can be reported.
    """
    mask = (
        (features["effective_draft_year"] > train_until)
        & (features["effective_draft_year"] <= train_until + holdout_years)
        & features["has_outcome"]
    )
    return features[mask].copy()


def _build_frozen_features(
    player_type: str,
    as_of_year: int,
) -> pd.DataFrame:
    """Rebuild features with MiLBe factors frozen at `as_of_year`.

    The DB cache holds factors computed from all data; using those for a
    walk-forward fold would leak post-cutoff seasons into the translation
    of pool and holdout players alike. Here we re-run the league-season
    engine restricted to `year <= as_of_year` and pass the resulting
    factors into the feature build.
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
            persist_cache=False,  # frozen features must not pollute cache
            as_of_year=as_of_year,  # filter underlying seasons too — audit fix 2026-05-03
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
        persist_cache=False,  # frozen features must not pollute cache
        as_of_year=as_of_year,  # filter underlying seasons too — audit fix 2026-05-03
    )


def validate_model(
    player_type: str = "hitter",
    train_until: int = 2015,
    holdout_years: int = 4,
    n_comps: int = 30,
    freeze_factors: bool = True,
) -> dict:
    """Walk-forward validation for one player type.

    When ``freeze_factors`` is True (default), MiLBe factors are re-fit
    using only data through ``train_until`` before features are built,
    so the holdout prospects' translation doesn't know about the years
    we're simulating not knowing yet.
    """
    if freeze_factors:
        features = _build_frozen_features(player_type, as_of_year=train_until)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    # Fit a model on a pool of drafts ≤ train_until
    pool = _fit_temporal_pool(features, train_until, player_type=player_type)
    if pool.empty:
        return {"error": f"empty pool for {player_type} ≤ {train_until}"}
    model = CompModel(player_type)
    model.fit(pool)

    # Evaluate on drafts in (train_until, train_until + holdout_years]
    holdout = _holdout_rows(features, train_until, holdout_years)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}
    logger.info("%s: %d pool rows, %d holdout rows (drafts %d-%d)",
                player_type, len(pool), len(holdout),
                train_until + 1, train_until + holdout_years)

    preds = predict_prospects(model, holdout, n_comps=n_comps)
    # Outcome lookup from holdout set
    actual = holdout.set_index("player_id")[
        ["is_mlber", "is_star", "career_war"]
    ]
    merged = preds.set_index("player_id").join(actual, how="inner")
    if merged.empty:
        return {"error": "no merged rows"}

    y_mlber = merged["is_mlber"].astype(bool).values
    y_star  = merged["is_star"].astype(bool).values
    y_war   = merged["career_war"].values

    result = {
        "player_type": player_type,
        "train_until": train_until,
        "holdout_drafts": f"{train_until + 1}-{train_until + holdout_years}",
        "n_pool": int(len(pool)),
        "n_holdout": int(len(merged)),
        "mlber_base_rate": float(y_mlber.mean()),
        "star_base_rate": float(y_star.mean()),
        "p_mlber_auc": _auc(y_mlber, merged["p_mlber"].values),
        "p_mlber_brier": _brier(y_mlber, merged["p_mlber"].values),
        "p_star_auc": _auc(y_star, merged["p_star"].values),
        "p_star_brier": _brier(y_star, merged["p_star"].values),
        "career_war_rmse": _rmse(y_war, merged["projected_career_war"].values),
        "career_war_mae": float(np.mean(
            np.abs(merged["projected_career_war"].values - y_war)
        )),
    }
    return result


def validate_model_stratified(
    player_type: str = "hitter",
    train_until: int = 2015,
    holdout_years: int = 4,
    n_comps: int = 30,
    freeze_factors: bool = False,
) -> dict:
    """Per-stage walk-forward validation.

    Mirrors ``validate_model`` but evaluates AUC at each ``dev_stage``
    of the holdout cohort separately. The published headline AUC uses
    one row per player (their most mature stage) which over-weights
    AAA/MLB-stage prospects who already have rich signal. Stratified
    AUC shows the model's actual difficulty curve across stages —
    Draft+0 prospects with thin pro samples should (and do) score
    lower than AAA-stage ones. The production calibrator is fit on
    stratified holdout, so this is the validation regime that matches
    deployment.
    """
    if freeze_factors:
        features = _build_frozen_features(player_type, as_of_year=train_until)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    pool = _fit_temporal_pool(features, train_until, player_type=player_type)
    if pool.empty:
        return {"error": f"empty pool for {player_type}"}
    model = CompModel(player_type)
    model.fit(pool)

    # All stages of the holdout cohort, not just idxmax.
    holdout = _holdout_rows_stratified(features, train_until, holdout_years)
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

    # Per-stage AUC + the pooled (idxmax-equivalent) reference.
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

    # Pooled-stratified AUC (across all stages, treating each row
    # independently). This is what the production calibrator effectively
    # sees during fit. Different from the idxmax-per-player published AUC.
    y_mlber = merged["is_mlber"].astype(bool).values
    y_star = merged["is_star"].astype(bool).values
    return {
        "player_type": player_type,
        "train_until": train_until,
        "holdout_drafts": f"{train_until + 1}-{train_until + holdout_years}",
        "n_pool": int(len(pool)),
        "n_holdout_stratified": int(len(merged)),
        "n_unique_players": int(merged["player_id"].nunique()),
        "p_mlber_auc_pooled": _auc(y_mlber, merged["p_mlber"].values),
        "p_star_auc_pooled": _auc(y_star, merged["p_star"].values),
        "by_stage": by_stage,
    }


def validate_tier8_effect(
    player_type: str = "hitter",
    train_until: int = 2015,
    holdout_years: int = 4,
    n_comps: int = 30,
    n0: float | None = None,
    freeze_factors: bool = False,
    likelihood_maturity_years: int = 5,
) -> dict:
    """Walk-forward measurement of the Tier-8 observed-outcome update.

    Same comp-model fit as ``validate_model`` (raw output), then
    additionally fits an ``ObservedOutcomeLikelihood`` at
    ``as_of_year=train_until`` and applies the Bayesian update to each
    holdout prospect using the player's MLB rate stats *as observed
    today*. Reports raw vs adjusted P(MLBer) AUC side-by-side.

    The honesty argument: the likelihood model itself sees no data
    after ``train_until``. The observed stats it conditions on for
    each holdout player are real career stats — knowing them in 2026
    is fair game when we're asking "if we had this signal, would the
    model be better at scoring the holdout cohort?". The is_mlber
    label is the eventual outcome we're trying to predict.

    Default ``train_until=2010`` (vs 2015 for ``validate_model``)
    because at 2015 the holdout cohort hadn't accumulated MLB volume
    yet, so the Bayesian update was a no-op. By 2010, drafts in
    2011-2014 have had ample MLB time today.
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
        features = _build_frozen_features(player_type, as_of_year=train_until)
    elif player_type == "hitter":
        features = build_hitter_features(use_cache=True)
    else:
        features = build_pitcher_features(use_cache=True)

    pool = _fit_temporal_pool(features, train_until, player_type=player_type)
    if pool.empty:
        return {"error": f"empty pool for {player_type} ≤ {train_until}"}
    model = CompModel(player_type)
    model.fit(pool)

    holdout = _holdout_rows(features, train_until, holdout_years)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}

    # Likelihood model — frozen at ``train_until``.
    sess = Session()
    try:
        if player_type == "hitter":
            stats_df = compute_observed_mlb_batting(sess, as_of_year=train_until)
            war_df = compute_batting_war_proxy(sess, through_year=train_until)
            stat_keys = HITTER_STAT_KEYS
        else:
            stats_df = compute_observed_mlb_pitching(sess, as_of_year=train_until)
            war_df = compute_pitching_war_proxy(sess, through_year=train_until)
            stat_keys = PITCHER_STAT_KEYS

        if stats_df.empty or war_df.empty:
            return {"error": f"no MLB data through {train_until} for {player_type}"}

        likelihood = ObservedOutcomeLikelihood(
            player_type=player_type, stat_keys=stat_keys,
        ).fit(stats_df=stats_df, outcomes_df=war_df,
              as_of_year=train_until,
              maturity_years=likelihood_maturity_years)

        # Observed stats for the holdout cohort, computed from CURRENT
        # data (not frozen). This is the signal Tier 8 conditions on.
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

    # Raw comp predictions
    preds = predict_prospects(model, holdout, n_comps=n_comps)
    actual = holdout.set_index("player_id")[
        ["is_mlber", "is_star", "career_war"]
    ]
    merged = preds.set_index("player_id").join(actual, how="inner")
    if merged.empty:
        return {"error": "no merged rows"}

    # Apply Tier 8 update per row
    tier_keys = ["Bust", "Platoon-Bench", "Starter", "All-Star", "Elite"]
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
        # Renormalize defensively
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

    return {
        "player_type": player_type,
        "train_until": train_until,
        "holdout_drafts": f"{train_until + 1}-{train_until + holdout_years}",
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


def run_all(train_until: int = 2015, holdout_years: int = 4,
            n_comps: int = 30, freeze_factors: bool = True) -> pd.DataFrame:
    results = []
    for ptype in ("hitter", "pitcher"):
        r = validate_model(ptype, train_until=train_until,
                           holdout_years=holdout_years, n_comps=n_comps,
                           freeze_factors=freeze_factors)
        results.append(r)
    return pd.DataFrame(results)


def run_tier8(
    train_until: int = 2015,
    holdout_years: int = 4,
    n_comps: int = 30,
    n0_hitter: float | None = None,
    n0_pitcher: float | None = None,
    freeze_factors: bool = False,
    likelihood_maturity_years: int = 5,
) -> pd.DataFrame:
    results = []
    for ptype, n0 in [("hitter", n0_hitter), ("pitcher", n0_pitcher)]:
        r = validate_tier8_effect(
            ptype, train_until=train_until, holdout_years=holdout_years,
            n_comps=n_comps, n0=n0, freeze_factors=freeze_factors,
            likelihood_maturity_years=likelihood_maturity_years,
        )
        results.append(r)
    return pd.DataFrame(results)


def write_report(df: pd.DataFrame, out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = DATA_DIR / "validation" / "walk_forward.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Walk-forward validation",
        "",
        f"Generated: {pd.Timestamp.now().date().isoformat()}",
        "",
        "| metric | hitter | pitcher |",
        "|---|---|---|",
    ]
    if len(df) != 2:
        lines.append("_Could not compute both types._")
    else:
        h = df[df["player_type"] == "hitter"].iloc[0]
        p = df[df["player_type"] == "pitcher"].iloc[0]
        for key, label in [
            ("holdout_drafts",    "Holdout drafts"),
            ("n_pool",            "Pool size"),
            ("n_holdout",         "Holdout size"),
            ("mlber_base_rate",   "MLBer base rate"),
            ("star_base_rate",    "Star base rate"),
            ("p_mlber_auc",       "P(MLBer) AUC"),
            ("p_mlber_brier",     "P(MLBer) Brier"),
            ("p_star_auc",        "P(Star) AUC"),
            ("p_star_brier",      "P(Star) Brier"),
            ("career_war_rmse",   "Career WAR RMSE"),
            ("career_war_mae",    "Career WAR MAE"),
        ]:
            hv = h[key]
            pv = p[key]
            if isinstance(hv, float):
                lines.append(f"| {label} | {hv:.3f} | {pv:.3f} |")
            else:
                lines.append(f"| {label} | {hv} | {pv} |")

    lines += [
        "",
        "### Interpretation",
        "",
        "- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.",
        "- **Brier** is MSE of probabilities. Lower is better.",
        "  Base-rate-predictor Brier ≈ p(1-p). Anything lower than that is model value.",
        "- **Career WAR RMSE** should improve as comp pool and features improve.",
    ]

    out_path.write_text("\n".join(lines))
    logger.info("Wrote validation report to %s", out_path)
    return out_path
