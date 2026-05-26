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
# (Statcast at MLB, FG prospect lists).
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


# --------------------------------------------------------------------------
# Honest end-to-end walk-forward (Path A, 2026-05-18). Production pipeline
# is comp → GBM blend → per-bucket Platt → FV prior → recent-injury post
# adjust. The original ``validate_model`` measures raw-comp only — every
# knob downstream of the comp model has been tuned blind. The original
# ``validate_model_e2e`` runs the full pipeline but uses the PRODUCTION
# calibrator, which was fit on drafts that overlap the as_of=2018 eval
# holdout (label leakage).
#
# The honest version below splits the temporal pool itself into two sub-
# cohorts: an older slice used to fit the calibrator's comp model + Platt
# curves, and the full pool used to fit the inference comp model + GBM.
# The eval holdout (drafts after as_of - lookback) never touches any of
# the fitted artifacts. Mirrors how production fits the calibrator (on a
# sub-pool comp model) and uses a different comp model at inference.
# --------------------------------------------------------------------------


def _prepare_e2e_artifacts(
    player_type: str,
    as_of_year: int,
    holdout_lookback: int,
    maturity_buffer: int,
    calibrator_holdout_years: int,
    n_comps: int,
    features: pd.DataFrame | None = None,
) -> dict | None:
    """Fit a CompModel + GBM + TierCalibrator + a frozen eval holdout.

    Returns a ``bundle`` dict consumed by ``_evaluate_e2e``. ``None`` on
    pool-empty / holdout-empty / calibrator-fit-empty. Pass pre-built
    ``features`` to skip the (expensive) frozen-feature build for the
    asymmetric-penalty sweep — features are independent of penalty
    config, only the comp model needs re-fitting.
    """
    from diamond_projections.calibrate import TierCalibrator

    if features is None:
        features = _build_frozen_features(player_type, as_of_year=as_of_year)
    pool = _fit_temporal_pool(
        features, as_of_year, holdout_lookback, maturity_buffer,
        player_type=player_type,
    )
    if pool.empty:
        return None

    pool_max = _pool_max_draft(as_of_year, holdout_lookback, maturity_buffer)
    cal_split = pool_max - calibrator_holdout_years
    cal_comp_pool = pool[pool["effective_draft_year"] <= cal_split].copy()
    cal_fit_cohort = features[
        (features["effective_draft_year"] > cal_split)
        & (features["effective_draft_year"] <= pool_max)
        & features["has_outcome"]
    ].copy()
    if cal_comp_pool.empty or cal_fit_cohort.empty:
        return None

    # Fit comp model used ONLY for calibrator-fit predictions.
    cal_comp = CompModel(player_type)
    cal_comp.fit(cal_comp_pool)
    cal_preds = predict_prospects(cal_comp, cal_fit_cohort, n_comps=n_comps)
    calibrator = TierCalibrator()
    try:
        calibrator.fit(cal_preds, cal_fit_cohort)
    except ValueError:
        return None

    # Fit final inference comp model + GBM on the full temporal pool.
    final_comp = CompModel(player_type)
    final_comp.fit(pool)
    from diamond_projections.ensemble import GBMBaseline
    gbm = GBMBaseline(player_type)
    gbm.fit(pool)

    holdout = _holdout_rows(features, as_of_year, holdout_lookback)
    if holdout.empty:
        return None

    return {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "holdout_lookback": holdout_lookback,
        "maturity_buffer": maturity_buffer,
        "calibrator_holdout_years": calibrator_holdout_years,
        "n_comps": n_comps,
        "pool_max": pool_max,
        "cal_split": cal_split,
        "n_pool": len(pool),
        "n_cal_comp_pool": len(cal_comp_pool),
        "n_cal_fit": len(cal_fit_cohort),
        "n_holdout": len(holdout),
        "comp": final_comp,
        "gbm": gbm,
        "calibrator": calibrator,
        "holdout": holdout,
    }


def _apply_injury_penalty_knob(
    tier_probs: dict[str, float],
    recent_il_days: float | None,
    max_mass: float,
    ramp_max_days: float,
) -> dict[str, float]:
    """Parameterized clone of ``app_data._apply_recent_injury_penalty``.

    Production: max_mass=0.20, ramp_max_days=750.0 (linear 30→180 days).
    Exposing both as knobs lets the sweep test whether the hand-set
    constants are net-positive at all.
    """
    if recent_il_days is None or pd.isna(recent_il_days):
        return tier_probs
    days = float(recent_il_days)
    if days <= 30 or max_mass <= 0:
        return tier_probs
    penalty = min(max_mass, (days - 30) / max(1.0, ramp_max_days))
    if penalty <= 0:
        return tier_probs
    out = dict(tier_probs)
    bust = out.get("Bust", 0.0)
    non_bust = sum(v for k, v in out.items() if k != "Bust")
    if non_bust <= 0:
        return out
    for k in out:
        if k != "Bust":
            out[k] = out[k] * (1.0 - penalty)
    out["Bust"] = bust + penalty * non_bust
    return out


def _project_with_knobs(
    comp_model,
    gbm,
    calibrator,
    row: pd.Series,
    *,
    n_comps: int,
    player_type: str,
    comp_weight: float,
    injury_max_mass: float,
    injury_ramp_max_days: float,
    fv_prior_stage_weights: dict[str, float] | None,
) -> dict:
    """Sweep-friendly mirror of ``app_data._calibrated_project``.

    Same pipeline (comp → GBM blend → Platt + FV prior → recent injury),
    but every downstream knob is overridable. The FV prior dict override
    is applied by temporarily swapping ``calibrate._FV_PRIOR_WEIGHT_BY_
    STAGE`` for the duration of the ``transform_tier_probs`` call.
    """
    from diamond_projections.ensemble import predict_ensemble
    from diamond_projections import calibrate as _cal_mod

    level_rank_now = row.get("highest_level_rank")

    if gbm is not None:
        proj = predict_ensemble(comp_model, gbm, row, n_comps=n_comps,
                                comp_weight=comp_weight,
                                player_type=player_type)
        tp = dict(proj["tier_probs"])
        raw_star = (tp.get("Elite", 0) or 0) + (tp.get("All-Star", 0) or 0)
        if raw_star > 0 and proj["p_star"] >= 0:
            k = proj["p_star"] / raw_star
            tp["Elite"] = (tp.get("Elite", 0) or 0) * k
            tp["All-Star"] = (tp.get("All-Star", 0) or 0) * k
        new_mid = max(0.0, proj["p_mlber"] - proj["p_star"])
        raw_mid = (tp.get("Starter", 0) or 0) + (tp.get("Platoon-Bench", 0) or 0)
        if raw_mid > 0:
            k2 = new_mid / raw_mid
            tp["Starter"] = (tp.get("Starter", 0) or 0) * k2
            tp["Platoon-Bench"] = (tp.get("Platoon-Bench", 0) or 0) * k2
        tp["Bust"] = max(0.0, 1.0 - proj["p_mlber"])
        s = sum(tp.values())
        if s > 0:
            tp = {k: v / s for k, v in tp.items()}
        proj["tier_probs"] = tp
    else:
        proj = comp_model.project(row, n_comps=n_comps)

    if calibrator is not None:
        fv_for_prior = row.get("fv_blend")
        if fv_for_prior is None or pd.isna(fv_for_prior):
            fv_for_prior = row.get("fg_fv")
        if fv_prior_stage_weights is None:
            proj["tier_probs"] = calibrator.transform_tier_probs(
                proj["tier_probs"],
                level_rank=level_rank_now,
                fg_fv=fv_for_prior,
                dev_stage=row.get("dev_stage"),
                position_group=row.get("position_group"),
                player_type=player_type,
            )
        else:
            # Sweep override: temporarily swap the per-type stage-weight
            # dict for this player_type.
            saved = _cal_mod._FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE.get(player_type)
            _cal_mod._FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE[player_type] = (
                fv_prior_stage_weights
            )
            try:
                proj["tier_probs"] = calibrator.transform_tier_probs(
                    proj["tier_probs"],
                    level_rank=level_rank_now,
                    fg_fv=fv_for_prior,
                    dev_stage=row.get("dev_stage"),
                    position_group=row.get("position_group"),
                    player_type=player_type,
                )
            finally:
                if saved is None:
                    _cal_mod._FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE.pop(
                        player_type, None,
                    )
                else:
                    _cal_mod._FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE[player_type] = saved

    if player_type == "pitcher":
        proj["tier_probs"] = _apply_injury_penalty_knob(
            proj["tier_probs"], row.get("injury_recent_il_days", 0.0),
            max_mass=injury_max_mass, ramp_max_days=injury_ramp_max_days,
        )

    proj["p_mlber"] = 1.0 - proj["tier_probs"].get("Bust", 0.0)
    proj["p_star"] = (
        proj["tier_probs"].get("Elite", 0.0)
        + proj["tier_probs"].get("All-Star", 0.0)
    )
    return proj


# Default knobs that match production today. ``comp_weight=None``
# routes ``predict_ensemble`` through the stage-conditional schedule
# in ``ensemble._COMP_WEIGHT_BY_STAGE_BY_TYPE`` (2026-05-25). Sweeps
# pass an explicit scalar to override.
_PRODUCTION_KNOBS: dict[str, float | None] = {
    "comp_weight": None,
    "injury_max_mass": 0.20,
    "injury_ramp_max_days": 750.0,
    "fv_prior_stage_weights": None,  # None = use module default
}


def _evaluate_e2e(bundle: dict, **knobs) -> dict:
    """Fast inner loop: replay the holdout with given knobs."""
    knob_args = dict(_PRODUCTION_KNOBS)
    knob_args.update(knobs)
    player_type = bundle["player_type"]
    n_comps = bundle["n_comps"]
    comp = bundle["comp"]
    gbm = bundle["gbm"]
    cal = bundle["calibrator"]
    holdout = bundle["holdout"]

    p_m_list: list[float] = []
    p_s_list: list[float] = []
    y_m_list: list[bool] = []
    y_s_list: list[bool] = []
    war_pred: list[float] = []
    war_true: list[float] = []
    for _, row in holdout.iterrows():
        try:
            proj = _project_with_knobs(
                comp, gbm, cal, row,
                n_comps=n_comps, player_type=player_type,
                **knob_args,
            )
        except Exception:
            continue
        if proj["p_mlber"] is None or np.isnan(proj["p_mlber"]):
            continue
        p_m_list.append(float(proj["p_mlber"]))
        p_s_list.append(float(proj["p_star"]))
        y_m_list.append(bool(row["is_mlber"]))
        y_s_list.append(bool(row["is_star"]))
        war_pred.append(float(proj.get("projected_career_war", np.nan)))
        war_true.append(float(row["career_war"]))
    if not p_m_list:
        return {"error": "no successful projections"}
    y_m = np.array(y_m_list)
    y_s = np.array(y_s_list)
    p_m = np.array(p_m_list)
    p_s = np.array(p_s_list)
    war_a = np.array(war_true)
    war_p = np.array(war_pred)
    return {
        "knobs": knob_args,
        "n_eval": int(len(p_m)),
        "mlber_base": float(y_m.mean()),
        "star_base": float(y_s.mean()),
        "p_mlber_auc": _auc(y_m, p_m),
        "p_star_auc": _auc(y_s, p_s),
        "p_mlber_brier": _brier(y_m, p_m),
        "p_star_brier": _brier(y_s, p_s),
        "career_war_rmse": _rmse(war_a, war_p),
    }


def validate_model_e2e_honest(
    player_type: str = "hitter",
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    calibrator_holdout_years: int = 4,
    n_comps: int = 30,
    **knob_overrides,
) -> dict:
    """Honest end-to-end walk-forward — all artifacts fit inside the
    temporal pool. The eval holdout never sees calibrator or GBM
    parameters.

    Pool is split: drafts ≤ ``pool_max - calibrator_holdout_years``
    train the calibrator's comp model, drafts in (split, pool_max] fit
    the Platt curves. The final inference comp model + GBM are fit on
    the full pool [1995, pool_max]. Eval holdout is drafts
    (as_of - lookback, as_of].

    Pass any ``_PRODUCTION_KNOBS`` key (comp_weight, injury_max_mass,
    injury_ramp_max_days, fv_prior_stage_weights) to override; defaults
    match production. Use ``sweep_knob`` to vary one at a time across
    the holdout efficiently.
    """
    bundle = _prepare_e2e_artifacts(
        player_type, as_of_year, holdout_lookback, maturity_buffer,
        calibrator_holdout_years, n_comps,
    )
    if bundle is None:
        return {"error": "empty pool / holdout / calibrator-fit cohort"}
    result = _evaluate_e2e(bundle, **knob_overrides)
    result["player_type"] = player_type
    result["as_of_year"] = as_of_year
    result["n_pool"] = bundle["n_pool"]
    result["n_cal_fit"] = bundle["n_cal_fit"]
    return result


def sweep_knob(
    player_type: str,
    knob_name: str,
    knob_values: list,
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    calibrator_holdout_years: int = 4,
    n_comps: int = 30,
) -> pd.DataFrame:
    """Vary one knob across the honest-e2e holdout, reusing fitted
    artifacts (~5-20s per knob value vs ~5min per fresh ``validate_
    model_e2e_honest`` call).
    """
    bundle = _prepare_e2e_artifacts(
        player_type, as_of_year, holdout_lookback, maturity_buffer,
        calibrator_holdout_years, n_comps,
    )
    if bundle is None:
        return pd.DataFrame()
    rows: list[dict] = []
    for v in knob_values:
        r = _evaluate_e2e(bundle, **{knob_name: v})
        if "error" in r:
            continue
        rows.append({
            knob_name: v,
            "p_mlber_auc": r["p_mlber_auc"],
            "p_star_auc": r["p_star_auc"],
            "p_mlber_brier": r["p_mlber_brier"],
            "p_star_brier": r["p_star_brier"],
            "career_war_rmse": r["career_war_rmse"],
            "n_eval": r["n_eval"],
        })
    return pd.DataFrame(rows)


def sweep_weight(
    player_type: str,
    feature: str,
    values: list[float],
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    calibrator_holdout_years: int = 4,
    n_comps: int = 30,
    features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Sweep a single feature weight on honest e2e holdout.

    Re-fits CompModel + calibrator + GBM for each weight value
    (~2-3 min per value; pre-built features cuts ~4 min from first
    run). Returns one row per weight value with AUC + Brier + RMSE.
    """
    from diamond_projections import model as _model_mod

    if features is None:
        features = _build_frozen_features(player_type, as_of_year=as_of_year)
    weights = _model_mod._feature_weights(player_type)
    saved = weights.get(feature)
    rows: list[dict] = []
    try:
        for v in values:
            weights[feature] = float(v)
            bundle = _prepare_e2e_artifacts(
                player_type, as_of_year, holdout_lookback, maturity_buffer,
                calibrator_holdout_years, n_comps, features=features,
            )
            if bundle is None:
                continue
            r = _evaluate_e2e(bundle)
            if "error" in r:
                continue
            rows.append({
                feature: v,
                "p_mlber_auc": r["p_mlber_auc"],
                "p_star_auc": r["p_star_auc"],
                "p_mlber_brier": r["p_mlber_brier"],
                "p_star_brier": r["p_star_brier"],
                "career_war_rmse": r["career_war_rmse"],
                "n_eval": r["n_eval"],
            })
    finally:
        if saved is None:
            weights.pop(feature, None)
        else:
            weights[feature] = saved
    return pd.DataFrame(rows)


def sweep_asymm_penalties(
    player_type: str,
    penalty_configs: list[tuple[str, list[tuple[str, float, str]]]],
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    calibrator_holdout_years: int = 4,
    n_comps: int = 30,
) -> pd.DataFrame:
    """Sweep ``_ASYMM_PENALTIES_BY_TYPE`` variants on honest e2e.

    Each ``(label, penalties)`` re-fits CompModel + calibrator + GBM
    with the override config. Features are built once and reused.
    """
    from diamond_projections import model as _model_mod

    features = _build_frozen_features(player_type, as_of_year=as_of_year)
    saved = _model_mod._ASYMM_PENALTIES_BY_TYPE.get(player_type, [])
    rows: list[dict] = []
    try:
        for label, penalties in penalty_configs:
            _model_mod._ASYMM_PENALTIES_BY_TYPE[player_type] = penalties
            bundle = _prepare_e2e_artifacts(
                player_type, as_of_year, holdout_lookback, maturity_buffer,
                calibrator_holdout_years, n_comps, features=features,
            )
            if bundle is None:
                continue
            r = _evaluate_e2e(bundle)
            if "error" in r:
                continue
            rows.append({
                "config": label,
                "p_mlber_auc": r["p_mlber_auc"],
                "p_star_auc": r["p_star_auc"],
                "p_mlber_brier": r["p_mlber_brier"],
                "p_star_brier": r["p_star_brier"],
                "career_war_rmse": r["career_war_rmse"],
                "n_eval": r["n_eval"],
            })
    finally:
        _model_mod._ASYMM_PENALTIES_BY_TYPE[player_type] = saved
    return pd.DataFrame(rows)


def validate_model_e2e(
    player_type: str = "hitter",
    as_of_year: int = DEFAULT_AS_OF_YEAR,
    holdout_lookback: int = DEFAULT_HOLDOUT_LOOKBACK,
    maturity_buffer: int = DEFAULT_MATURITY_BUFFER,
    n_comps: int = 30,
) -> dict:
    """End-to-end walk-forward — runs the FULL production pipeline
    (comp + GBM blend + Platt calibrator + FV prior) on the holdout
    instead of raw comp output.

    Use this when tuning anything DOWNSTREAM of the comp model:
    GBM blend weight, FV prior weights, calibrator config. The raw-
    comp walk-forward (``validate_model``) is structurally invariant
    under those changes (monotone transforms preserve AUC). The E2E
    AUC reflects the final ``p_mlber`` users see.

    Honest design: a fresh CompModel is fit on the walk-forward pool;
    the GBM and calibrator come from the production pickles. The
    production calibrator was fit on drafts ~2014-2017 with as_of=
    today, which OVERLAPS the test holdout (drafts 2014-2018) — so
    there is some look-ahead from the labeled cohort into calibrator
    parameters. The leakage is bounded (label-only, no holdout-row
    features), but the E2E AUC should be read as an upper bound on
    production discrimination, not a strictly honest measurement.
    """
    from diamond_projections.app_data import _calibrated_project
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm

    features = _build_frozen_features(player_type, as_of_year=as_of_year)
    pool = _fit_temporal_pool(
        features, as_of_year, holdout_lookback, maturity_buffer,
        player_type=player_type,
    )
    if pool.empty:
        return {"error": f"empty pool for {player_type}"}
    model = CompModel(player_type)
    model.fit(pool)

    gbm = load_gbm(player_type)
    calibrator = load_calibrator(player_type)
    if calibrator is None:
        return {"error": f"no calibrator pickle for {player_type} — "
                         "run `diamond fit-calibration` first"}

    holdout = _holdout_rows(features, as_of_year, holdout_lookback)
    if holdout.empty:
        return {"error": f"no holdout rows for {player_type}"}

    p_mlber_list: list[float] = []
    p_star_list: list[float] = []
    y_mlber_list: list[bool] = []
    y_star_list: list[bool] = []
    war_pred: list[float] = []
    war_actual: list[float] = []
    for _, row in holdout.iterrows():
        try:
            proj = _calibrated_project(
                model, gbm, calibrator, row,
                n_comps=n_comps, player_type=player_type,
            )
        except Exception:
            continue
        if proj["p_mlber"] is None or np.isnan(proj["p_mlber"]):
            continue
        p_mlber_list.append(float(proj["p_mlber"]))
        p_star_list.append(float(proj["p_star"]))
        y_mlber_list.append(bool(row["is_mlber"]))
        y_star_list.append(bool(row["is_star"]))
        war_pred.append(float(proj["projected_career_war"]))
        war_actual.append(float(row["career_war"]))
    if not p_mlber_list:
        return {"error": "no successful projections"}

    y_mlber = np.array(y_mlber_list)
    y_star = np.array(y_star_list)
    p_m = np.array(p_mlber_list)
    p_s = np.array(p_star_list)
    war_a = np.array(war_actual)
    war_p = np.array(war_pred)

    mlber_pt, mlber_lo, mlber_hi = _bootstrap_auc_ci(y_mlber, p_m)
    star_pt, star_lo, star_hi = _bootstrap_auc_ci(y_star, p_s)
    lo, hi = _holdout_window(as_of_year, holdout_lookback)
    return {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "holdout_drafts": f"{lo}-{hi}",
        "n_pool": int(len(pool)),
        "n_holdout": int(len(p_m)),
        "mlber_base_rate": float(y_mlber.mean()),
        "star_base_rate": float(y_star.mean()),
        "p_mlber_auc": mlber_pt,
        "p_mlber_auc_lo": mlber_lo,
        "p_mlber_auc_hi": mlber_hi,
        "p_mlber_brier": _brier(y_mlber, p_m),
        "p_star_auc": star_pt,
        "p_star_auc_lo": star_lo,
        "p_star_auc_hi": star_hi,
        "p_star_brier": _brier(y_star, p_s),
        "career_war_rmse": _rmse(war_a, war_p),
        "career_war_mae": float(np.mean(np.abs(war_p - war_a))),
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


def write_report(
    headline: pd.DataFrame,
    stratified: dict | None = None,
    secondary_headlines: list[tuple[int, pd.DataFrame]] | None = None,
    out_path: Path | None = None,
) -> Path:
    """Write the walk-forward markdown report.

    ``headline`` is the idxmax-per-player AUC (one row per player at
    their most mature stage). ``stratified`` is the per-stage
    breakdown (matches production calibrator). ``secondary_headlines``
    is an optional list of ``(as_of_year, headline_df)`` for cross-era
    validation cohorts.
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

    if secondary_headlines:
        lines += [
            "",
            "## Cross-era validation",
            "",
            "Secondary cohorts test whether the model's accuracy holds "
            "across draft eras. Each row repeats the regime (lookback / "
            "maturity-buffer / freeze) at a different ``as_of_year``.",
            "",
            "**Caveat:** AUCs on more recent cohorts are partially "
            "artifactual. As ``as_of_year`` moves later, holdout-cohort "
            "career outcomes are still maturing — career WAR ≥ 20 "
            "(Star threshold) takes 8-10+ years and most 2016-2020 "
            "draftees haven't had time. Star-rate is sometimes <0.02 in "
            "the holdout, so AUC is computed against single-digit "
            "positive-class counts and can swing wildly. Use the most "
            "recent ``as_of_year`` as a generalization sanity check, "
            "but anchor the production headline to the oldest cohort "
            "whose Star rate is in line with the production population "
            "(typically ``as_of_year`` 6-8 years before today). Pool "
            "composition does drive a real component of the lift: "
            "older cohorts have smaller pools and 3-6× less FG-FV "
            "coverage in the comp population.",
            "",
            "| as_of_year | hitter MLBer AUC | hitter Star AUC | "
            "pitcher MLBer AUC | pitcher Star AUC | n hitter | n pitcher |",
            "|---|---|---|---|---|---|---|",
        ]
        # Primary first
        h0 = headline[headline["player_type"] == "hitter"].iloc[0]
        p0 = headline[headline["player_type"] == "pitcher"].iloc[0]
        lines.append(
            f"| {int(h0['as_of_year'])} (primary) | "
            f"{h0['p_mlber_auc']:.3f} | {h0['p_star_auc']:.3f} | "
            f"{p0['p_mlber_auc']:.3f} | {p0['p_star_auc']:.3f} | "
            f"{int(h0['n_holdout'])} | {int(p0['n_holdout'])} |"
        )
        for sec_year, sec_df in secondary_headlines:
            if len(sec_df) != 2:
                continue
            sh = sec_df[sec_df["player_type"] == "hitter"].iloc[0]
            sp = sec_df[sec_df["player_type"] == "pitcher"].iloc[0]
            lines.append(
                f"| {sec_year} | "
                f"{sh['p_mlber_auc']:.3f} | {sh['p_star_auc']:.3f} | "
                f"{sp['p_mlber_auc']:.3f} | {sp['p_star_auc']:.3f} | "
                f"{int(sh['n_holdout'])} | {int(sp['n_holdout'])} |"
            )

    lines += [
        "",
        "## Interpretation",
        "",
        "- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.",
        "- **Brier** is MSE of probabilities. Lower is better.",
        "- **Career WAR RMSE** should improve as comp pool and features improve.",
        "- Phase 3 (2026-05-07) removed the Tier 8 observed-outcome "
        "adjustment. The published numbers are now pure comp-model + "
        "GBM blend + per-bucket Platt + FV prior — what the YOUNG-cap "
        "prospects table actually sees.",
    ]

    out_path.write_text("\n".join(lines))
    logger.info("Wrote validation report to %s", out_path)
    return out_path
