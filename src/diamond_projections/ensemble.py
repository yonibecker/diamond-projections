"""Ensemble layer: blend comp-based predictions with a gradient-boosting
baseline.

Why an ensemble
---------------
The comp-based model captures "who does this prospect resemble?" — it's
interpretable and scout-friendly. A gradient-boosting classifier on the
same feature set captures "what combination of features predicts
outcome?" — different strengths, different failure modes.

Blending the two typically improves Brier/AUC by 2-5% at the cost of
some interpretability.

This module is a **scaffold** — it trains a LightGBM/XGBoost model on
the same features as the comp engine, wraps prediction, and offers a
simple linear blend weight.

Status: the class structure is in place, but we don't ship trained
gradient-boosting models in the repo yet. Run `fit_gbm_models()` to
train + serialize. The comp-only path remains the default; ensembles
are opt-in via `predict_ensemble()`.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from diamond_projections.config import MODEL_DIR
from diamond_projections.model import (
    CompModel,
    build_historical_pool,
    _feature_cols,
)

logger = logging.getLogger(__name__)


class GBMBaseline:
    """Gradient-boosting classifier predicting P(MLBer) and P(Star).

    Uses sklearn's HistGradientBoosting to avoid a hard LightGBM
    dependency. Fit one model per target × dev-stage (so the pool is
    homogeneous).
    """

    def __init__(self, player_type: str):
        self.player_type = player_type
        self.feature_cols = _feature_cols(player_type)
        self.mlber_models: dict[str, object] = {}
        self.star_models: dict[str, object] = {}

    def fit(self, pool_df: pd.DataFrame) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        for stage, g in pool_df.groupby("dev_stage"):
            if g["is_mlber"].nunique() < 2 or len(g) < 40:
                continue
            X = g[self.feature_cols].astype(float).values
            y_m = g["is_mlber"].astype(int).values
            y_s = g["is_star"].astype(int).values

            m = HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=200,
                min_samples_leaf=15,
            )
            m.fit(X, y_m)
            self.mlber_models[stage] = m

            if y_s.sum() >= 10 and (y_s == 0).sum() >= 10:
                s = HistGradientBoostingClassifier(
                    max_depth=4, learning_rate=0.05, max_iter=200,
                    min_samples_leaf=15,
                )
                s.fit(X, y_s)
                self.star_models[stage] = s

    def predict(self, prospect_row: pd.Series) -> dict:
        stage = prospect_row.get("dev_stage")
        X = np.array([[
            prospect_row.get(c, np.nan) for c in self.feature_cols
        ]], dtype=float)
        out = {"p_mlber_gbm": np.nan, "p_star_gbm": np.nan}
        if stage in self.mlber_models:
            out["p_mlber_gbm"] = float(self.mlber_models[stage].predict_proba(X)[0][1])
        if stage in self.star_models:
            out["p_star_gbm"] = float(self.star_models[stage].predict_proba(X)[0][1])
        return out


def fit_gbm_models(features: pd.DataFrame, player_type: str) -> GBMBaseline:
    pool = build_historical_pool(features, player_type=player_type)
    gbm = GBMBaseline(player_type)
    gbm.fit(pool)
    return gbm


def save_gbm(gbm: GBMBaseline, player_type: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{player_type}_gbm.pkl"
    with open(path, "wb") as f:
        pickle.dump(gbm, f)
    return path


def load_gbm(player_type: str) -> GBMBaseline | None:
    path = MODEL_DIR / f"{player_type}_gbm.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_ensemble(
    comp_model: CompModel,
    gbm: GBMBaseline | None,
    prospect_row: pd.Series,
    n_comps: int = 30,
    comp_weight: float = 0.7,
) -> dict:
    """Linear blend of comp and GBM probabilities.

    `comp_weight` in [0,1] — 1.0 = comp-only, 0.0 = GBM-only.
    """
    comp_proj = comp_model.project(prospect_row, n_comps=n_comps)
    if gbm is None:
        return comp_proj

    gbm_pred = gbm.predict(prospect_row)
    if (np.isnan(gbm_pred["p_mlber_gbm"])
            and np.isnan(gbm_pred["p_star_gbm"])):
        return comp_proj

    blended = dict(comp_proj)
    if not np.isnan(gbm_pred["p_mlber_gbm"]):
        blended["p_mlber"] = (
            comp_weight * comp_proj["p_mlber"]
            + (1 - comp_weight) * gbm_pred["p_mlber_gbm"]
        )
    if not np.isnan(gbm_pred["p_star_gbm"]):
        blended["p_star"] = (
            comp_weight * comp_proj["p_star"]
            + (1 - comp_weight) * gbm_pred["p_star_gbm"]
        )
    blended["ensemble_comp_weight"] = comp_weight
    return blended
