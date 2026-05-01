"""Pre-draft projection variant.

The core comp model requires ≥1 pro season of stats. This module is a
sibling model that projects a prospect the day they're drafted — using
only the signals available at that point:

  - Draft round / pick (log-scaled)
  - Signing bonus (log-scaled)
  - Height / weight, bats / throws, position group
  - Is-international flag
  - School type (HS / JC / 4YR), country
  - Pre-draft scouting grade (FV) if available

Historical pool: players drafted 2005-2018 whose careers have stabilized.
Features are evaluated at Draft+0 BEFORE any pro stats exist. We nearest-
neighbor match a current draftee to 30 historical draftees with similar
pre-draft signals, then weight their tier outcomes.

Status: scaffold. Training needs a clean Draft+0 feature builder
(extracting only pre-season signals from the seasons table) which we
sketch here. Actual training + inference hookup is a follow-up.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from diamond_projections.config import MODEL_DIR
from diamond_projections.model import (
    HITTER_FEATURE_WEIGHTS,
    TIER_RANK,
    TIERS,
    tier_from_outcome,
)

logger = logging.getLogger(__name__)


PREDRAFT_FEATURES_HITTER = [
    "draft_round",
    "draft_pick_log",
    "signing_bonus_log",
    "height_inches",
    "weight_lbs",
    "is_catcher", "is_middle_if", "is_corner", "is_outfielder",
    "is_international",
    "fg_fv",
]
PREDRAFT_FEATURES_PITCHER = [
    "draft_round",
    "draft_pick_log",
    "signing_bonus_log",
    "height_inches",
    "weight_lbs",
    "is_starter",
    "is_international",
    "fg_fv",
]
# Back-compat alias
PREDRAFT_FEATURES = PREDRAFT_FEATURES_HITTER

PREDRAFT_WEIGHTS = {
    "draft_round":        1.5,
    "draft_pick_log":     3.0,
    "signing_bonus_log":  2.5,
    "height_inches":      0.5,
    "weight_lbs":         0.3,
    "is_catcher":         1.5,
    "is_middle_if":       1.2,
    "is_corner":          1.0,
    "is_outfielder":      1.0,
    "is_starter":         1.5,
    "is_international":   0.5,
    "fg_fv":              2.0,
}


class PreDraftModel:
    def __init__(self, player_type: str = "hitter"):
        self.player_type = player_type
        self.feature_cols = (PREDRAFT_FEATURES_HITTER
                              if player_type == "hitter"
                              else PREDRAFT_FEATURES_PITCHER)
        self.weight_vec = np.array(
            [PREDRAFT_WEIGHTS.get(c, 1.0) for c in self.feature_cols]
        )
        self.imputer: SimpleImputer | None = None
        self.scaler: StandardScaler | None = None
        self.pool_scaled: np.ndarray | None = None
        self.pool_meta: pd.DataFrame | None = None
        # Columns that were entirely NaN in the fit pool (filled with 50
        # before scaling). Stored so inference doesn't flag a single-row
        # NaN as "all-NaN" and drop 50 in as an extreme z-score.
        self.all_nan_cols: np.ndarray | None = None

    def fit(self, pool_df: pd.DataFrame) -> None:
        # Keep only Draft+0 rows
        if "dev_stage" in pool_df.columns:
            pool_df = pool_df[pool_df["dev_stage"] == "Draft+0"].copy()
        if pool_df.empty:
            raise ValueError("empty pre-draft pool")
        X = pool_df[self.feature_cols].astype(float).values
        # All-NaN safety: fill ONLY columns that are entirely NaN with a
        # neutral 50 default. Mixed columns keep their NaN for the imputer
        # to median-fill (filling those with 0 corrupts the scaler).
        all_nan = np.all(np.isnan(X), axis=0)
        if all_nan.any():
            nan_mask = np.isnan(X) & all_nan[None, :]
            X = np.where(nan_mask, 50.0, X)
        self.all_nan_cols = all_nan.copy()
        self.imputer = SimpleImputer(strategy="median")
        X_imp = self.imputer.fit_transform(X)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_imp)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)
        self.pool_scaled = X_scaled * self.weight_vec
        self.pool_meta = pool_df[[
            "player_id", "year", "is_mlber", "is_star",
            "career_war", "peak_season_war",
        ]].reset_index(drop=True)
        self.pool_meta["tier"] = pool_df.apply(
            lambda r: tier_from_outcome(
                r["is_mlber"], r["career_war"],
                r.get("peak_season_war", 0.0),
                player_type=self.player_type,
            ),
            axis=1,
        ).values

    def project(self, draftee_row: pd.Series, n_comps: int = 30) -> dict:
        if self.pool_scaled is None:
            raise RuntimeError("PreDraftModel not fit")
        X = np.array([[draftee_row.get(c, np.nan)
                       for c in self.feature_cols]], dtype=float)
        # Only apply the 50-default to columns that were all-NaN at fit —
        # see CompModel._transform_one for rationale.
        if self.all_nan_cols is not None and self.all_nan_cols.any():
            nan_mask = np.isnan(X) & self.all_nan_cols[None, :]
            X = np.where(nan_mask, 50.0, X)
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        X = np.nan_to_num(X, nan=0.0)
        Xw = X * self.weight_vec
        distances = np.sqrt(((self.pool_scaled - Xw) ** 2).sum(axis=1))
        top_idx = np.argsort(distances)[:n_comps]
        scale = float(np.median(distances)) if np.median(distances) > 0 else 1.0
        similarities = np.exp(-distances[top_idx] / scale)
        weights = similarities ** 2
        weights = weights / weights.sum()

        tier_probs = {t: 0.0 for t in TIERS}
        meta_slice = self.pool_meta.iloc[top_idx]
        for t in TIERS:
            m = (meta_slice["tier"] == t).values
            tier_probs[t] = float(weights[m].sum())

        career = float(np.average(
            meta_slice["career_war"].values, weights=weights))
        peak = float(np.average(
            meta_slice["peak_season_war"].fillna(0.0).values, weights=weights))

        return {
            "tier_probs": tier_probs,
            "p_mlber": 1.0 - tier_probs["Bust"],
            "p_star": tier_probs["Elite"] + tier_probs["All-Star"],
            "projected_career_war": career,
            "projected_peak_war": peak,
            "comps": meta_slice,
            "n_comps_used": len(top_idx),
        }


def save_predraft(model: PreDraftModel, player_type: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{player_type}_predraft.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path


def load_predraft(player_type: str) -> PreDraftModel | None:
    path = MODEL_DIR / f"{player_type}_predraft.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
