"""Historical prospect comparison engine.

Finds the most similar historical prospects to a given player using
K-nearest-neighbors in the model's feature space. Comparisons are made
at the same development stage so that a Draft+1 player is compared to
other Draft+1 players.

Similarity is measured as the inverse of Euclidean distance in the
standardized feature space (same scaling as the model pipeline).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from diamond_projections.model import HITTER_FEATURES, PITCHER_FEATURES

logger = logging.getLogger(__name__)


def find_comps(
    player_row: pd.Series,
    historical_df: pd.DataFrame,
    player_type: str = "hitter",
    n_comps: int = 5,
    same_stage: bool = True,
) -> pd.DataFrame:
    """Find the most similar historical prospects to a given player.

    Args:
        player_row: A single row from the feature DataFrame.
        historical_df: The full historical feature DataFrame to search.
        player_type: "hitter" or "pitcher".
        n_comps: Number of comparisons to return.
        same_stage: If True, only compare within the same dev_stage.

    Returns:
        DataFrame of the top N comps with similarity scores and outcomes.
    """
    feat_cols = HITTER_FEATURES if player_type == "hitter" else PITCHER_FEATURES

    # Filter to same dev stage if requested
    pool = historical_df.copy()
    if same_stage and "dev_stage" in pool.columns and "dev_stage" in player_row.index:
        pool = pool[pool["dev_stage"] == player_row["dev_stage"]]

    # Exclude the player themselves
    if "player_id" in pool.columns and "player_id" in player_row.index:
        pool = pool[pool["player_id"] != player_row["player_id"]]

    if len(pool) < n_comps:
        logger.warning("Only %d candidates in comp pool", len(pool))
        if len(pool) == 0:
            return pd.DataFrame()

    # Build feature matrices
    X_pool = pool[feat_cols].values.astype(float)
    X_player = player_row[feat_cols].values.astype(float).reshape(1, -1)

    # Impute and scale
    imputer = SimpleImputer(strategy="median")
    X_all = np.vstack([X_pool, X_player])
    X_all = imputer.fit_transform(X_all)

    scaler = StandardScaler()
    X_all = scaler.fit_transform(X_all)

    X_pool_scaled = X_all[:-1]
    X_player_scaled = X_all[-1:]

    # Compute distances
    distances = np.sqrt(((X_pool_scaled - X_player_scaled) ** 2).sum(axis=1))

    # Get top N closest
    top_idx = np.argsort(distances)[:n_comps]

    result = pool.iloc[top_idx].copy()
    result["distance"] = distances[top_idx]
    max_dist = distances.max() if distances.max() > 0 else 1.0
    result["similarity"] = 1.0 - (result["distance"] / max_dist)

    return result


def find_comps_batch(
    prospects_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    player_type: str = "hitter",
    n_comps: int = 5,
) -> dict[int, pd.DataFrame]:
    """Find comps for multiple prospects at once.

    Returns dict of player_id -> comps DataFrame.
    """
    results = {}
    for idx, row in prospects_df.iterrows():
        pid = row.get("player_id", idx)
        comps = find_comps(row, historical_df, player_type, n_comps)
        results[pid] = comps
    return results
