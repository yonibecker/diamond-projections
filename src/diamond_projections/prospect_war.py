"""Stats-only prospect WAR model (replaced the tier pipeline 2026-11-13).

Two pieces, both fit on the same historical prospect pool:

* **Comps.** The existing ``CompModel`` kNN with every scouting grade
  (``SCOUTING_FEATURES``) at zero distance weight. A prospect's projection
  is his ``N_COMPS`` nearest comps' actual fWAR paths
  (``trajectory.comp_draws``), weighted by similarity alone, with no tiers.
* **WAR regressor.** A gradient-boosted regression of career fWAR on the
  same stats features (no scouting grades) plus the dev stage. Its
  prediction and the comps' own 7-yr mean feed the linear level stack in
  ``trajectory.Corrections.apply_prospect``, which scales the comp paths to
  that level.

Walk-forward (as-of 2012/2014/2016/2019, leave-one-year-out), vs the tier
pipeline (comp → GBM classifier → Platt → FV prior → tier reweighting):
7-yr fWAR RMSE 2.43 → 2.24 hitters, 1.73 → 1.58 pitchers; the top 5% by
projection realized 6.29 → 6.65 / 4.04 → 4.29 fWAR. See CLAUDE.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from diamond_projections.model import CompModel, _feature_cols, build_historical_pool

SCOUTING_FEATURES = frozenset({
    "fv_blend", "fg_fv", "pipeline_fv", "hit_future", "raw_future", "spd_future",
    "fld_future", "game_future", "fb_grade", "cb_grade", "sl_grade", "ch_grade", "cmd_grade",
})
N_COMPS = 100
POOL_MIN_DRAFT = 1995
POOL_MATURITY = 10          # production: drafts <= newest draft - 10
GBM_PARAMS = dict(max_depth=4, learning_rate=0.05, max_iter=300,
                  min_samples_leaf=30, random_state=0)
CAREER_WAR_FLOOR = -5.0


def gbm_feature_cols(player_type: str, available) -> list[str]:
    return [c for c in _feature_cols(player_type)
            if c not in SCOUTING_FEATURES and c in available] + ["dev_stage_rank"]


class ProspectWARModel:
    def __init__(self, player_type: str):
        self.player_type = player_type
        self.comp = CompModel(player_type, zero_weight_features=SCOUTING_FEATURES)
        self.gbm = None
        self.gbm_cols: list[str] = []

    def fit(self, pool: pd.DataFrame) -> "ProspectWARModel":
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.comp.fit(pool)
        tr = pool[pool["has_outcome"].astype(bool)]
        self.gbm_cols = gbm_feature_cols(self.player_type, tr.columns)
        self.gbm = HistGradientBoostingRegressor(**GBM_PARAMS)
        self.gbm.fit(tr[self.gbm_cols].astype(float).values,
                     tr["career_war"].clip(lower=CAREER_WAR_FLOOR).astype(float).values)
        return self

    def gbm_career(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows.reindex(columns=self.gbm_cols).astype(float).values
        return self.gbm.predict(X)

    def project(self, row: pd.Series, n_comps: int = N_COMPS) -> dict | None:
        """``{"comps": DataFrame, "gbm_career": float}`` or None (no comps)."""
        comps = self.comp.project(row, n_comps=n_comps).get("comps")
        if comps is None or len(comps) == 0:
            return None
        return {"comps": comps.reset_index(drop=True),
                "gbm_career": float(self.gbm_career(row.to_frame().T)[0])}


def production_pool(features: pd.DataFrame, player_type: str) -> pd.DataFrame:
    """Drafts 1995 … newest draft − 10 with an outcome (as validated)."""
    max_draft = int(features["effective_draft_year"].max()) - POOL_MATURITY
    return build_historical_pool(features, min_draft_year=POOL_MIN_DRAFT,
                                 max_draft_year=max_draft, min_years_matured=0,
                                 player_type=player_type)
