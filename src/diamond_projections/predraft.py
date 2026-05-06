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
    "hit_future",
    "raw_future",
    "game_future",
    "spd_future",
    "fld_future",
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
    "fb_grade",
    "cb_grade",
    "sl_grade",
    "ch_grade",
    "cmd_grade",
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
    "fg_fv":              2.5,  # bumped — strongest pre-draft signal
    # Tool grades (20-80 scale). Each contributes modestly so the
    # collection adds signal without dominating fg_fv.
    "hit_future":         0.8,
    "raw_future":         0.8,
    "game_future":        0.6,
    "spd_future":         0.5,
    "fld_future":         0.5,
    "fb_grade":           0.8,
    "cb_grade":           0.5,
    "sl_grade":           0.5,
    "ch_grade":           0.5,
    "cmd_grade":          0.7,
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


# ---------------------------------------------------------------------------
# Training entry point + amateur-class prediction
# ---------------------------------------------------------------------------

# Position-group flags. Mirrors the encoding in features.py so the
# amateur predictor produces compatible feature rows.
_HITTER_POSITION_GROUPS = {
    "C":   {"is_catcher": 1, "is_middle_if": 0, "is_corner": 0, "is_outfielder": 0},
    "SS":  {"is_catcher": 0, "is_middle_if": 1, "is_corner": 0, "is_outfielder": 0},
    "2B":  {"is_catcher": 0, "is_middle_if": 1, "is_corner": 0, "is_outfielder": 0},
    "3B":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 1, "is_outfielder": 0},
    "1B":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 1, "is_outfielder": 0},
    "DH":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 1, "is_outfielder": 0},
    "OF":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 0, "is_outfielder": 1},
    "LF":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 0, "is_outfielder": 1},
    "CF":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 0, "is_outfielder": 1},
    "RF":  {"is_catcher": 0, "is_middle_if": 0, "is_corner": 0, "is_outfielder": 1},
}
_HITTER_POSITIONS = set(_HITTER_POSITION_GROUPS) | {"H", "OF/1B", "UTIL"}
_PITCHER_POSITIONS = {"P", "SP", "RP", "SIRP"}


def fit_predraft_models(
    min_draft_year: int = 2005,
    max_draft_year: int = 2018,
) -> dict[str, PreDraftModel]:
    """Fit hitter and pitcher pre-draft models on Draft+0 historical
    cohorts. Returns the fitted models; persistence is the caller's
    responsibility (use ``save_predraft``).

    The training pool: every player drafted in
    ``[min_draft_year, max_draft_year]`` with a stable career outcome
    (``has_outcome=True``) and a Draft+0 feature row in
    ``build_*_features``. Default 2005-2018 trades a wider window for
    minimal label noise — 2018 draftees by 2026 have had 8 years to
    play out.
    """
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features,
    )
    out: dict[str, PreDraftModel] = {}
    for ptype in ("hitter", "pitcher"):
        feats = (build_hitter_features(use_cache=True)
                 if ptype == "hitter"
                 else build_pitcher_features(use_cache=True))
        d0 = feats[
            (feats["dev_stage"] == "Draft+0")
            & (feats["effective_draft_year"] >= min_draft_year)
            & (feats["effective_draft_year"] <= max_draft_year)
            & feats["has_outcome"].fillna(False)
        ].copy()
        if d0.empty:
            logger.warning("No Draft+0 pool rows for %s in [%d, %d]",
                           ptype, min_draft_year, max_draft_year)
            continue
        m = PreDraftModel(player_type=ptype)
        m.fit(d0)
        out[ptype] = m
        logger.info("Fit %s predraft model: pool=%d", ptype, len(d0))
    return out


def _amateur_feature_row(
    player, scouting, player_type: str,
) -> pd.Series:
    """Build a single feature row for an amateur prospect from
    Player + ScoutingGrades records. Used by ``predict_amateur_class``
    to feed un-drafted 2026 amateurs through ``PreDraftModel.project``
    without going through ``features.py`` (which requires Season rows
    they don't have yet).
    """
    pos = (player.primary_position or "").upper().strip()
    is_hitter = (player_type == "hitter")
    if is_hitter:
        pos_flags = _HITTER_POSITION_GROUPS.get(
            pos, {"is_catcher": 0, "is_middle_if": 0,
                  "is_corner": 1, "is_outfielder": 0},
        )
    else:
        # Pitcher is_starter heuristic: SP / SIRP → starter, else
        # reliever. SIRP = "starter or relief pitcher", treat as starter
        # since FG uses it for two-pitch starters who could relieve.
        is_starter = 1 if pos in {"SP", "SIRP", "P"} else 0
        pos_flags = {"is_starter": is_starter}

    is_intl = 0 if (player.country or "USA").upper() == "USA" else 1

    base = {
        "draft_round":      np.nan,
        "draft_pick_log":   np.nan,
        "signing_bonus_log": np.nan,
        "height_inches":    float(player.height_inches) if player.height_inches else np.nan,
        "weight_lbs":       float(player.weight_lbs) if player.weight_lbs else np.nan,
        "is_international": float(is_intl),
    }
    base.update({k: float(v) for k, v in pos_flags.items()})
    base["fg_fv"] = float(scouting.fv) if scouting and scouting.fv is not None else np.nan
    if is_hitter:
        for tool in ("hit_future", "raw_future", "game_future",
                     "spd_future", "fld_future"):
            v = getattr(scouting, tool, None) if scouting else None
            base[tool] = float(v) if v is not None else np.nan
    else:
        for tool in ("fb_grade", "cb_grade", "sl_grade",
                     "ch_grade", "cmd_grade"):
            v = getattr(scouting, tool, None) if scouting else None
            base[tool] = float(v) if v is not None else np.nan
    return pd.Series(base)


def predict_amateur_class(
    session=None, *, draft_year: int = 2026,
    n_comps: int = 30,
) -> pd.DataFrame:
    """Project every amateur prospect on the FG draft board for the
    given ``draft_year``. Identifies amateurs by either:
      - synthetic mlb_id (``Player.mlb_id >= 9_000_000`` — flagged
        by ``amateur_ingest.py``), OR
      - existing Player rows with a non-null ``ScoutingGrades.ovr_rank``
        AND a fresh ``ScoutingGrades.updated_at`` from the latest
        amateur ingest run (within the last 30 days).

    Returns one row per prospect with columns:
      player_id, name, primary_position, school_type, fg_fv,
      ovr_rank (FG's consensus rank), p_mlber, p_star,
      projected_career_war, projected_peak_war, role_tier,
      tier_probs (dict).

    Player_type inference: position-based. Hitter primary_position →
    hitter model; pitcher primary_position → pitcher model.
    """
    from datetime import datetime, timedelta

    from diamond_projections.db import Session
    from diamond_projections.models import Player, ScoutingGrades

    own = session is None
    if own:
        session = Session()
    try:
        # Pull all amateur-board prospects with a recent updated_at —
        # the population the amateur scrapers just landed. Two sources:
        #   - 'fangraphs' (amateur_ingest.py)
        #   - 'mlb_pipeline' (pipeline_ingest.py)
        # Both flow through the same predraft model. The
        # ``ovr_rank`` field carries the source's published rank (FG's
        # DraftRank or Pipeline's selection rank).
        # 90-day window: tight enough that prior-year boards (which
        # repeat annually) don't leak in, loose enough that the cloud's
        # bootstrapped DB doesn't lose its amateur cohort if the latest
        # snapshot is a few weeks behind a fresh local ingest.
        recent_cutoff = datetime.utcnow() - timedelta(days=90)
        rows = (
            session.query(Player, ScoutingGrades)
            .join(ScoutingGrades, ScoutingGrades.player_id == Player.id)
            .filter(ScoutingGrades.data_source.in_(
                ["fangraphs", "mlb_pipeline"]
            ))
            .filter(ScoutingGrades.updated_at >= recent_cutoff)
            .filter(ScoutingGrades.ovr_rank.isnot(None))
            .all()
        )
        # Restrict to the year's amateur cohort:
        #   1. Synthetic IDs (≥ 9_000_000) — agent-created amateurs.
        #   2. Existing Player rows that are STILL UNSIGNED — i.e.
        #      ``signing_bonus IS NULL``. Signed pros (Andrew Painter
        #      drafted 2021 + $3.9M bonus, Noah Schultz drafted 2022
        #      + $2.8M) shouldn't appear in the 2026 amateur cohort
        #      even if their ScoutingGrades got updated by the
        #      scrape pass. Re-eligible college players (Roch
        #      Cholowsky drafted 2023 didn't sign, now at UCLA;
        #      Drew Burress, Aidan Teel) have signing_bonus=NULL
        #      and pass the filter.
        # Audit fix follow-up (limitation #4 in CLAUDE.md).
        rows = [
            (p, sg) for (p, sg) in rows
            if (p.mlb_id is not None and p.mlb_id >= 9_000_000)
            or (
                sg.ovr_rank is not None and 1 <= sg.ovr_rank <= 1000
                and (p.signing_bonus is None or p.signing_bonus == 0)
            )
        ]
    finally:
        if own:
            session.close()

    if not rows:
        return pd.DataFrame()

    h_model = load_predraft("hitter")
    p_model = load_predraft("pitcher")
    if h_model is None and p_model is None:
        raise RuntimeError(
            "No predraft models found. Run `diamond fit-predraft` first."
        )

    out_rows = []
    for player, sg in rows:
        pos = (player.primary_position or "").upper().strip()
        ptype = "pitcher" if pos in _PITCHER_POSITIONS else "hitter"
        model = h_model if ptype == "hitter" else p_model
        if model is None:
            continue
        row = _amateur_feature_row(player, sg, ptype)
        try:
            proj = model.project(row, n_comps=n_comps)
        except Exception as e:  # noqa: BLE001  defensive — single-player projection
            logger.warning("predraft projection failed for %s: %s",
                           player.name_full, e)
            continue
        out_rows.append({
            "player_id":    player.id,
            "name":         player.name_full,
            "player_type":  ptype,
            "primary_position": pos or "",
            "school_type":  sg.school_type or "",
            "fg_fv":        float(sg.fv) if sg.fv is not None else None,
            "ovr_rank":     int(sg.ovr_rank) if sg.ovr_rank is not None else None,
            "p_mlber":      proj["p_mlber"],
            "p_star":       proj["p_star"],
            "projected_career_war": proj["projected_career_war"],
            "projected_peak_war":   proj["projected_peak_war"],
            "tier_probs":   proj["tier_probs"],
        })
    df = pd.DataFrame(out_rows)
    if df.empty:
        return df

    # role_tier: max of all tiers — but for Draft+0 prospects, Bust
    # frequently wins by mass (most amateurs don't make it), which
    # is misleading when projected career WAR + P(MLBer) say the
    # prospect is real. Audit fix A7: when P(MLBer) ≥ 0.50, pick
    # the top NON-BUST tier so a 13-WAR projection isn't labeled
    # Bust just because the comp pool's base rate is high-Bust.
    def _role(row):
        d = row["tier_probs"]
        if not d:
            return "Bust"
        if row["p_mlber"] >= 0.50:
            non_bust = {t: v for t, v in d.items() if t != "Bust"}
            if non_bust and max(non_bust.values()) > 0:
                return max(non_bust, key=non_bust.get)
        return max(d, key=d.get)
    df["role_tier"] = df.apply(_role, axis=1)
    return df.sort_values("projected_career_war", ascending=False).reset_index(drop=True)
