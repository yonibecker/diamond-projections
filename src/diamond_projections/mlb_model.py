"""MLB comp model — kNN over historical (player, season) rows.

Parallel to the frozen prospect ``CompModel`` (``model.py``), with its own
MLB feature pipeline (``mlb_features.py``). For a query row (a player as of
the end of some season) it finds the ``n_comps`` most similar historical
(player, season) rows and returns a distribution of forward fWAR
*trajectories*: one sampled path per draw, ``war_y1 … war_y{HORIZON}``.
Every downstream metric (rest-of-career p10/p50/p90, next-3-yr fWAR, and
later surplus $) is a functional of those paths, so they stay mutually
consistent.

Distance
--------
Median-impute → standardize → per-feature weight → L2, plus bilaterally
gated groups (OAA 2016+, IL history 2011+, Statcast 2015+). A gated group
contributes only when the query has values; comps that also have values
get their real squared z-distance, comps without values get the *median*
term of comps that do. (The prospect model's Statcast bonus adds zero for
comps lacking data, which systematically favours pre-Statcast comps; the
median fill keeps gated groups neutral to era.)

Censoring
---------
Comps whose forward path runs past the training cutoff (active players)
have NaN tail years. Paths are completed by *survivor-conditioned hot-deck*:
the tail is borrowed from another neighbour (drawn by kernel weight) whose
path is observed at that horizon and who was still playing at the horizon
where the censored comp was cut off. Up to ``_MAX_HOPS`` hops; anything left
unfilled after that is set to 0 (treated as retired) — rare, and only at
long horizons.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from diamond_projections.config import MODEL_DIR
from diamond_projections.mlb_features import (
    HITTER_FEATURES,
    HITTER_GATED,
    HORIZON,
    PITCHER_FEATURES,
    PITCHER_GATED,
    PLAYED_COLS,
    TARGET_COLS,
)

logger = logging.getLogger(__name__)

HITTER_WEIGHTS = {
    "age": 3.0, "service_years": 1.0, "career_war_to_date": 1.5,
    "w_wrc_plus": 2.0, "w_war_rate": 2.5, "w_k_pct": 0.8, "w_bb_pct": 0.8,
    "w_iso": 0.8, "w_babip": 0.4, "w_bsr_rate": 0.6, "w_fld_rate": 1.0,
    "w_pos_rate": 1.2, "pa_y0_log": 1.5, "pa_3y_log": 1.2,
    "war_y0": 2.0, "war_ym1": 1.0, "d_wrc_plus": 0.4, "d_war_rate": 0.4,
}
PITCHER_WEIGHTS = {
    "age": 3.0, "service_years": 1.0, "career_war_to_date": 1.5,
    "w_fip_minus": 2.0, "w_war_rate": 2.5, "w_k_pct": 1.2, "w_bb_pct": 0.8,
    "w_hr9": 0.5, "sp_fraction": 2.0, "ip_y0_log": 1.5, "ip_3y_log": 1.2,
    "war_y0": 2.0, "war_ym1": 1.0, "d_fip_minus": 0.4, "d_k_pct": 0.4,
}
GATED_WEIGHTS = {
    "hitter": {"oaa": 1.0, "injury": 0.5, "statcast": 0.8},
    "pitcher": {"injury": 0.7, "statcast": 2.0},
}
# Pitcher Statcast 0.8 -> 2.0 (2026-11-15), after the Savant pull's floor
# dropped from 100 to 25 batters faced (pool coverage 25% -> 89%). Raw next-3
# RMSE over as-of 2016-2022: 2.206 -> 2.198, better in 5 of 6 years; 4.0 cut
# RMSE further only through bias (which the corrections remove) and lost rho.
# MiLB level shift (hitters). The comp search sees only the MLB line, so a
# 42-PA call-up after 588 strong AA PA projects like any 42-PA call-up.
# Each played forward season of the query's paths is shifted by
#   DEFAULT_MILB_SHIFT * milb_share_y0 * z(milbe_woba_y0)
# WAR, where z is standardized over pool rows with MiLB time (clipped
# to ±3). Full-season MLBers (share 0) are untouched. Pitchers: no
# MiLB shift (FIP and K/BB variants were noise in walk-forward).
DEFAULT_MILB_SHIFT = 0.3          # swept 0-0.6 on as-of 2012+2016; 2019 held out
_MAX_HOPS = 4
# Tuned on as-of 2012 + 2016 only (scripts/sweep_mlb_comp.py); 2019/2022 held out.
DEFAULT_ANCHOR = 0.8
# Hitters coming off an injury-shortened season: the anchor level uses his
# usual playing time (mean of the prior two seasons) when he spent at least
# this many days on an MLB injured list (actual days, rebuilt from the
# transactions feed). Good regulars after a shortened season were
# under-projected by ~1 next-3 WAR; gated on IL time so benched or declining
# players aren't lifted. Swept 15/30/45 and ungated on as-of 2012-2021
# (2026-11-15). Pitchers: off (their injuries recur; no variant helped).
DEFAULT_USUAL_PT_MIN_IL = 15.0
DEFAULT_N_COMPS = 100


def marcel_level(df: pd.DataFrame, player_type: str, mean_rate: float,
                 usual_pt: bool = False, usual_pt_min_il: float | None = None) -> np.ndarray:
    """Marcel-style next-season WAR estimate from y0/y-1/y-2 raw lines.

    Used to *anchor* comp paths: a comp who was producing at a different
    level than the query gets its played seasons shifted by the gap.
    """
    hitter = player_type == "hitter"
    wts = (5, 4, 3) if hitter else (3, 2, 1)
    ballast = 1200.0 if hitter else 134.0
    v = [df[f"raw_vol_{i}"].to_numpy(float) for i in range(3)]
    w = [df[f"raw_war_{i}"].to_numpy(float) for i in range(3)]
    num = sum(a * x for a, x in zip(wts, w)) + ballast * mean_rate
    den = sum(a * x for a, x in zip(wts, v)) + ballast
    if hitter:
        # usual_pt: a season short of his usual (mean of the prior two)
        # counts at the usual playing time, so one injured year doesn't
        # cut the anchor level.
        v0 = v[0]
        if usual_pt:
            usual = np.maximum(v[0], np.nanmean(np.vstack([v[1], v[2]]), axis=0))
            if usual_pt_min_il is not None:
                il = (df["il_days_y0"].to_numpy(float) if "il_days_y0" in df
                      else np.full(len(df), np.nan))
                usual = np.where(np.nan_to_num(il) >= usual_pt_min_il, usual, v[0])
            v0 = usual
        pt = 0.5 * v0 + 0.1 * v[1] + 200.0
    else:
        sp = np.nan_to_num(df["sp_fraction"].to_numpy(float)) >= 0.5
        pt = 0.5 * v[0] + 0.1 * v[1] + np.where(sp, 60.0, 25.0)
    return num / den * pt


class MLBCompModel:
    """kNN comp model for MLB players; mirrors ``CompModel``'s fit/find/project."""

    def __init__(self, player_type: str, feature_weights: dict | None = None,
                 gated_weights: dict | None = None,
                 anchor_strength: float = DEFAULT_ANCHOR,
                 milb_shift: float | None = None, usual_pt: bool | None = None,
                 usual_pt_min_il: float | None = DEFAULT_USUAL_PT_MIN_IL):
        if player_type not in ("hitter", "pitcher"):
            raise ValueError(player_type)
        self.player_type = player_type
        self.feature_cols = list(HITTER_FEATURES if player_type == "hitter"
                                 else PITCHER_FEATURES)
        base = HITTER_WEIGHTS if player_type == "hitter" else PITCHER_WEIGHTS
        self.feature_weights = dict(base, **(feature_weights or {}))
        self.gated_groups = dict(HITTER_GATED if player_type == "hitter"
                                 else PITCHER_GATED)
        self.gated_weights = dict(GATED_WEIGHTS[player_type], **(gated_weights or {}))
        # 0 = raw comp futures; 1 = shift every *played* comp season by the
        # full Marcel-level gap between query and comp.
        self.anchor_strength = anchor_strength
        self.usual_pt = (player_type == "hitter") if usual_pt is None else usual_pt
        self.usual_pt_min_il = usual_pt_min_il
        self.milb_shift = (0.0 if player_type == "pitcher" else
                           DEFAULT_MILB_SHIFT if milb_shift is None else milb_shift)
        self.fitted = False

    # ------------------------------------------------------------------
    def fit(self, pool: pd.DataFrame) -> "MLBCompModel":
        leaked = set(self.feature_cols) & (set(TARGET_COLS) | set(PLAYED_COLS)
                                           | {"roc_war", "next3_war"})
        if leaked:
            raise ValueError(f"target columns in feature list: {sorted(leaked)}")
        X = pool[self.feature_cols].astype(float).to_numpy()
        self.medians = np.nanmedian(X, axis=0)
        self.medians = np.where(np.isnan(self.medians), 0.0, self.medians)
        X = np.where(np.isnan(X), self.medians, X)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.w = np.array([self.feature_weights.get(c, 1.0) for c in self.feature_cols])
        self.pool_X = (X - self.mu) / self.sd * self.w

        self.gated_stats = {}
        self.gated_pool = {}
        for g, cols in self.gated_groups.items():
            cols = [c for c in cols if c in pool.columns]
            G = pool[cols].astype(float).to_numpy()
            mu = np.nanmean(G, axis=0) if np.isfinite(G).any() else np.zeros(len(cols))
            sd = np.nanstd(G, axis=0) if np.isfinite(G).any() else np.ones(len(cols))
            mu = np.where(np.isnan(mu), 0.0, mu)
            sd = np.where(~np.isfinite(sd) | (sd < 1e-9), 1.0, sd)
            self.gated_stats[g] = (cols, mu, sd)
            self.gated_pool[g] = (G - mu) / sd

        self.Y = pool[TARGET_COLS].astype(float).to_numpy()
        self.P = pool[PLAYED_COLS].astype(float).to_numpy()
        self.n_obs = np.isfinite(self.Y).sum(axis=1)
        vol = pool["raw_vol_0"].to_numpy(float)
        self.mean_rate = float(pool["raw_war_0"].to_numpy(float).sum() / max(vol.sum(), 1.0))
        self.level = marcel_level(pool, self.player_type, self.mean_rate,
                                  getattr(self, "usual_pt", False),
                                  getattr(self, "usual_pt_min_il", None))
        self.milb_stats = None
        if "milbe_woba_y0" in pool.columns:
            w = pool.loc[pool["milb_share_y0"] > 0, "milbe_woba_y0"].dropna()
            if len(w) > 1:
                self.milb_stats = (float(w.mean()), float(w.std()) or 1.0)
        keep = ["fg_id", "name", "anchor_year", "age", "position_group",
                "war_y0", "retired"]
        self.meta = pool[[c for c in keep if c in pool.columns]].reset_index(drop=True)
        self.fitted = True
        logger.info("Fit MLBCompModel(%s) on %d rows", self.player_type, len(pool))
        return self

    # ------------------------------------------------------------------
    def _distances(self, row: pd.Series) -> np.ndarray:
        x = np.array([row.get(c, np.nan) for c in self.feature_cols], dtype=float)
        x = np.where(np.isnan(x), self.medians, x)
        xz = (x - self.mu) / self.sd * self.w
        d2 = ((self.pool_X - xz) ** 2).sum(axis=1)
        for g, (cols, mu, sd) in self.gated_stats.items():
            wg = self.gated_weights.get(g, 0.0)
            if wg <= 0:
                continue
            q = np.array([row.get(c, np.nan) for c in cols], dtype=float)
            qmask = np.isfinite(q)
            if not qmask.any():
                continue
            qz = (q - mu) / sd
            Gp = self.gated_pool[g][:, qmask]
            has = np.isfinite(Gp).all(axis=1)
            if not has.any():
                continue
            term = np.full(len(Gp), np.nan)
            term[has] = ((Gp[has] - qz[qmask]) ** 2).sum(axis=1)
            term[~has] = np.median(term[has])
            d2 = d2 + wg ** 2 * term
        d = np.sqrt(d2)
        fg = row.get("fg_id")
        if fg is not None and "fg_id" in self.meta.columns:
            d[self.meta["fg_id"].to_numpy() == fg] = np.inf
        return d

    def find_comps(self, row: pd.Series, n_comps: int = DEFAULT_N_COMPS) -> pd.DataFrame:
        """Top-``n_comps`` historical rows with distance and kernel weight."""
        if not self.fitted:
            raise RuntimeError("fit() first")
        d = self._distances(row)
        n = min(n_comps, int(np.isfinite(d).sum()))
        idx = np.argpartition(d, n - 1)[:n]
        idx = idx[np.argsort(d[idx])]
        h = max(float(np.median(d[idx])), 1e-6)
        w = np.exp(-0.5 * (d[idx] / h) ** 2)
        w = w / w.sum()
        out = self.meta.iloc[idx].copy()
        out["pool_idx"] = idx
        out["distance"] = d[idx]
        out["weight"] = w
        for k in (1, 2, 3):
            out[f"war_y{k}"] = self.Y[idx, k - 1]
        out["n_obs_years"] = self.n_obs[idx]
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    def _complete_paths(self, idx: np.ndarray, w: np.ndarray, m: int,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return (paths, played, path_weights, owner) with censored tails filled."""
        Y = self.Y[idx]
        P = self.P[idx]
        nob = self.n_obs[idx]
        paths = np.repeat(Y, m, axis=0)
        played = np.repeat(P, m, axis=0)
        owner = np.repeat(np.arange(len(idx)), m)
        pw = np.repeat(w / m, m)
        cut = np.repeat(nob, m)          # first unobserved offset (0-based)
        for _ in range(_MAX_HOPS):
            todo = np.where(cut < HORIZON)[0]
            if not len(todo):
                break
            for i in todo:
                c = int(cut[i])
                # donors: observed at offset c, and played in [c-2, c-1]
                # (offsets are 0-based into y1..yH; anchor season always played)
                lo = max(c - 2, 0)
                if c == 0:
                    alive = np.ones(len(idx), dtype=bool)
                else:
                    alive = np.nansum(P[:, lo:c], axis=1) > 0
                elig = (nob > c) & alive
                elig[owner[i]] = False
                if not elig.any():
                    paths[i, c:] = np.where(np.isnan(paths[i, c:]), 0.0, paths[i, c:])
                    played[i, c:] = np.where(np.isnan(played[i, c:]), 0.0, played[i, c:])
                    cut[i] = HORIZON
                    continue
                pe = w * elig
                j = rng.choice(len(idx), p=pe / pe.sum())
                seg = Y[j, c:]
                paths[i, c:] = seg
                played[i, c:] = P[j, c:]
                cut[i] = c + int(np.isfinite(seg).cumprod().sum())
        paths = np.where(np.isnan(paths), 0.0, paths)
        played = np.where(np.isnan(played), 0.0, played)
        return paths, played, pw, owner

    def milb_level_shift(self, row: pd.Series) -> float:
        """WAR added to each played forward season for the anchor season's
        MiLB line (see ``DEFAULT_MILB_SHIFT``); 0 when it doesn't apply."""
        gamma = getattr(self, "milb_shift", 0.0)      # pickles predating it
        stats = getattr(self, "milb_stats", None)
        share = row.get("milb_share_y0", np.nan)
        woba = row.get("milbe_woba_y0", np.nan)
        if not gamma or stats is None or not (share > 0) or not np.isfinite(woba):
            return 0.0
        z = float(np.clip((woba - stats[0]) / stats[1], -3.0, 3.0))
        return gamma * float(share) * z

    def project(self, row: pd.Series, n_comps: int = DEFAULT_N_COMPS, n_samples: int = 1000,
                seed: int = 0, return_samples: bool = False) -> dict:
        """Forward WAR-by-year distribution and derived summaries."""
        comps = self.find_comps(row, n_comps=n_comps)
        if comps.empty:
            return {}
        rng = np.random.default_rng(seed)
        idx = comps["pool_idx"].to_numpy()
        w = comps["weight"].to_numpy()
        m = max(1, int(np.ceil(n_samples / len(idx))))
        paths, played, pw, owner = self._complete_paths(idx, w, m, rng)
        if self.anchor_strength:
            q_level = float(marcel_level(row.to_frame().T, self.player_type,
                                         self.mean_rate, getattr(self, "usual_pt", False),
                                         getattr(self, "usual_pt_min_il", None))[0])
            gap = q_level - self.level[idx][owner]
            paths = paths + self.anchor_strength * gap[:, None] * played
        shift = self.milb_level_shift(row)
        if shift:
            paths = paths + shift * played
        draw =rng.choice(len(paths), size=n_samples, p=pw / pw.sum())
        S = paths[draw]
        played_S = played[draw]
        roc = S.sum(axis=1)
        nxt3 = S[:, :3].sum(axis=1)
        q = [0.1, 0.5, 0.9]
        out = {
            "war_by_year_mean": S.mean(axis=0),
            "war_by_year_p10": np.quantile(S, 0.1, axis=0),
            "war_by_year_p50": np.quantile(S, 0.5, axis=0),
            "war_by_year_p90": np.quantile(S, 0.9, axis=0),
            "roc_mean": float(roc.mean()),
            "next3_mean": float(nxt3.mean()),
            "comps": comps,
        }
        for name, arr in (("roc", roc), ("next3", nxt3)):
            p10, p50, p90 = np.quantile(arr, q)
            out[f"{name}_p10"], out[f"{name}_p50"], out[f"{name}_p90"] = (
                float(p10), float(p50), float(p90))
        if return_samples:
            out["samples"] = S
            out["played_samples"] = played_S   # 1 = draw has an MLB line that year
        return out


def project_frame(model: MLBCompModel, rows: pd.DataFrame,
                  window: int | None = None, **kw) -> pd.DataFrame:
    """Batch ``project`` → one summary row per query row.

    ``window`` additionally summarizes the sum of the first ``window``
    forward years (used to score against a fully-observed outcome window).
    """
    recs = []
    for i, (_, r) in enumerate(rows.iterrows()):
        p = model.project(r, seed=i, return_samples=window is not None, **kw)
        if not p:
            continue
        rec = {"fg_id": r.get("fg_id"), "anchor_year": r.get("anchor_year")}
        if window is not None:
            ws = p["samples"][:, :window].sum(axis=1)
            rec["window_mean"] = float(ws.mean())
            rec["window_p10"], rec["window_p90"] = (float(x) for x in np.quantile(ws, [0.1, 0.9]))
        for key in ("roc_p10", "roc_p50", "roc_p90", "roc_mean",
                    "next3_p10", "next3_p50", "next3_p90", "next3_mean"):
            rec[key] = p[key]
        for k in range(3):
            rec[f"proj_war_y{k + 1}"] = float(p["war_by_year_mean"][k])
        recs.append(rec)
    return pd.DataFrame(recs)


def save_mlb_model(model: MLBCompModel) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"mlb_{model.player_type}_comp_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path


def load_mlb_model(player_type: str) -> MLBCompModel | None:
    path = MODEL_DIR / f"mlb_{player_type}_comp_model.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
