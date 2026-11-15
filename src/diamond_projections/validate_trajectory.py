"""Walk-forward checks for the unified trajectory layer (Phase 2).

Three questions, all answered on honest as-of cohorts (every artifact fit
only on data visible at ``as_of_year`` A; outcomes are realized fWAR in
A+1 … 2026):

1. **Prospect scale.** Do the stats-only prospect model's per-season paths
   (``prospect_war.ProspectWARModel`` + ``trajectory.comp_draws``) sum to
   the fWAR that prospects actually produce? The cohort is the honest
   holdout (drafts A-7 … A, production stage picker) with the comp model
   and WAR regressor fit on the temporal pool. Each as-of year in
   ``PROSPECT_AS_OF`` is scored with the level stack fit on the others;
   production pools all four.
2. **MLB bias by forward season.** For the Phase 1 eval cohort (every
   player with a qualifying MLB season in A), per-season calibration curves
   by age bucket and forward-offset group (``T.MLB_OFFSET_GROUPS``). Each
   as-of year in ``MLB_AS_OF`` is scored with curves fit on the as-of years
   at least 3 seasons away; production curves pool every year.
3. **Gray-zone ramp.** For holdout prospects who already have MLB time at
   A, both models project next-3 fWAR; we sweep ``(lo, hi)`` ramps for the
   MLB share and score blended next-3 RMSE against either model alone.

``run`` returns a results dict and writes ``data/validation/
trajectory_walk_forward.md`` plus a JSON of the fitted corrections that
``snapshot.build_snapshot`` loads.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diamond_projections.config import DATA_DIR
from diamond_projections.mlb_features import (
    HORIZON, build_mlb_pool, load_fg_tables, load_side_tables,
)
from diamond_projections.mlb_model import MLBCompModel
from diamond_projections import trajectory as T

logger = logging.getLogger(__name__)

VALIDATION_DIR = DATA_DIR / "validation"
CORRECTIONS_PATH = VALIDATION_DIR / "trajectory_corrections.json"
REPORT_PATH = VALIDATION_DIR / "trajectory_walk_forward.md"
LAST_YEAR = 2026
PROSPECT_AS_OF = (2012, 2014, 2016, 2019)   # leave-one-year-out
MLB_AS_OF = (2010, 2012, 2014, 2016, 2018, 2019, 2021, 2022, 2023, 2024)
MLB_HOLDOUT_GAP = 3                # score year A with curves fit on |B - A| >= 3
MLB_CHECK_YEAR = 2016              # Methodology entry (10 observed seasons)
HOLDOUT_LOOKBACK = 8
N_PROSPECT_COMPS = 100
RAMP_GRID = {
    "hitter": [(lo, hi) for lo in (0, 50, 130)
               for hi in (1, 25, 50, 100, 150, 300, 600, 1000, 1500, 2500) if hi > lo],
    "pitcher": [(lo, hi) for lo in (0, 20, 50)
                for hi in (1, 10, 20, 50, 100, 150, 250, 400, 600) if hi > lo],
}
# Ramps set by judgment instead of the sweep's minimum. Hitters: the sweep's
# best (0-50 PA, pooled next-3 RMSE 2.999) ties 0-100 / 0-150 / 0-300 (3.000)
# within noise. The per-year winner moves between 25 and 300 PA, and a
# bootstrap picks 0-50 only 34% of the time. 0-150 trusts the minor-league
# record longer for short call-ups at no measurable cost (2026-11-13).
RAMP_OVERRIDE = {"hitter": (0.0, 150.0)}


def _pid_to_mlbam(con=None) -> dict:
    from diamond_projections.db import engine
    df = pd.read_sql("select id, mlb_id from players", con or engine)
    return dict(zip(df["id"].astype(int), df["mlb_id"]))


def _realized(hist_full: T.FGHistory, pt: str, mlbam, first_season: int,
              n_years: int) -> np.ndarray:
    h = hist_full.seasons(pt, mlbam)
    return np.array([h.get(first_season + k, 0.0) for k in range(n_years)])


def _career_vol(df: pd.DataFrame, vol: str, through: int) -> dict:
    d = df[(df["year"] <= through) & df["mlbam_id"].notna()]
    return d.groupby("mlbam_id")[vol].sum().to_dict()


def mlb_query_rows(player_type: str, data_through: int, bat, pit, side,
                   lookback: int = 3, extra_mlbam_ids: set | None = None) -> pd.DataFrame:
    """Latest MLB anchor row per player within ``lookback`` seasons of
    ``data_through``, with the anchor-volume floor relaxed.
    ``extra_mlbam_ids``: off-side rows for two-way players."""
    q = build_mlb_pool(player_type, data_through, bat=bat, pit=pit, side=side,
                       min_debut=1985, anchor_years=(data_through - lookback, data_through),
                       min_anchor_vol=1e-6, extra_mlbam_ids=extra_mlbam_ids)
    if q.empty:
        return q
    return q.sort_values("anchor_year").drop_duplicates("fg_id", keep="last")


def fit_mlb_model(player_type: str, data_through: int, bat, pit, side) -> MLBCompModel:
    pool = build_mlb_pool(player_type, data_through, bat=bat, pit=pit, side=side,
                          anchor_years=(1995, data_through - 1))
    return MLBCompModel(player_type).fit(pool)


# ---------------------------------------------------------------------------
# 1 + 3: prospect holdout (and gray-zone MLB projections for it)
# ---------------------------------------------------------------------------

def prospect_holdout_eval(player_type: str, as_of: int, *, bat, pit, side,
                          pid_map: dict, hist_full: T.FGHistory,
                          n_draws: int = 500) -> dict:
    from diamond_projections.prospect_war import ProspectWARModel
    from diamond_projections.validate import (
        _build_frozen_features, _fit_temporal_pool, _holdout_rows)

    t0 = time.time()
    feats = _build_frozen_features(player_type, as_of_year=as_of)
    pool = _fit_temporal_pool(feats, as_of, HOLDOUT_LOOKBACK, 8, player_type=player_type)
    holdout = _holdout_rows(feats, as_of, HOLDOUT_LOOKBACK)
    if pool.empty or holdout.empty:
        raise RuntimeError(f"empty pool or holdout {player_type} {as_of}")
    model = ProspectWARModel(player_type).fit(pool)
    gbm = model.gbm_career(holdout)
    logger.info("prospect WAR model %s %d fit in %.0fs (pool %d, holdout %d)", player_type,
                as_of, time.time() - t0, len(pool), len(holdout))
    first = as_of + 1
    n_win = min(LAST_YEAR - as_of, HORIZON)
    hist = T.FGHistory(bat, pit, as_of)
    pid_draft = feats.drop_duplicates("player_id").set_index("player_id")["effective_draft_year"].to_dict()
    ctx = T.ProspectContext(player_type, hist, pid_map, pid_draft, first)
    vol_col = "pa" if player_type == "hitter" else "ip"
    vol = _career_vol(bat if player_type == "hitter" else pit, vol_col, as_of)

    mlb_model = fit_mlb_model(player_type, as_of, bat, pit, side)
    q = mlb_query_rows(player_type, as_of, bat, pit, side).set_index("mlbam_id")

    recs, mean_paths, real_paths, gray, draws = [], [], [], {}, []
    for i, (_, row) in enumerate(holdout.iterrows()):
        comps = model.comp.project(row, n_comps=N_PROSPECT_COMPS).get("comps")
        rng = np.random.default_rng(i)
        dr = T.comp_draws(comps, row, ctx, rng, n_draws=n_draws)
        if dr is None:
            continue
        S, _ = dr
        mlbam = pid_map.get(int(row["player_id"]))
        real = _realized(hist_full, player_type, mlbam, first, HORIZON)
        mv = float(vol.get(mlbam, 0.0)) if mlbam is not None else 0.0
        rec = {"player_id": int(row["player_id"]), "as_of": as_of,
               "dev_stage": row.get("dev_stage"),
               "level": row.get("highest_level"), "gbm_career": float(gbm[i]),
               "age_vs_level": row.get("age_vs_level"),
               "mlb_vol": mv, "p_next3": S[:, :3].sum(1).mean(),
               "p_win": S[:, :n_win].sum(1).mean(),
               "real_next3": real[:3].sum(), "real_win": real[:n_win].sum()}
        if mv > 0 and mlbam is not None and mlbam in q.index:
            qr = q.loc[mlbam]
            if isinstance(qr, pd.DataFrame):
                qr = qr.iloc[0]
            m = T.mlb_draws(mlb_model, qr, first, rng_seed=i, n_draws=n_draws)
            if m is not None:
                rec["m_next3"] = m[0][:, :3].sum(1).mean()
                rec["m_win"] = m[0][:, :n_win].sum(1).mean()
                rec["m_age"] = float(qr["age"])
                # MLB draws aligned to first_season (anchor skip applied),
                # stored raw; corrections are applied at analysis time.
                gray[rec["player_id"]] = m[0].astype(np.float32)
        rec["_i"] = len(recs)
        draws.append(_draw_sums(S, n_win))
        recs.append(rec)
        mean_paths.append(S.mean(axis=0))
        real_paths.append(real)
    logger.info("prospect eval %s %d: %d rows in %.0fs", player_type, as_of,
                len(recs), time.time() - t0)
    return {"frame": pd.DataFrame(recs), "mean_paths": np.array(mean_paths),
            "real_paths": np.array(real_paths), "n_win": n_win, "gray": gray,
            "draws": np.array(draws)}


def _draw_sums(S: np.ndarray, n_win: int) -> np.ndarray:
    """[3, n] float32: per-draw next-3, 7-year and full-window sums."""
    return np.vstack([S[:, :3].sum(1), S[:, :7].sum(1),
                      S[:, :n_win].sum(1)]).astype(np.float32)


# ---------------------------------------------------------------------------
# 2: MLB per-offset bias
# ---------------------------------------------------------------------------

def mlb_offset_eval(player_type: str, as_of: int, *, bat, pit, side,
                    hist_full: T.FGHistory, n_draws: int = 500) -> dict:
    t0 = time.time()
    model = fit_mlb_model(player_type, as_of, bat, pit, side)
    q = build_mlb_pool(player_type, as_of, bat=bat, pit=pit, side=side,
                       anchor_years=(as_of, as_of))
    n_win = min(LAST_YEAR - as_of, HORIZON)
    mean_paths, real_paths, recs, draws = [], [], [], []
    played_paths, real_played = [], []
    for i, (_, r) in enumerate(q.iterrows()):
        out = model.project(r, n_samples=n_draws, seed=i, return_samples=True)
        if not out:
            continue
        S = out["samples"]
        real = _realized(hist_full, player_type, r["mlbam_id"], as_of + 1, HORIZON)
        h = hist_full.seasons(player_type, r["mlbam_id"])
        played_paths.append(out["played_samples"].mean(axis=0))
        real_played.append([float((as_of + 1 + k) in h) for k in range(HORIZON)])
        mean_paths.append(S.mean(axis=0))
        real_paths.append(real)
        draws.append(np.vstack([S[:, :3].sum(1), S[:, :T.MLB_TILT_WINDOW].sum(1),
                                S[:, :n_win].sum(1)]).astype(np.float32))
        recs.append({"fg_id": r["fg_id"], "age": r["age"], "as_of": as_of,
                     "m_next3": S[:, :3].sum(1).mean(), "m_win": S[:, :n_win].sum(1).mean(),
                     "real_next3": real[:3].sum(), "real_win": real[:n_win].sum()})
    logger.info("mlb offset eval %s %d: %d rows in %.0fs", player_type, as_of,
                len(recs), time.time() - t0)
    return {"frame": pd.DataFrame(recs), "mean_paths": np.array(mean_paths),
            "real_paths": np.array(real_paths), "n_win": n_win, "draws": np.array(draws),
            "played_paths": np.array(played_paths), "real_played": np.array(real_played)}


# ---------------------------------------------------------------------------
# Fitting corrections
# ---------------------------------------------------------------------------

SHORT_SEASONS = {2020: 162.0 / 60.0}


def prorate_short_seasons(real_paths: np.ndarray, first_season: int) -> np.ndarray:
    """Scale realized WAR in 60-game 2020 up to a 162-game season.

    Projections assume full seasons; scoring them against an unprorated
    2020 would bias every scale check that touches 2020 (as-of 2016 at
    offset 4, as-of 2019 at offset 1, …).
    """
    out = np.array(real_paths, dtype=float, copy=True)
    for season, f in SHORT_SEASONS.items():
        k = season - first_season
        if 0 <= k < out.shape[1]:
            out[:, k] *= f
    return out


def _fit_curve(proj: np.ndarray, real: np.ndarray, quantiles) -> dict:
    """Quantile bins of the projection + isotonic regression on bin means."""
    from sklearn.isotonic import IsotonicRegression

    if len(proj) == 0:
        return {"x": np.array([1.0]), "y": np.array([1.0]), "n": [0], "raw_y": np.array([1.0])}
    edges = np.unique(np.quantile(proj, quantiles))
    xs, ys, ns = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (proj >= a) & ((proj < b) if b < edges[-1] else (proj <= b))
        if m.sum() >= 10:
            xs.append(proj[m].mean())
            ys.append(real[m].mean())
            ns.append(int(m.sum()))
    if not xs:
        return {"x": np.array([1.0]), "y": np.array([1.0]), "n": [0], "raw_y": np.array([1.0])}
    y = IsotonicRegression(increasing=True).fit(xs, ys, sample_weight=ns).predict(xs)
    return {"x": np.asarray(xs), "y": np.asarray(y), "n": ns, "raw_y": np.asarray(ys)}


MLB_CAL_QUANTILES = [0, .25, .5, .7, .85, .95, .98, 1.0]


def _n_observed(r: dict) -> int:
    """Forward seasons with a realized outcome (first season .. LAST_YEAR)."""
    return LAST_YEAR - r["first"] + 1


def fit_mlb_curves(evals: list[dict]) -> list[list[dict]]:
    """Per-season curves ``[age bucket][offset group]``: projected mean fWAR
    in a forward season -> realized mean that season (2020 prorated),
    pooled over ``evals`` and every observed season in the group. A group no
    cohort observes reuses the previous group's curve."""
    out = []
    for lo, hi in T.MLB_AGE_BUCKETS:
        bucket = []
        for k0, k1 in T.MLB_OFFSET_GROUPS:
            proj, real = [], []
            for r in evals:
                age = r["frame"]["age"].round().to_numpy()
                m = (age >= lo) & (age <= hi)
                rp = prorate_short_seasons(r["real_paths"][m], r["first"])
                for k in range(k0, min(k1, _n_observed(r)) + 1):
                    proj.append(r["mean_paths"][m, k - 1])
                    real.append(rp[:, k - 1])
            if proj or not bucket:
                bucket.append(_fit_curve(np.concatenate(proj) if proj else np.array([]),
                                         np.concatenate(real) if real else np.array([]),
                                         MLB_CAL_QUANTILES))
            else:
                bucket.append(bucket[-1])
        out.append(bucket)
    return out


def fit_mlb_p_active_curves(evals: list[dict]) -> list[list[dict]]:
    """Per (age bucket, offset group): projected share of draws that play
    that season -> realized share with an MLB line. Same layout and
    observed-season rule as ``fit_mlb_curves``."""
    out = []
    for lo, hi in T.MLB_AGE_BUCKETS:
        bucket = []
        for k0, k1 in T.MLB_OFFSET_GROUPS:
            proj, real = [], []
            for r in evals:
                age = r["frame"]["age"].round().to_numpy()
                m = (age >= lo) & (age <= hi)
                for k in range(k0, min(k1, _n_observed(r)) + 1):
                    proj.append(r["played_paths"][m, k - 1])
                    real.append(r["real_played"][m, k - 1])
            if proj or not bucket:
                bucket.append(_fit_curve(np.concatenate(proj) if proj else np.array([]),
                                         np.concatenate(real) if real else np.array([]),
                                         MLB_CAL_QUANTILES))
            else:
                bucket.append(bucket[-1])
        out.append(bucket)
    return out


def season_corrected(curves: list | None, means: np.ndarray, age) -> np.ndarray:
    """Corrected per-season means for one player (exact: ``apply_mlb``
    moves each season's draw mean to its target)."""
    if curves is None:
        return np.asarray(means, float)
    return T.Corrections(mlb={"_": curves}).mlb_season_targets(means, age, "_")


def mlb_corrected(r: dict, curves: list | None, n: int) -> np.ndarray:
    """Per-row corrected projected fWAR summed over the first ``n`` seasons."""
    M = r["mean_paths"]
    ages = r["frame"]["age"].to_numpy()
    return np.array([season_corrected(curves, M[i, :n], ages[i]).sum() for i in range(len(M))])


def fit_prospect_stack(evals: list[dict]) -> dict:
    """Least squares: realized ``PROSPECT_TILT_WINDOW``-season fWAR (2020
    prorated) ~ intercept + comps' own W-season mean + WAR-regressor career
    prediction, pooled over ``evals``."""
    W = T.PROSPECT_TILT_WINDOW
    comp = np.concatenate([r["draws"][:, 1, :].mean(axis=1) for r in evals])
    gbm = np.concatenate([r["frame"]["gbm_career"].to_numpy(float) for r in evals])
    real = np.concatenate([prorate_short_seasons(r["real_paths"], r["first"])[:, :W].sum(1)
                           for r in evals])
    X = np.column_stack([np.ones_like(comp), comp, gbm])
    b = np.linalg.lstsq(X, real, rcond=None)[0]
    return {"intercept": float(b[0]), "comp": float(b[1]), "gbm": float(b[2])}


def prospect_corrected(r: dict, stack: dict | None, col: int) -> np.ndarray:
    """Per-row tilted mean of draw-sum column ``col`` (0 = next-3, 1 = 7-yr,
    2 = full window); the tilt targets the stack's 7-yr level."""
    D = r["draws"]
    if stack is None:
        return D[:, col, :].mean(axis=1)
    c = T.Corrections(prospect={"_": stack})
    gbm = r["frame"]["gbm_career"].to_numpy(float)
    out = np.empty(len(D))
    for i in range(len(D)):
        v = D[i, 1].astype(float)
        w = T.tilt_weights(v, c.prospect_target(float(v.mean()), gbm[i], "_"),
                           min_ess=T.PROSPECT_MIN_ESS_SHARE * len(v))
        out[i] = float((w * D[i, col]).sum())
    return out


P_CAL_QUANTILES = [0, .5, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995, 1.0]


def prospect_p_war2(r: dict, stack: dict) -> tuple[np.ndarray, np.ndarray]:
    """(raw P(window fWAR >= threshold) per row after the level tilt,
    realized indicator) over each cohort's observed window."""
    c = T.Corrections(prospect={"_": stack})
    gbm = r["frame"]["gbm_career"].to_numpy(float)
    D = r["draws"]
    p = np.empty(len(D))
    for i in range(len(D)):
        v7, vw = D[i, 1].astype(float), D[i, 2].astype(float)
        w = T.tilt_weights(v7, c.prospect_target(float(v7.mean()), gbm[i], "_"),
                           min_ess=T.PROSPECT_MIN_ESS_SHARE * len(v7))
        p[i] = float((w * (vw >= T.P_WAR2_THRESHOLD)).sum())
    real = prorate_short_seasons(r["real_paths"], r["first"])[:, :r["n_win"]].sum(1)
    return p, real >= T.P_WAR2_THRESHOLD


def _metrics(pred: np.ndarray, real: np.ndarray) -> dict:
    e = pred - real
    return {"n": int(len(e)), "rmse": float(np.sqrt((e ** 2).mean())),
            "mae": float(np.abs(e).mean()), "bias": float(e.mean()),
            "mean_pred": float(pred.mean()), "mean_real": float(real.mean()),
            "rho": float(spearmanr(pred, real).statistic) if len(e) > 2 else float("nan")}


def _calib_table(pred: np.ndarray, real: np.ndarray) -> pd.DataFrame:
    edges = np.unique(np.quantile(pred, [0, .5, .8, .9, .95, .98, .99, 1.0]))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pred >= a) & ((pred < b) if b < edges[-1] else (pred <= b))
        if m.sum() >= 5:
            rows.append({"projected bucket": f"[{a:.2f}, {b:.2f}]", "n": int(m.sum()),
                         "mean projected": float(pred[m].mean()),
                         "mean realized": float(real[m].mean())})
    return pd.DataFrame(rows)


def _gray_frame(r: dict, curve: dict | None, mlb_f: list | None) -> pd.DataFrame:
    """Rows with both projections: corrected next-3 means for each source."""
    fr = r["frame"]
    if "m_next3" not in fr:
        return fr.iloc[:0]
    g = fr[fr["m_next3"].notna()].copy()
    idx = g["_i"].to_numpy()
    p3 = prospect_corrected({"draws": r["draws"][idx], "frame": g}, curve, 0)
    m3 = [float(season_corrected(mlb_f, r["gray"][pid][:, :3].astype(float).mean(axis=0), age).sum())
          for pid, age in zip(g["player_id"], g["m_age"])]
    real = prorate_short_seasons(r["real_paths"][idx], r["first"])[:, :3].sum(1)
    return g.assign(p3=p3, m3=np.array(m3), real3=real)


def ramp_sweep(g: pd.DataFrame, pt: str) -> pd.DataFrame:
    real, vol = g["real3"].to_numpy(), g["mlb_vol"].to_numpy()
    p, m = g["p3"].to_numpy(), g["m3"].to_numpy()
    out = [{"ramp": "prospect only", "lo": None, "hi": None, **_metrics(p, real)},
           {"ramp": "MLB only", "lo": None, "hi": None, **_metrics(m, real)}]
    for lo, hi in RAMP_GRID[pt]:
        w = np.clip((vol - lo) / (hi - lo), 0, 1)
        out.append({"ramp": f"{lo}-{hi}", "lo": lo, "hi": hi,
                    **_metrics(w * m + (1 - w) * p, real)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def collect(cache_dir: Path | None = None) -> dict:
    """Run (or load cached) every eval cohort. Expensive: ~1 h."""
    import pickle

    bat, pit = load_fg_tables()
    side = load_side_tables()
    pid_map = _pid_to_mlbam()
    hist_full = T.FGHistory(bat, pit, LAST_YEAR)
    res: dict = {"prospect": {}, "mlb": {}}
    jobs = [("mlb", pt, a) for pt in ("hitter", "pitcher") for a in MLB_AS_OF] + \
           [("prospect", pt, a) for pt in ("hitter", "pitcher") for a in PROSPECT_AS_OF]
    for kind, pt, a in jobs:
        # "prospectwar": the stats-only model's holdout (the old tier
        # pipeline's "prospect_*" caches are a different format).
        cp = cache_dir / f"{'prospectwar' if kind == 'prospect' else kind}_{pt}_{a}.pkl" \
            if cache_dir else None
        if cp and cp.exists():
            r = pickle.load(open(cp, "rb"))
        elif kind == "mlb":
            r = mlb_offset_eval(pt, a, bat=bat, pit=pit, side=side, hist_full=hist_full)
        else:
            r = prospect_holdout_eval(pt, a, bat=bat, pit=pit, side=side,
                                      pid_map=pid_map, hist_full=hist_full)
        if cp and not cp.exists():
            pickle.dump(r, open(cp, "wb"))
        res[kind][(pt, a)] = r
    return res


def run(out_path: Path = REPORT_PATH, corrections_path: Path = CORRECTIONS_PATH,
        cache_dir: Path | None = None) -> dict:
    res = collect(cache_dir)
    summary = analyze(res)
    write_report(summary, out_path)
    corrections_path.parent.mkdir(parents=True, exist_ok=True)
    corrections_path.write_text(json.dumps(summary["corrections_json"], indent=2))
    return summary


def analyze(res: dict) -> dict:
    """Fit corrections on the fit years, score on the check years, then
    refit the production corrections on all cohorts pooled."""
    for d in (res["mlb"], res["prospect"]):
        for (pt, a), r in d.items():
            r["first"] = a + 1
    out: dict = {"scale": [], "mlb": [], "ramps": {}, "chosen_ramp": {}, "sweep_best_ramp": {},
                 "calib": {},
                 "curves": {}, "factors": {}}
    prod = T.Corrections()
    W = T.PROSPECT_TILT_WINDOW
    for pt in ("hitter", "pitcher"):
        # ---- MLB: score each as-of year with curves fit >= GAP years away ----
        for a in MLB_AS_OF:
            r = res["mlb"][(pt, a)]
            fit = fit_mlb_curves([res["mlb"][(pt, b)] for b in MLB_AS_OF
                                  if abs(b - a) >= MLB_HOLDOUT_GAP])
            n_obs = _n_observed(r)
            real_all = prorate_short_seasons(r["real_paths"], r["first"])
            ages = r["frame"]["age"].round().to_numpy()
            hz = [("y1", 1), ("next-3", 3)] if n_obs >= 3 else [("y1", 1)]
            if n_obs > 3:
                hz.append((f"{min(n_obs, T.MLB_TILT_WINDOW)}-yr", min(n_obs, T.MLB_TILT_WINDOW)))
            for horizon, n in hz:
                real = real_all[:, :n].sum(1)
                raw = mlb_corrected(r, None, n)
                top = raw >= np.quantile(raw, 0.9)
                for label, f in (("raw", None), ("per-season corrected", fit)):
                    pred = raw if f is None else mlb_corrected(r, f, n)
                    cohorts = [("all", slice(None)), ("top 10% projected (raw)", top)]
                    cohorts += [(f"age {lo}-{hi}", (ages >= lo) & (ages <= hi))
                                for lo, hi in T.MLB_AGE_BUCKETS]
                    for cohort, m in cohorts:
                        if isinstance(m, slice) or m.sum() >= 10:
                            out["mlb"].append({"type": pt, "as_of": a, "horizon": horizon,
                                               "version": label, "cohort": cohort,
                                               **_metrics(pred[m], real[m])})
        prod.mlb[pt] = fit_mlb_curves([res["mlb"][(pt, b)] for b in MLB_AS_OF])
        # Chance of playing: score each year with curves fit >= GAP years away.
        for a in MLB_AS_OF:
            r = res["mlb"][(pt, a)]
            fit = fit_mlb_p_active_curves([res["mlb"][(pt, b)] for b in MLB_AS_OF
                                           if abs(b - a) >= MLB_HOLDOUT_GAP])
            ct = T.Corrections(mlb_p_active={"_": fit})
            for k in (1, 3, 5):
                if k > _n_observed(r):
                    continue
                raw = r["played_paths"][:, k - 1]
                cal = np.array([ct.mlb_p_active_targets(r["played_paths"][i, :k], ag, "_")[-1]
                                for i, ag in enumerate(r["frame"]["age"])])
                out.setdefault("p_active", []).append({
                    "type": pt, "as_of": a, "season": f"+{k}", "n": len(raw),
                    "projected raw": float(raw.mean()), "projected calibrated": float(cal.mean()),
                    "realized": float(r["real_played"][:, k - 1].mean())})
        prod.mlb_p_active[pt] = fit_mlb_p_active_curves([res["mlb"][(pt, b)] for b in MLB_AS_OF])
        out["factors"][pt] = {"production": prod.mlb[pt]}
        gray_curves = {a: fit_mlb_curves([res["mlb"][(pt, b)] for b in MLB_AS_OF
                                          if abs(b - a) >= MLB_HOLDOUT_GAP])
                       for a in PROSPECT_AS_OF}

        # ---- Prospect: score each year with the level stack fit on the others ----
        P = {a: res["prospect"][(pt, a)] for a in PROSPECT_AS_OF}
        loco = {a: fit_prospect_stack([P[b] for b in PROSPECT_AS_OF if b != a])
                for a in PROSPECT_AS_OF}
        for a, r in P.items():
            real_all = prorate_short_seasons(r["real_paths"], r["first"])
            for horizon, n, col in (("next-3", 3, 0), (f"{W}-yr", W, 1)):
                real = real_all[:, :n].sum(1)
                for label, c in (("raw comps", None), ("stacked (fit on other years)", loco[a])):
                    pred = prospect_corrected(r, c, col)
                    top = pred >= np.quantile(pred, 0.95)
                    for cohort, m in (("all holdout", slice(None)), ("top 5% projected", top)):
                        out["scale"].append({"type": pt, "as_of": a, "horizon": horizon,
                                             "version": label, "cohort": cohort,
                                             **_metrics(pred[m], real[m])})
                    if horizon == f"{W}-yr":
                        out["calib"][(pt, a, label)] = _calib_table(pred, real)
        prod.prospect[pt] = fit_prospect_stack(list(P.values()))
        out["curves"][pt] = {"loco": loco, "production": prod.prospect[pt]}

        # ---- Chance of a 2+ WAR career: raw draw share, isotonic-calibrated ----
        from sklearn.metrics import roc_auc_score
        pw = {a: prospect_p_war2(P[a], loco[a]) for a in PROSPECT_AS_OF}
        p2rows = []
        for a, (p, y) in pw.items():
            oth = [b for b in PROSPECT_AS_OF if b != a]
            cv = _fit_curve(np.concatenate([pw[b][0] for b in oth]),
                            np.concatenate([pw[b][1] for b in oth]).astype(float), P_CAL_QUANTILES)
            cal = np.array([T.Corrections(p_war2={"_": cv}).calibrate_p_war2(v, "_") for v in p])
            for label, q in (("raw", p), ("calibrated (fit on other years)", cal)):
                p2rows.append({"type": pt, "as_of": a, "version": label, "n": len(y),
                               "auc": float(roc_auc_score(y, q)) if 0 < y.sum() < len(y) else float("nan"),
                               "brier": float(((q - y) ** 2).mean()),
                               "mean_pred": float(q.mean()), "rate": float(y.mean())})
        out.setdefault("p_war2", []).extend(p2rows)
        prod.p_war2[pt] = _fit_curve(np.concatenate([v[0] for v in pw.values()]),
                                     np.concatenate([v[1] for v in pw.values()]).astype(float),
                                     P_CAL_QUANTILES)

        # ---- Gray-zone ramp ----
        # Each year's sources use corrections fit without that year's
        # outcomes (prospect: the other years' stack; MLB: years >= GAP
        # away). The ramp is selected on all years pooled.
        grays = {a: _gray_frame(P[a], loco[a], gray_curves[a]) for a in PROSPECT_AS_OF}
        grays = {a: g for a, g in grays.items() if len(g)}
        if grays:
            sw = {a: ramp_sweep(g, pt) for a, g in grays.items()}
            sw_all = ramp_sweep(pd.concat(grays.values(), ignore_index=True), pt)
            grid = sw_all[sw_all["lo"].notna()]
            best = grid.loc[grid["rmse"].idxmin()]
            out["sweep_best_ramp"][pt] = (float(best["lo"]), float(best["hi"]))
            out["chosen_ramp"][pt] = RAMP_OVERRIDE.get(pt, out["sweep_best_ramp"][pt])
            out["ramps"][pt] = {"pooled": sw_all, "by_year": sw,
                                "n": {a: len(g) for a, g in grays.items()}}
    out["corrections"] = prod
    out["validation"] = methodology_entries(out)
    out["corrections_json"] = {**prod.to_json(),
                               "ramp": {k: list(v) for k, v in out["chosen_ramp"].items()},
                               "validation": out["validation"]}
    return out


def methodology_entries(out: dict) -> list[dict]:
    """Rows for ``/meta.validation`` (Methodology page). Check-year numbers."""
    ent = []
    sc = pd.DataFrame(out["scale"])
    mo = pd.DataFrame(out["mlb"])
    W = T.PROSPECT_TILT_WINDOW
    for pt in ("hitter", "pitcher"):
        r = out["ramps"].get(pt)
        yrs = "/".join(str(a) for a in PROSPECT_AS_OF)
        if r:
            lo, hi = out["chosen_ramp"][pt]
            lab = f"{int(lo)}-{int(hi)}"
            unit = "PA" if pt == "hitter" else "IP"
            pool = r["pooled"].set_index("ramp")
            ent.append({
                "label": f"Next-3 fWAR RMSE, early-career {pt}s, blend (as-of {yrs})",
                "value": round(float(pool.loc[lab, "rmse"]), 2),
                "note": (f"n={sum(r['n'].values())}; prospect-only "
                         f"{pool.loc['prospect only', 'rmse']:.2f}, MLB-only "
                         f"{pool.loc['MLB only', 'rmse']:.2f}; MLB weight ramps {lab} career {unit}"
                         + (" (set by judgment: ramps ending 50-300 PA tie within noise)"
                            if pt in RAMP_OVERRIDE else ""))})
        s = sc[(sc["type"] == pt) & (sc["horizon"] == f"{W}-yr")]
        if len(s):
            def pooled(version, cohort):
                x = s[(s["version"] == version) & (s["cohort"] == cohort)]
                w = x["n"] / x["n"].sum()
                return {k: float((x[k] * w).sum()) for k in ("rmse", "bias", "rho", "mean_pred",
                                                              "mean_real")} | {"n": int(x["n"].sum())}
            cor, raw = pooled("stacked (fit on other years)", "all holdout"), pooled("raw comps", "all holdout")
            top = pooled("stacked (fit on other years)", "top 5% projected")
            ent.append({
                "label": f"Prospect {pt} {W}-yr fWAR RMSE, stats-only comps + WAR model "
                         f"(as-of {yrs}, each year held out)",
                "value": round(cor["rmse"], 2),
                "note": (f"n={cor['n']}; bias {cor['bias']:+.3f}, Spearman {cor['rho']:.3f}; raw comps "
                         f"RMSE {raw['rmse']:.2f}. Top 5% projected: {top['mean_pred']:.2f} projected vs "
                         f"{top['mean_real']:.2f} realized. No tiers, no scouting grades")})
        p2 = pd.DataFrame(out.get("p_war2", []))
        p2 = p2[(p2["type"] == pt) & (p2["version"] != "raw")] if len(p2) else p2
        if len(p2):
            ent.append({
                "label": f"Prospect {pt}s: chance of a {T.P_WAR2_THRESHOLD:g}+ WAR career, AUC "
                         f"(as-of {'/'.join(str(a) for a in PROSPECT_AS_OF)}, each year held out)",
                "value": round(float(p2["auc"].mean()), 3),
                "note": (f"Brier {p2['brier'].mean():.4f}; mean predicted {p2['mean_pred'].mean():.3f} "
                         f"vs realized {p2['rate'].mean():.3f}. Read off the simulated careers "
                         "(share reaching the bar), then isotonic-calibrated; outcomes over each "
                         "cohort's observed window (7-14 seasons)")})
        m = mo[(mo["type"] == pt) & (mo["as_of"] == MLB_CHECK_YEAR) & (mo["cohort"] == "all")]
        if len(m):
            win = m[m["horizon"].str.endswith("-yr") & (m["horizon"] != "next-3")]
            n3 = m[m["horizon"] == "next-3"]
            raw, cor = (win[win["version"] == "raw"].iloc[0],
                        win[win["version"] != "raw"].iloc[0])
            r3, c3 = n3[n3["version"] == "raw"].iloc[0], n3[n3["version"] != "raw"].iloc[0]
            ent.append({
                "label": f"MLB {pt} {raw['horizon']} fWAR bias, per-season corrected "
                         f"(as-of {MLB_CHECK_YEAR})",
                "value": round(float(cor["bias"]), 2),
                "note": (f"n={cor['n']}; uncorrected {raw['bias']:+.2f}; RMSE {cor['rmse']:.2f} "
                         f"(raw {raw['rmse']:.2f}). Next-3 bias {c3['bias']:+.2f} (raw "
                         f"{r3['bias']:+.2f}). Curves fit on as-of years ≥{MLB_HOLDOUT_GAP} "
                         "seasons away; 2020 prorated to 162 games")})
    return ent


def _md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("—" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append("—" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(summary: dict, out_path: Path) -> None:
    W = T.PROSPECT_TILT_WINDOW
    parts = [
        "# Trajectory layer: walk-forward scale + blend validation", "",
        f"Generated by `diamond validate-trajectory`. Outcomes are realized fWAR through "
        f"{LAST_YEAR}, with 60-game 2020 prorated to 162 games (projections assume full "
        f"seasons). Prospect cohorts: honest holdout (drafts A-{HOLDOUT_LOOKBACK - 1}…A, "
        f"production stage picker; stats-only comp model + WAR regressor fit on the temporal "
        f"pool), as-of {', '.join(map(str, PROSPECT_AS_OF))}, each scored with the level "
        f"stack fit on the other years. MLB cohorts: "
        f"the Phase 1 eval cohort (≥50 PA / ≥20 IP in A), as-of {', '.join(map(str, MLB_AS_OF))}; "
        f"each year is scored with curves fit on the years ≥{MLB_HOLDOUT_GAP} seasons away. "
        "Production corrections are refit on all cohorts pooled.", "",
        "## MLB model: per-season calibration curves by age at anchor and forward season "
        "(production, pooled)", ""]
    rows = []
    for pt, f in summary["factors"].items():
        for (lo, hi), bucket in zip(T.MLB_AGE_BUCKETS, f["production"]):
            for (k0, k1), c in zip(T.MLB_OFFSET_GROUPS, bucket):
                for x, ry, y, n in zip(c["x"], c["raw_y"], c["y"], c["n"]):
                    rows.append({"type": pt, "age": f"{lo}-{hi}", "season": f"+{k0}-{k1}",
                                 "projected": x, "realized (bin)": ry, "isotonic": y, "n": n})
    parts += [_md(pd.DataFrame(rows), "{:.2f}"), "",
              "## MLB model: bias before/after (each as-of year, curves fit ≥"
              f"{MLB_HOLDOUT_GAP} seasons away)", "",
              _md(pd.DataFrame(summary["mlb"])), "",
              f"## Prospect paths: scale vs realized (tilt targets the stacked {W}-yr level)", "",
              _md(pd.DataFrame(summary["scale"])), "",
              f"## Prospect level stack ({W}-yr)", ""]
    for pt, c in summary["curves"].items():
        rows = [{"fit": f"without {a}", **v} for a, v in c["loco"].items()]
        rows.append({"fit": "production (all years)", **c["production"]})
        parts += [f"**{pt}** (realized {W}-yr = intercept + comp × comps' {W}-yr mean "
                  "+ gbm × WAR-regressor career prediction)", "", _md(pd.DataFrame(rows)), ""]
    if summary.get("p_active"):
        pa = pd.DataFrame(summary["p_active"])
        parts += ["## MLB chance of playing (share of draws with an MLB line), each year with "
                  f"curves fit >= {MLB_HOLDOUT_GAP} seasons away", "",
                  _md(pa.groupby(["type", "season"])[["projected raw", "projected calibrated",
                                                     "realized"]].mean().reset_index()), ""]
    if summary.get("p_war2"):
        parts += [f"## Prospects: chance of a {T.P_WAR2_THRESHOLD:g}+ WAR career "
                  "(window = each cohort's observed seasons)", "",
                  _md(pd.DataFrame(summary["p_war2"])), ""]
    parts += [f"## Prospect {W}-yr calibration by projected bucket", ""]
    for (pt, a, label), df in summary["calib"].items():
        parts += [f"**{pt} / as-of {a} / {label}**", "", _md(df), ""]
    parts += ["## Gray-zone ramp (next-3 fWAR, corrected sources)", ""]
    for pt, r in summary["ramps"].items():
        override = (f"; set by RAMP_OVERRIDE, sweep best {summary['sweep_best_ramp'][pt]}"
                    if pt in RAMP_OVERRIDE else "")
        parts += [f"### {pt}: chosen ramp {summary['chosen_ramp'][pt]}{override} "
                  f"(selected on all years pooled; n by as-of {r['n']})", ""]
        for k, df in [("pooled", r["pooled"])] + [(f"as-of {a}", d) for a, d in r["by_year"].items()]:
            df = df.drop(columns=["lo", "hi"])
            ends = df[df["ramp"].isin(["prospect only", "MLB only"])]
            chosen = df[df["ramp"] == "{:g}-{:g}".format(*summary["chosen_ramp"][pt])]
            best = df[~df["ramp"].isin(["prospect only", "MLB only"])].sort_values("rmse").head(5)
            parts += [f"**{k}**", "", _md(pd.concat([ends, chosen, best]).drop_duplicates("ramp")), ""]
    parts += ["## Methodology entries", "", _md(pd.DataFrame(summary["validation"])), ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts))
