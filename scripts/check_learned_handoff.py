"""Learned prospect<->MLB handoff check (tested and rejected 2026-11-13).

Fits the MLB-model weight as a logistic function of MLB volume, age vs
level, P(MLBer) and age, on holdout prospects who already had MLB time,
and scores it leave-one-cohort-out (as-of 2012/2014/2016/2019) against
the production ramp. Results are in CLAUDE.md under "Gray-zone ramp".

    PYTHONPATH=src .venv/bin/python scripts/check_learned_handoff.py CACHE_DIR

CACHE_DIR/vcache holds the ``validate_trajectory`` cohort pickles
(``prospect_<type>_<year>.pkl``, ``mlb_<type>_<year>.pkl``); missing ones
are built (~5 min each). As-of prospect features go to CACHE_DIR/feats.pkl.
"""
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from diamond_projections import trajectory as T
from diamond_projections.mlb_features import load_fg_tables, load_side_tables
from diamond_projections.validate import _build_frozen_features
from diamond_projections.validate_trajectory import (
    LAST_YEAR, _metrics, _pid_to_mlbam, fit_mlb_curves, fit_prospect_curve,
    mlb_offset_eval, prorate_short_seasons, prospect_corrected, prospect_holdout_eval)

D = sys.argv[1]
YEARS = (2012, 2014, 2016, 2019)
MLB_YEARS = (2012, 2016)
FEAT_COLS = ["player_id", "dev_stage", "age_vs_level"]
RAMP = {"hitter": 25.0, "pitcher": 20.0}   # production ramp hi (lo = 0)
SHORT = {"hitter": 150, "pitcher": 40}     # "short call-up" volume cut


def ensure_cache():
    vc = Path(D) / "vcache"
    vc.mkdir(parents=True, exist_ok=True)
    jobs = [("mlb", pt, a) for pt in ("hitter", "pitcher") for a in MLB_YEARS] + \
           [("prospect", pt, a) for pt in ("hitter", "pitcher") for a in YEARS]
    if any(not (vc / f"{k}_{pt}_{a}.pkl").exists() for k, pt, a in jobs):
        bat, pit = load_fg_tables()
        side = load_side_tables()
        pid_map = _pid_to_mlbam()
        hist_full = T.FGHistory(bat, pit, LAST_YEAR)
        for k, pt, a in jobs:
            cp = vc / f"{k}_{pt}_{a}.pkl"
            if cp.exists():
                continue
            r = (mlb_offset_eval(pt, a, bat=bat, pit=pit, side=side, hist_full=hist_full)
                 if k == "mlb" else
                 prospect_holdout_eval(pt, a, bat=bat, pit=pit, side=side,
                                       pid_map=pid_map, hist_full=hist_full))
            pickle.dump(r, open(cp, "wb"))
    fp = Path(D) / "feats.pkl"
    if not fp.exists():
        out = {(pt, a): _build_frozen_features(pt, as_of_year=a)[FEAT_COLS]
               for a in YEARS for pt in ("hitter", "pitcher")}
        pickle.dump(out, open(fp, "wb"))
    return pickle.load(open(fp, "rb"))


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
feats = ensure_cache()


def load(k, pt, a):
    r = pickle.load(open(f"{D}/vcache/{k}_{pt}_{a}.pkl", "rb"))
    r["first"] = a + 1
    return r


def tilt(S, age, mf):
    v = S[:, :T.MLB_TILT_WINDOW].sum(1)
    c = mf[T.age_bucket_index(age)]
    w = T.tilt_weights(v, T.calibration_curve(c["x"], c["y"], float(v.mean())))
    return (w * S[:, :3].sum(1)).sum(), (w * S[:, :7].sum(1)).sum()


def gray(pt):
    pros = {a: load("prospect", pt, a) for a in YEARS}
    mlb = {a: load("mlb", pt, a) for a in MLB_YEARS}
    rows = []
    for a in YEARS:
        r = pros[a]
        curve = fit_prospect_curve([pros[b] for b in YEARS if b != a])
        mf = fit_mlb_curves([mlb[b] for b in mlb if b != a])
        fr = r["frame"]
        g = fr[fr["m_next3"].notna()].copy()
        idx = g["_i"].to_numpy()
        p3 = prospect_corrected({"draws": r["draws"][idx]}, curve, 0)
        p7 = prospect_corrected({"draws": r["draws"][idx]}, curve, 1)
        mm = np.array([tilt(r["gray"][pid].astype(float), age, mf)
                       for pid, age in zip(g.player_id, g.m_age)])
        real = prorate_short_seasons(r["real_paths"][idx], r["first"])
        g = g.assign(p3=p3, p7=p7, m3=mm[:, 0], m7=mm[:, 1],
                     r3=real[:, :3].sum(1), r7=real[:, :7].sum(1), cohort=a)
        f = feats[(pt, a)].drop_duplicates(["player_id", "dev_stage"])
        rows.append(g.merge(f, on=["player_id", "dev_stage"], how="left"))
    return pd.concat(rows, ignore_index=True)


def design(g, spec):
    cols = [np.ones(len(g))]
    if "vol" in spec:
        cols.append(np.log1p(g.mlb_vol.to_numpy()))
    if "avl" in spec:
        cols.append(g.age_vs_level.fillna(0).to_numpy())
    if "pm" in spec:
        p = g.p_mlber.clip(1e-3, 1 - 1e-3).to_numpy()
        cols.append(np.log(p / (1 - p)))
    if "age" in spec:
        cols.append(g.m_age.to_numpy() - 23)
    return np.column_stack(cols)


def wfit(g, spec, target):
    X = design(g, spec)
    p, m, y = g[f"p{target}"].to_numpy(), g[f"m{target}"].to_numpy(), g[f"r{target}"].to_numpy()

    def loss(b):
        w = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        return ((w * m + (1 - w) * p - y) ** 2).mean() + 1e-3 * (b[1:] ** 2).sum()
    b0 = np.zeros(X.shape[1])
    b0[0] = 2.0
    return minimize(loss, b0, method="BFGS").x


def weight(g, spec, b):
    return 1 / (1 + np.exp(-np.clip(design(g, spec) @ b, -30, 30)))


SPECS = {"const": (), "vol": ("vol",), "vol+avl": ("vol", "avl"),
         "vol+avl+pm": ("vol", "avl", "pm"), "vol+avl+pm+age": ("vol", "avl", "pm", "age")}

for pt in ("hitter", "pitcher"):
    g = gray(pt)
    print(f"\n===== {pt}: n={len(g)} by cohort {g.cohort.value_counts().sort_index().to_dict()}")
    print("age_vs_level missing:", g.age_vs_level.isna().mean().round(3))
    ramp_w = np.clip(g.mlb_vol / RAMP[pt], 0, 1).to_numpy()
    preds = {"prospect": (np.zeros(len(g))), "MLB": np.ones(len(g)), "ramp": ramp_w}
    for target in ("7", "3"):
        for name, spec in SPECS.items():
            w = np.empty(len(g))
            for a in YEARS:
                tr, te = g.cohort != a, g.cohort == a
                w[te.to_numpy()] = weight(g[te], spec, wfit(g[tr], spec, target))
            preds[f"{name} (fit {target})"] = w
    short = (g.mlb_vol < SHORT[pt]) & (g.p_mlber >= 0.5)
    out = []
    for name, w in preds.items():
        for h in ("3", "7"):
            P = w * g[f"m{h}"] + (1 - w) * g[f"p{h}"]
            row = {"weights": name, "h": h, "mean_w": w.mean().round(2)}
            for a in YEARS:
                c = (g.cohort == a).to_numpy()
                row[f"rmse{a}"] = _metrics(P[c].to_numpy(), g[f"r{h}"][c].to_numpy())["rmse"]
            mt = _metrics(P.to_numpy(), g[f"r{h}"].to_numpy())
            ms = _metrics(P[short].to_numpy(), g[f"r{h}"][short].to_numpy())
            row.update(rmse=mt["rmse"], rho=mt["rho"], bias=mt["bias"],
                       short_rmse=ms["rmse"], short_rho=ms["rho"], short_n=int(short.sum()))
            out.append(row)
    df = pd.DataFrame(out)
    for h in ("7", "3"):
        print(f"\n-- {h}-yr outcome (leave-one-cohort-out) --")
        print(df[df.h == h].drop(columns="h").round(3).to_string(index=False))
    for name, spec in SPECS.items():
        print(name, "fit-all coefs 7yr:", np.round(wfit(g, spec, "7"), 3))
    s = g[(g.mlb_vol < SHORT[pt]) & (g.age_vs_level <= -1.5) & (g.p_mlber >= 0.5)]
    print(f"\n-- young-for-level, P(MLBer)>=0.5, short call-up: n={len(s)}, 7-yr --")
    for share in (0, 0.25, 0.5, 1):
        P = share * s.p7 + (1 - share) * s.m7
        mt = _metrics(P.to_numpy(), s.r7.to_numpy())
        print(f"prospect share {share:.2f}: rmse {mt['rmse']:.2f} bias {mt['bias']:+.2f} rho {mt['rho']:.2f}")
