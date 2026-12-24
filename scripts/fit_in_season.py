#!/usr/bin/env python
"""Fit and check the in-season update (``diamond_projections.in_season``).

There is no split-season data in the DB, so each finished MLB season is split
at random: a share of a player's plate appearances (batters faced) becomes
"so far" and the remainder is the outcome, along with his next three seasons.
Then, per horizon,

    outcome - expected = c * n / (n + K) * (observed so far - expected)

with ``expected`` the 5/4/3-weighted previous three seasons regressed to a
mean. Fit on 2008-2017, checked on 2018-2025 (2020 excluded as an anchor).
The random split means within-season trends (injury, velocity loss) are not
captured, and playing time is not modeled.

    PYTHONPATH=src python scripts/fit_in_season.py [--db data/diamond.db]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from diamond_projections import in_season as IS

SHARES = (0.1, 0.25, 0.5, 0.75)
FIT, CHECK = range(2008, 2018), [y for y in range(2018, 2026) if y != 2020]
WAR_HORIZONS = 9
LAST_FULL = 2025          # last finished season in the DB used for outcomes
MIN_SEASON = {"hitter": 50, "pitcher": 20}


def split(d: pd.DataFrame, pt: str, share: float, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random without-replacement split of each season's events."""
    if pt == "hitter":
        cols = ["s1", "d2", "d3", "hr", "bb", "hbp"]
        ev = d.assign(s1=d.h - d.d2 - d.d3 - d.hr)[cols].clip(lower=0).to_numpy(int)
        tot = np.maximum(d.pa.to_numpy(int), ev.sum(1))
    else:
        cols = ["hr", "bb", "k", "hit"]
        ev = d.assign(hit=(d.h - d.hr))[cols].clip(lower=0).to_numpy(int)
        tot = ev.sum(1) + np.maximum(np.round(d.ip * 3 - d.k), 0).to_numpy(int)
    full = np.c_[ev, tot - ev.sum(1)]
    take = np.round(tot * share).astype(int)
    a = np.vstack([rng.multivariate_hypergeometric(r, t) for r, t in zip(full, take)])
    out = []
    for x in (a, full - a):
        f = pd.DataFrame(x, columns=cols + ["rest"])
        if pt == "hitter":
            f["h"] = f.s1 + f.d2 + f.d3 + f.hr
            n, pts = x.sum(1), IS.woba_points(f)
        else:
            n, pts = (f.k + f.rest) / 3.0, IS.fip_points(f)
        out.append(pd.DataFrame({"n": np.asarray(n, float), "pts": np.asarray(pts, float)}))
    return out[0], out[1]


def rows(d: pd.DataFrame, pt: str, params, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lg = d.groupby("year").apply(lambda g: g.pts.sum() / g.n.sum(), include_groups=False)
    hist: dict = {}
    for r in d.itertuples(index=False):
        hist.setdefault(r.mlbam_id, {})[r.year] = (r.n, r.rel)
    anchors = d[d.year.isin([*FIT, *CHECK]) & (d.n >= MIN_SEASON[pt])].reset_index(drop=True)
    exp = np.array([IS.expected_rate(hist[m], y, params) for m, y in zip(anchors.mlbam_id, anchors.year)])
    parts = []
    for sh in SHARES:
        a, b = split(anchors, pt, sh, rng)
        base = pd.DataFrame({"year": anchors.year, "share": sh, "n": a.n, "exp": exp,
                             "obs": a.pts / a.n.where(a.n > 0) - anchors.year.map(lg)})
        parts.append(base.assign(h=0, out=b.pts / b.n.where(b.n > 0) - anchors.year.map(lg), w=b.n))
        for h in (1, 2, 3):
            nx = [hist[m].get(y + h, (0.0, np.nan)) if y + h <= LAST_FULL else (0.0, np.nan)
                  for m, y in zip(anchors.mlbam_id, anchors.year)]
            parts.append(base.assign(h=h, out=[v[1] for v in nx], w=[v[0] for v in nx]))
    r = pd.concat(parts, ignore_index=True)
    return r[(r.w > 0) & r.obs.notna() & r.out.notna() & (r.n > 0)]


def fit_prior(d: pd.DataFrame, pt: str) -> IS.UpdateParams:
    """Mean and regression amount of the expected rate, on full seasons."""
    hist: dict = {}
    for r in d.itertuples(index=False):
        hist.setdefault(r.mlbam_id, {})[r.year] = (r.n, r.rel)
    a = d[d.year.isin(FIT) & (d.n >= MIN_SEASON[pt])]
    num, den = np.zeros(len(a)), np.zeros(len(a))
    for i, (m, y) in enumerate(zip(a.mlbam_id, a.year)):
        for w, k in zip(IS.PRIOR_WEIGHTS, (1, 2, 3)):
            n, rel = hist[m].get(y - k, (0.0, 0.0))
            num[i] += w * n * rel
            den[i] += w * n
    best = None
    for R in np.geomspace(100, 20000, 60):
        s = R / (den + R)                       # out = num/(den+R) + mean * s
        y = a.rel.to_numpy() - num / (den + R)
        w = a.n.to_numpy()
        mean = (w * s * y).sum() / (w * s * s).sum()
        sse = (w * (y - mean * s) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, mean, R)
    return IS.UpdateParams(float(best[1]), float(best[2]), [])


def fit_share(r: pd.DataFrame) -> dict:
    x, y, w, n = (r.obs - r.exp).to_numpy(), (r.out - r.exp).to_numpy(), r.w.to_numpy(), r.n.to_numpy()
    best = None
    for K in np.geomspace(20, 5000, 120):
        z = x * n / (n + K)
        c = float(np.clip((w * z * y).sum() / (w * z * z).sum(), 0.0, 1.0))
        sse = (w * (y - c * z) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c, K)
    return {"c": round(best[1], 4), "K": round(float(best[2]), 1)}


def war_rows(d: pd.DataFrame, pt: str, params, seed=1) -> pd.DataFrame:
    """Predicted WAR shift vs what the player then produced, 0-8 seasons
    ahead, in seasons he played. WAR here is batting runs / FIP runs plus
    replacement level, since the shift only claims to move those."""
    rng = np.random.default_rng(seed)
    lg = d.groupby("year").apply(lambda g: g.pts.sum() / g.n.sum(), include_groups=False)
    hist: dict = {}
    for r in d.itertuples(index=False):
        hist.setdefault(r.mlbam_id, {})[r.year] = (r.n, r.rel)
    a = d[d.year.between(min(FIT), LAST_FULL - 1) & (d.year != 2020)
          & (d.n >= MIN_SEASON[pt])].reset_index(drop=True)
    ss = a.starter_share if "starter_share" in a else pd.Series(1.0, index=a.index)

    def war(n, rel):
        repl = 20 / 600 * n / IS.RUNS_PER_WAR if pt == "hitter" else 0.11 * n / 9
        return IS.war_shift(pt, rel, n) + repl

    out = []
    for sh in (0.1, 0.33, 0.66):
        so_far, rest = split(a, pt, sh, rng)
        for i, (m, y, n, pts) in enumerate(zip(a.mlbam_id, a.year, so_far.n, so_far.pts)):
            if n <= 0:
                continue
            h = hist[m]
            e = IS.expected_rate(h, y, params)
            v = IS.expected_volume(pt, h, y, n, sh, ss[i])
            for k in range(WAR_HORIZONS):
                if k == 0:
                    rn = rest.n[i]
                    got = (rn / (1 - sh), rest.pts[i] / rn - lg[y]) if rn > 0 else None
                else:
                    got = h.get(y + k) if y + k <= LAST_FULL and y + k != 2020 else None
                if got:
                    gap = pts / n - lg[y] - e
                    out.append((y, k, v, e, IS.war_shift(pt, params.share(n, k) * gap, v), war(*got)))
    return pd.DataFrame(out, columns=["year", "k", "v", "e", "shift", "war"])


def slope(g: pd.DataFrame) -> float:
    x = np.c_[np.ones(len(g)), g.v, g.e * g.v, g.e, g["shift"]]
    return float(np.linalg.lstsq(x, g.war, rcond=None)[0][-1])


def fit_war_scale(r: pd.DataFrame) -> list[float]:
    """Non-increasing, at most 1."""
    s = r.groupby("k").apply(slope, include_groups=False)
    iso = IsotonicRegression(increasing=False, y_max=1.0)
    return [round(float(v), 3) for v in iso.fit_transform(s.index, s, sample_weight=r.groupby("k").size())]


def wrmse(e, w) -> float:
    return float(np.sqrt((w * e ** 2).sum() / w.sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="data/diamond.db")
    ap.add_argument("--out", default=str(IS.PARAMS_PATH))
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    out: dict = {"fit_years": [min(FIT), max(FIT)], "check_years": CHECK,
                 "note": "in-season update; see scripts/fit_in_season.py"}
    for pt in ("hitter", "pitcher"):
        d = IS.load_lines(con, pt, IS.FIRST_YEAR, LAST_FULL)
        p = fit_prior(d, pt)
        r = rows(d, pt, p)
        tr, te = r[r.year.isin(FIT)], r[r.year.isin(CHECK)]
        p.horizons = [fit_share(tr[tr.h == h]) for h in range(4)]
        check = []
        print(f"\n{pt}: mean {p.mean:.4f} regress {p.regress:.0f} horizons {p.horizons}")
        for h in range(4):
            for sh in SHARES:
                g = te[(te.h == h) & (te.share == sh)]
                b = np.array([p.share(n, h) for n in g.n])
                upd = g.exp + b * (g.obs - g.exp)
                hi = (g.obs - g.exp) * (1 if pt == "hitter" else -1)
                top = g[hi >= hi.quantile(0.9)].index
                row = {"horizon": h, "share": sh, "n": len(g),
                       "rmse_preseason": round(wrmse(g.out - g.exp, g.w), 5),
                       "rmse_updated": round(wrmse(g.out - upd, g.w), 5),
                       "rmse_so_far_only": round(wrmse(g.out - g.obs, g.w), 5),
                       "bias_updated_hot": round(float(np.average((upd - g.out)[top], weights=g.w[top])), 5),
                       "bias_preseason_hot": round(float(np.average((g.exp - g.out)[top], weights=g.w[top])), 5)}
                check.append(row)
                print("  ", row)
        wr = war_rows(d, pt, p)
        p.war_scale = fit_war_scale(wr[wr.year.isin(FIT)])
        # 1.0 = right size. Later horizons have too few finished seasons to check.
        held = wr[~wr.year.isin(FIT) & (wr.k <= 5)].copy()
        held["shift"] *= [p.scale(k) for k in held.k]
        war_check = {str(k): round(slope(g), 2) for k, g in held.groupby("k")}
        print("   war_scale", p.war_scale, "held-out slope", war_check)
        out[pt] = {"war_scale": p.war_scale, "war_check": war_check, "mean": round(p.mean, 5), "regress": round(p.regress, 1), "horizons": p.horizons,
                   "check": check}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
