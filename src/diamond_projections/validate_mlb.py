"""Walk-forward validation for the MLB comp model, against a Marcel baseline.

For each ``as_of_year`` A:

* **Fit pool** — ``build_mlb_pool(type, data_through=A)``, anchors ≤ A-1.
  Targets past A are censored, exactly as they would be in production.
* **Eval cohort** — every player with a qualifying MLB season in A
  (≥50 PA / ≥20 IP). Features come from a pool built with
  ``data_through=A`` (so even player-type classification can't see the
  future); actual outcomes come from a pool built through the last
  complete season and are joined on ``(fg_id, anchor_year)``.

Metrics: next-3-yr fWAR RMSE / MAE / Spearman, rest-of-career Spearman on
the cohort whose rest-of-career is fully observed (retired, or 20 years
elapsed), and p10–p90 interval coverage — overall and by age bucket and
position group.

Baseline — "Marcel-WAR": Tango's Marcel applied directly to fWAR.
5/4/3 (hitters) or 3/2/1 (pitchers) weighted WAR rate, regressed toward
the fit-pool mean rate with 1200 PA / 134 IP of ballast, playing time
0.5·y0 + 0.1·y-1 + 200 PA (60 IP SP / 25 IP RP), and an aging curve
estimated from the fit pool by the delta method (so aging is learned, not
hard-coded). For rest-of-career we extend the same rate path to every
forward year and multiply by the fit pool's empirical P(still in MLB at
offset k | age bucket) — Marcel has no career mode, so this extension is
ours and is labelled as such.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diamond_projections.config import DATA_DIR
from diamond_projections.mlb_features import (
    HORIZON,
    PLAYED_COLS,
    build_mlb_pool,
    load_fg_tables,
    load_side_tables,
)
from diamond_projections.mlb_model import MLBCompModel, project_frame

logger = logging.getLogger(__name__)

DEFAULT_AS_OF = (2012, 2016, 2019, 2022)
AGE_BUCKETS = [(0, 25, "≤25"), (26, 29, "26-29"), (30, 33, "30-33"), (34, 99, "34+")]


# ---------------------------------------------------------------------------
# Marcel-WAR baseline
# ---------------------------------------------------------------------------

class MarcelWAR:
    def __init__(self, player_type: str):
        self.player_type = player_type
        hitter = player_type == "hitter"
        self.wts = (5, 4, 3) if hitter else (3, 2, 1)
        self.ballast = 1200.0 if hitter else 134.0
        self.unit = 600.0 if hitter else 180.0

    def fit(self, pool: pd.DataFrame) -> "MarcelWAR":
        vol = pool["raw_vol_0"].to_numpy()
        war = pool["raw_war_0"].to_numpy()
        self.mean_rate = float(war.sum() / max(vol.sum(), 1.0))
        # Delta-method aging on consecutive seasons (y0 -> y1) with a
        # volume floor, harmonic-mean volume weights.
        floor = 200.0 if self.player_type == "hitter" else 50.0
        nxt = pool.assign(_k=pool["anchor_year"] + 1)
        nxt = nxt.merge(
            pool[["fg_id", "anchor_year", "raw_vol_0", "raw_war_0"]].rename(
                columns={"anchor_year": "_k", "raw_vol_0": "v1", "raw_war_0": "w1"}),
            on=["fg_id", "_k"])
        nxt = nxt[(nxt["raw_vol_0"] >= floor) & (nxt["v1"] >= floor)]
        r0 = nxt["raw_war_0"] / nxt["raw_vol_0"] * self.unit
        r1 = nxt["w1"] / nxt["v1"] * self.unit
        hw = 2 / (1 / nxt["raw_vol_0"] + 1 / nxt["v1"])
        age = nxt["age"].round().clip(20, 40)
        d = pd.DataFrame({"age": age, "d": r1 - r0, "w": hw})
        g = d.groupby("age").apply(lambda x: np.average(x["d"], weights=x["w"]),
                                   include_groups=False)
        ages = np.arange(18, 46)
        curve = pd.Series(g).reindex(ages).interpolate(limit_direction="both")
        # 3-pt smoothing; per-600 PA (or 180 IP) delta from age a to a+1
        self.aging = curve.rolling(3, center=True, min_periods=1).mean().to_dict()
        # Survival: P(played at offset k | age bucket), from observed rows
        self.survival = {}
        P = pool[PLAYED_COLS].to_numpy(dtype=float)
        for lo, hi, lab in AGE_BUCKETS:
            m = pool["age"].between(lo, hi).to_numpy()
            sub = P[m]
            with np.errstate(invalid="ignore"):
                self.survival[lab] = np.nan_to_num(np.nanmean(sub, axis=0), nan=0.0)
        return self

    def _bucket(self, age: float) -> str:
        for lo, hi, lab in AGE_BUCKETS:
            if lo <= round(age) <= hi:
                return lab
        return AGE_BUCKETS[-1][2]

    def project_row(self, r: pd.Series) -> np.ndarray:
        v = [r[f"raw_vol_{i}"] for i in range(3)]
        w = [r[f"raw_war_{i}"] for i in range(3)]
        num = sum(wt * x for wt, x in zip(self.wts, w)) + self.ballast * self.mean_rate
        den = sum(wt * x for wt, x in zip(self.wts, v)) + self.ballast
        rate = num / den * self.unit          # WAR per 600 PA / 180 IP
        if self.player_type == "hitter":
            pt = 0.5 * v[0] + 0.1 * v[1] + 200.0
        else:
            sp = (r.get("sp_fraction") or 0) >= 0.5
            pt = 0.5 * v[0] + 0.1 * v[1] + (60.0 if sp else 25.0)
        age = float(r["age"])
        out = np.zeros(HORIZON)
        surv = self.survival[self._bucket(age)]
        s1 = max(surv[0], 1e-6)
        for k in range(HORIZON):
            a = int(round(age)) + k
            rate += self.aging.get(min(max(a, 18), 45), 0.0)
            war = rate * pt / self.unit
            # Next-3 uses straight Marcel playing time; beyond year 3 the
            # rate path is weighted by empirical survival (our extension).
            out[k] = war if k < 3 else war * surv[k] / s1
        return out

    def project_frame(self, rows: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
        recs = []
        for _, r in rows.iterrows():
            p = self.project_row(r)
            pw = p[:window] if window else p
            recs.append({"fg_id": r["fg_id"], "anchor_year": r["anchor_year"],
                         "marcel_window": float(pw[:3].sum() + pw[3:].clip(min=0).sum()),
                         "marcel_next3": float(p[:3].sum()),
                         # beyond year 3, negative-WAR seasons don't get
                         # played; clip so aging past ~35 doesn't subtract.
                         "marcel_roc": float(p[:3].sum() + p[3:].clip(min=0).sum())})
        return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def age_bucket(age: float) -> str:
    for lo, hi, lab in AGE_BUCKETS:
        if lo <= round(age) <= hi:
            return lab
    return AGE_BUCKETS[-1][2]


def _metrics(df: pd.DataFrame) -> dict:
    out = {"n": len(df)}
    n3 = df.dropna(subset=["next3_war"])
    out["n_next3"] = len(n3)
    if len(n3) >= 10:
        for name, col in (("comp", "next3_mean"), ("marcel", "marcel_next3")):
            e = n3[col] - n3["next3_war"]
            out[f"{name}_next3_rmse"] = float(np.sqrt((e ** 2).mean()))
            out[f"{name}_next3_mae"] = float(e.abs().mean())
            out[f"{name}_next3_rho"] = float(spearmanr(n3[col], n3["next3_war"]).statistic)
        out["comp_next3_cov80"] = float(((n3["next3_war"] >= n3["next3_p10"])
                                         & (n3["next3_war"] <= n3["next3_p90"])).mean())
    win = df.dropna(subset=["window_war"]) if "window_war" in df else df.iloc[:0]
    out["n_win"] = len(win)
    if len(win) >= 10:
        for name, col in (("comp", "window_mean"), ("marcel", "marcel_window")):
            e = win[col] - win["window_war"]
            out[f"{name}_win_rho"] = float(spearmanr(win[col], win["window_war"]).statistic)
            out[f"{name}_win_rmse"] = float(np.sqrt((e ** 2).mean()))
            out[f"{name}_win_bias"] = float(e.mean())
        out["comp_win_cov80"] = float(((win["window_war"] >= win["window_p10"])
                                       & (win["window_war"] <= win["window_p90"])).mean())
    roc = df.dropna(subset=["roc_war"])
    out["n_roc"] = len(roc)
    if len(roc) >= 10:
        for name, col in (("comp", "roc_mean"), ("marcel", "marcel_roc")):
            out[f"{name}_roc_rho"] = float(spearmanr(roc[col], roc["roc_war"]).statistic)
            e = roc[col] - roc["roc_war"]
            out[f"{name}_roc_rmse"] = float(np.sqrt((e ** 2).mean()))
        out["comp_roc_p50_rho"] = float(spearmanr(roc["roc_p50"], roc["roc_war"]).statistic)
        out["comp_roc_cov80"] = float(((roc["roc_war"] >= roc["roc_p10"])
                                       & (roc["roc_war"] <= roc["roc_p90"])).mean())
    return out


def evaluate_as_of(player_type: str, as_of_year: int, *, last_year: int,
                   bat=None, pit=None, side=None, n_comps: int = 100,
                   n_samples: int = 1000, model_kw: dict | None = None) -> pd.DataFrame:
    """Return the per-player eval frame (features, projections, actuals)."""
    if bat is None or pit is None:
        bat, pit = load_fg_tables()
    if side is None:
        side = load_side_tables()
    fit_pool = build_mlb_pool(player_type, as_of_year, bat=bat, pit=pit, side=side,
                              anchor_years=(1995, as_of_year - 1))
    q = build_mlb_pool(player_type, as_of_year, bat=bat, pit=pit, side=side,
                       anchor_years=(as_of_year, as_of_year))
    truth = build_mlb_pool(player_type, last_year, bat=bat, pit=pit, side=side,
                           anchor_years=(as_of_year, as_of_year))
    window = min(last_year - as_of_year, HORIZON)
    truth["window_war"] = truth[[f"war_y{k}" for k in range(1, window + 1)]].sum(
        axis=1, min_count=window)
    truth = truth[["fg_id", "anchor_year", "next3_war", "roc_war", "window_war"]]
    q = q.drop(columns=["next3_war", "roc_war"]).merge(truth, on=["fg_id", "anchor_year"],
                                                       how="inner")
    model = MLBCompModel(player_type, **(model_kw or {})).fit(fit_pool)
    marcel = MarcelWAR(player_type).fit(fit_pool)
    proj = project_frame(model, q, window=window, n_comps=n_comps, n_samples=n_samples)
    out = q.merge(proj, on=["fg_id", "anchor_year"]).merge(
        marcel.project_frame(q, window=window), on=["fg_id", "anchor_year"])
    out["window_years"] = window
    out["age_bucket"] = out["age"].map(age_bucket)
    out["as_of_year"] = as_of_year
    return out


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    rows = [{"stratum": "ALL", **_metrics(ev)}]
    for lab in [b[2] for b in AGE_BUCKETS]:
        rows.append({"stratum": f"age {lab}", **_metrics(ev[ev["age_bucket"] == lab])})
    for pg in sorted(ev["position_group"].dropna().unique()):
        rows.append({"stratum": f"pos {pg}", **_metrics(ev[ev["position_group"] == pg])})
    return pd.DataFrame(rows)


def run_walk_forward(as_of_years=DEFAULT_AS_OF, *, last_year: int | None = None,
                     out_path: Path | None = None, **kw) -> dict:
    bat, pit = load_fg_tables()
    side = load_side_tables()
    last_year = last_year or int(bat["year"].max())
    evals = {}
    for pt in ("hitter", "pitcher"):
        frames = []
        for a in as_of_years:
            logger.info("walk-forward %s as_of=%d", pt, a)
            frames.append(evaluate_as_of(pt, a, last_year=last_year, bat=bat,
                                         pit=pit, side=side, **kw))
        evals[pt] = pd.concat(frames, ignore_index=True)
    if out_path is not None:
        write_report(evals, as_of_years, last_year, out_path)
    return evals


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_COLS = [
    ("n_next3", "n (3y)", "{:.0f}"),
    ("comp_next3_rmse", "comp RMSE", "{:.2f}"),
    ("marcel_next3_rmse", "Marcel RMSE", "{:.2f}"),
    ("comp_next3_mae", "comp MAE", "{:.2f}"),
    ("marcel_next3_mae", "Marcel MAE", "{:.2f}"),
    ("comp_next3_rho", "comp ρ", "{:.3f}"),
    ("marcel_next3_rho", "Marcel ρ", "{:.3f}"),
    ("comp_next3_cov80", "p10–p90 cov", "{:.2f}"),
]
_WIN_COLS = [
    ("n_win", "n", "{:.0f}"),
    ("comp_win_rho", "comp ρ", "{:.3f}"),
    ("marcel_win_rho", "Marcel-ext ρ", "{:.3f}"),
    ("comp_win_rmse", "comp RMSE", "{:.2f}"),
    ("marcel_win_rmse", "Marcel-ext RMSE", "{:.2f}"),
    ("comp_win_bias", "comp bias", "{:+.2f}"),
    ("marcel_win_bias", "Marcel-ext bias", "{:+.2f}"),
    ("comp_win_cov80", "p10–p90 cov", "{:.2f}"),
]
_ROC_COLS = [
    ("n_roc", "n (RoC)", "{:.0f}"),
    ("comp_roc_rho", "comp ρ (mean)", "{:.3f}"),
    ("comp_roc_p50_rho", "comp ρ (p50)", "{:.3f}"),
    ("marcel_roc_rho", "Marcel-ext ρ", "{:.3f}"),
    ("comp_roc_rmse", "comp RMSE", "{:.2f}"),
    ("marcel_roc_rmse", "Marcel-ext RMSE", "{:.2f}"),
    ("comp_roc_cov80", "p10–p90 cov", "{:.2f}"),
]


def _table(summary: pd.DataFrame, cols) -> str:
    head = "| stratum | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [head, sep]
    for _, r in summary.iterrows():
        cells = []
        for key, _, fmt in cols:
            v = r.get(key)
            cells.append("—" if v is None or pd.isna(v) else fmt.format(v))
        lines.append(f"| {r['stratum']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(evals: dict, as_of_years, last_year: int, out_path: Path) -> None:
    parts = [
        "# MLB comp model — walk-forward validation",
        "",
        f"As-of years: {', '.join(map(str, as_of_years))}. Outcomes observed "
        f"through {last_year}. Eval cohort = every player with ≥50 PA / ≥20 IP "
        "in the as-of season; fit pool = 1995+ debuts, anchors ≤ as_of-1, "
        "targets censored at as_of. Pooled across as-of years unless noted.",
        "",
        "Career-length checks come two ways. (1) **Long-horizon window** — "
        "for the earliest as-of years, every eval player's total fWAR over "
        "all seasons through the last complete one (14 / 10 seasons). Nothing "
        "is censored and nobody is dropped, so this is the honest level + "
        "ranking check for rest-of-career. (2) **Retired-only RoC** — players "
        "whose whole career is known (retired ≥3 seasons or 20 seasons "
        "elapsed). Conditioning on retirement drops exactly the players who "
        "kept producing, so it penalizes any model that projects long careers "
        "and flatters Marcel-ext; kept for completeness only. Marcel-ext is "
        "our survival-weighted extension of Marcel (Marcel has no career "
        "mode).",
        "",
        "Knobs (anchor strength 0.8, k=100) were tuned on as-of 2012 + 2016 "
        "only (`scripts/sweep_mlb_comp.py`, `mlb_comp_sweep.csv`); 2019 and "
        "2022 are untouched holdout — see the per-year tables. 2022's next-3 "
        "window is 2023-2025; 2019's includes the 60-game 2020 season.",
        "",
    ]
    for pt, ev in evals.items():
        parts += [f"## {pt.title()}s", ""]
        parts += ["### Next 3 seasons fWAR (pooled)", "", _table(summarize(ev), _COLS), ""]
        for a, g in ev.groupby("as_of_year"):
            if a not in sorted(ev["as_of_year"].unique())[:2]:
                continue
            parts += [f"### Long-horizon fWAR, as-of {a}: every player, all "
                      f"{int(g['window_years'].iloc[0])} seasons through {last_year} "
                      "(uncensored — primary career-level check)", "",
                      _table(summarize(g), _WIN_COLS), ""]
        parts += ["### Rest of career fWAR (pooled, retired-only cohort — "
                  "selection-biased, secondary)", "",
                  _table(summarize(ev), _ROC_COLS), ""]
        per = []
        for a, g in ev.groupby("as_of_year"):
            per.append({"stratum": f"as_of {a}", **_metrics(g)})
        parts += ["### By as-of year", "", _table(pd.DataFrame(per), _COLS), ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n")
    logger.info("wrote %s", out_path)


DEFAULT_REPORT = DATA_DIR / "validation" / "mlb_walk_forward.md"
