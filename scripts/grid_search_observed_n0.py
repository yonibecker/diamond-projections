"""Grid-search the Tier-8 shrinkage hyperparameter ``n0``.

The likelihood model is fit at ``train_until``; we sweep ``n0`` over a
range and record raw vs Tier-8 AUC + Brier on holdout. Output is a
markdown summary written to ``data/validation/observed_outcome_n0.md``.

The "Bayesian-only" subgroup excludes players who hit the hard floor
(P(MLBer)=1.0 by construction). Optimizing ``n0`` on this subgroup
isolates the soft Bayesian update from the trivial floor.

Run via:
    PYTHONPATH=src .venv/bin/python scripts/grid_search_observed_n0.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from diamond_projections.config import DATA_DIR
from diamond_projections.db import Session
from diamond_projections.features import (
    build_hitter_features, build_pitcher_features,
)
from diamond_projections.model import CompModel, predict_prospects
from diamond_projections.observed_outcome import (
    HITTER_STAT_KEYS, PITCHER_STAT_KEYS,
    ObservedOutcomeLikelihood,
    compute_observed_mlb_batting, compute_observed_mlb_pitching,
)
from diamond_projections.outcomes import (
    compute_batting_war_proxy, compute_pitching_war_proxy,
)
from diamond_projections.validate import (
    _auc, _brier, _fit_temporal_pool, _holdout_rows,
)


def _grid_for_type(
    player_type: str,
    train_until: int,
    holdout_years: int,
    n_comps: int,
    n0_grid: list[float],
    likelihood_maturity_years: int,
) -> pd.DataFrame:
    if player_type == "hitter":
        features = build_hitter_features(use_cache=True)
        compute_obs = compute_observed_mlb_batting
        compute_war = compute_batting_war_proxy
        stat_keys = HITTER_STAT_KEYS
    else:
        features = build_pitcher_features(use_cache=True)
        compute_obs = compute_observed_mlb_pitching
        compute_war = compute_pitching_war_proxy
        stat_keys = PITCHER_STAT_KEYS

    pool = _fit_temporal_pool(features, train_until, player_type=player_type)
    holdout = _holdout_rows(features, train_until, holdout_years)
    if pool.empty or holdout.empty:
        return pd.DataFrame()
    model = CompModel(player_type)
    model.fit(pool)

    sess = Session()
    try:
        stats_df = compute_obs(sess, as_of_year=train_until)
        war_df = compute_war(sess, through_year=train_until)
        if stats_df.empty or war_df.empty:
            return pd.DataFrame()
        likelihood = ObservedOutcomeLikelihood(
            player_type=player_type, stat_keys=stat_keys,
        ).fit(
            stats_df=stats_df, outcomes_df=war_df,
            as_of_year=train_until,
            maturity_years=likelihood_maturity_years,
        )
        current_stats = compute_obs(sess, as_of_year=None)
    finally:
        sess.close()

    obs_by_pid: dict[int, dict] = {}
    if not current_stats.empty:
        for _, r in current_stats.iterrows():
            obs_by_pid[int(r["player_id"])] = {
                k: (None if pd.isna(v) else float(v))
                for k, v in r.items() if k != "player_id"
            }

    preds = predict_prospects(model, holdout, n_comps=n_comps)
    actual = holdout.set_index("player_id")[
        ["is_mlber", "is_star", "career_war"]
    ]
    merged = preds.set_index("player_id").join(actual, how="inner")

    raw_p_mlber = merged["p_mlber"].values
    raw_p_star = merged["p_star"].values
    y_mlber = merged["is_mlber"].astype(bool).values
    y_star = merged["is_star"].astype(bool).values

    # Identify floor cases (Tier 8 hard floor regardless of n0).
    if player_type == "hitter":
        floor_thr_vol = 500
    else:
        floor_thr_vol = 200
    is_floor = []
    for pid in merged.index:
        obs = obs_by_pid.get(int(pid))
        if obs is None:
            is_floor.append(False)
            continue
        vol = float(obs.get("mlb_pa" if player_type == "hitter" else "mlb_ip", 0) or 0)
        war = float(obs.get("mlb_war", 0) or 0)
        is_floor.append(vol >= floor_thr_vol and war >= 2.0)
    is_floor = np.array(is_floor)

    rows = []
    for n0 in n0_grid:
        adj_p_mlber = []
        adj_p_star = []
        for pid, row in merged.iterrows():
            prior = {
                "Elite": float(row.get("p_elite", 0) or 0),
                "All-Star": float(row.get("p_allstar", 0) or 0),
                "Starter": float(row.get("p_starter", 0) or 0),
                "Platoon-Bench": float(row.get("p_platoon", 0) or 0),
                "Bust": float(row.get("p_bust", 0) or 0),
            }
            s = sum(prior.values())
            if s > 0:
                prior = {k: v / s for k, v in prior.items()}
            obs = obs_by_pid.get(int(pid))
            if obs is not None:
                upd = likelihood.update_with_hard_floor(prior, obs, n0=n0)
            else:
                upd = prior
            adj_p_mlber.append(1.0 - upd.get("Bust", 0.0))
            adj_p_star.append(upd.get("Elite", 0.0) + upd.get("All-Star", 0.0))
        adj_p_mlber = np.asarray(adj_p_mlber)
        adj_p_star = np.asarray(adj_p_star)

        rows.append({
            "player_type": player_type,
            "n0": n0,
            "n_holdout": int(len(merged)),
            "n_floor": int(is_floor.sum()),
            "raw_mlber_auc": _auc(y_mlber, raw_p_mlber),
            "tier8_mlber_auc": _auc(y_mlber, adj_p_mlber),
            "tier8_mlber_brier": _brier(y_mlber, adj_p_mlber),
            "raw_mlber_brier": _brier(y_mlber, raw_p_mlber),
            "raw_star_auc": _auc(y_star, raw_p_star),
            "tier8_star_auc": _auc(y_star, adj_p_star),
            "tier8_star_brier": _brier(y_star, adj_p_star),
            # Bayesian-only subgroup (excludes hard-floor cases — those
            # are P(MLBer)=1 regardless of n0).
            "tier8_mlber_auc_bayes": _auc(
                y_mlber[~is_floor], adj_p_mlber[~is_floor],
            ) if (~is_floor).sum() > 0 else float("nan"),
            "raw_mlber_auc_bayes": _auc(
                y_mlber[~is_floor], raw_p_mlber[~is_floor],
            ) if (~is_floor).sum() > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-until", type=int, default=2015)
    ap.add_argument("--holdout-years", type=int, default=4)
    ap.add_argument("--n-comps", type=int, default=30)
    ap.add_argument("--likelihood-maturity-years", type=int, default=5)
    ap.add_argument("--n0-grid", type=str,
                    default="50,100,200,300,500,750,1000")
    args = ap.parse_args()

    n0_grid = [float(x) for x in args.n0_grid.split(",")]

    parts = []
    for ptype in ("hitter", "pitcher"):
        df = _grid_for_type(
            ptype, train_until=args.train_until,
            holdout_years=args.holdout_years, n_comps=args.n_comps,
            n0_grid=n0_grid,
            likelihood_maturity_years=args.likelihood_maturity_years,
        )
        if not df.empty:
            parts.append(df)

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    out_path = DATA_DIR / "validation" / "observed_outcome_n0.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Tier 8 — n0 grid search",
        "",
        f"Generated: {pd.Timestamp.now().date().isoformat()}",
        f"train_until={args.train_until}, holdout_drafts="
        f"{args.train_until + 1}-{args.train_until + args.holdout_years}, "
        f"likelihood maturity buffer={args.likelihood_maturity_years}y",
        "",
        "AUC includes hard-floor cases (P(MLBer)=1 when ≥500 PA / 200 IP "
        "AND ≥2 WAR). The `bayes` columns exclude floor cases — those "
        "are fixed at 1.0 regardless of `n0`, so optimizing on them "
        "isolates the soft Bayesian update.",
        "",
    ]
    for ptype, sub in out.groupby("player_type"):
        lines.append(f"## {ptype}")
        lines.append("")
        lines.append(
            "| n0 | tier8 P(MLBer) AUC | (bayes-only) | tier8 Brier | "
            "raw AUC | raw (bayes-only) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            lines.append(
                f"| {int(r['n0']):>5} | {r['tier8_mlber_auc']:.4f} | "
                f"{r['tier8_mlber_auc_bayes']:.4f} | "
                f"{r['tier8_mlber_brier']:.4f} | {r['raw_mlber_auc']:.4f} | "
                f"{r['raw_mlber_auc_bayes']:.4f} |"
            )
        lines.append("")
        # The Bayesian-only AUC is often undefined because hard-floor
        # cases (≥500 PA / 200 IP, ≥2 WAR) ≈ is_mlber=True by
        # construction — the bayes-only subgroup ends up with zero
        # positives. Fall back to overall AUC + Brier for ranking n0.
        # If bayes-only isn't all-NaN, use it; otherwise overall.
        rank_col = ("tier8_mlber_auc_bayes"
                    if sub["tier8_mlber_auc_bayes"].notna().any()
                    else "tier8_mlber_auc")
        best = sub.loc[sub[rank_col].idxmax()]
        lines.append(
            f"**Best n0 for {ptype} (by `{rank_col}`):** "
            f"{int(best['n0'])} → AUC {best[rank_col]:.4f} "
            f"(Brier {best['tier8_mlber_brier']:.4f}, "
            f"floor cases n={int(best['n_floor'])} "
            f"of {int(best['n_holdout'])})"
        )
        lines.append("")

    out_path.write_text("\n".join(lines))
    print(f"Wrote {out_path}")
    print(out.to_string())


if __name__ == "__main__":
    main()
