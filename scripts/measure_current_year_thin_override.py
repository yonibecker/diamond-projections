"""Measure the current-year-thin sample-weight override.

Two checks:

1. **Headline-AUC neutrality.** The override is gated on
   ``year == DEFAULT_SEASON_END`` AND a current-year sample threshold.
   Historical holdout rows (year < target_year) should never trigger
   it, so honest e2e walk-forward AUC must be unchanged.

2. **Production stability impact.** Build the prospects table twice
   — once with the override ON (production state) and once with it
   monkey-patched OFF. Compare per-prospect p_mlber and p_star
   deltas, broken down by cohort:
   - "thin" = year=DEFAULT_SEASON_END AND current_year_pa/ip below
     the threshold. Override fires.
   - "settled" = year=DEFAULT_SEASON_END AND sample above threshold.
     Override doesn't fire.
   - "prior-year" = latest stage's year < DEFAULT_SEASON_END.
     Override doesn't fire.

   Expected: thin cohort sees nonzero deltas; settled / prior-year
   cohorts see exactly zero delta.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from diamond_projections import model as _model_mod
from diamond_projections.validate import validate_model_e2e_honest


def headline_check() -> dict:
    print("--- headline AUC check ---", flush=True)
    out = {}
    for pt in ("hitter", "pitcher"):
        t0 = time.time()
        res = validate_model_e2e_honest(pt, as_of_year=2018)
        out[pt] = {
            "n_eval": res["n_eval"],
            "p_mlber_auc": res["p_mlber_auc"],
            "p_star_auc": res["p_star_auc"],
            "p_mlber_brier": res["p_mlber_brier"],
            "p_star_brier": res["p_star_brier"],
            "career_war_rmse": res["career_war_rmse"],
        }
        print(f"  {pt}: MLBer AUC {res['p_mlber_auc']:.4f}, "
              f"Star AUC {res['p_star_auc']:.4f}, "
              f"WAR RMSE {res['career_war_rmse']:.3f} "
              f"(t={time.time() - t0:.1f}s)", flush=True)
    return out


def production_delta_check() -> dict:
    print("\n--- production delta check ---", flush=True)
    from diamond_projections.app_data import build_prospects_table
    from diamond_projections.config import DEFAULT_SEASON_END

    print("  building prospects table with override ON...", flush=True)
    t0 = time.time()
    df_on = build_prospects_table()
    print(f"    done in {time.time() - t0:.1f}s, n={len(df_on)}", flush=True)

    # Monkey-patch override OFF and rebuild
    print("  building prospects table with override OFF (patched)...",
          flush=True)
    saved = _model_mod._is_current_year_thin
    _model_mod._is_current_year_thin = lambda *a, **kw: False
    try:
        t0 = time.time()
        df_off = build_prospects_table()
        print(f"    done in {time.time() - t0:.1f}s, n={len(df_off)}",
              flush=True)
    finally:
        _model_mod._is_current_year_thin = saved

    keep_on = df_on[[
        "player_id", "player_type", "year",
        "current_year_pa", "current_year_ip",
        "p_mlber", "p_star", "projected_career_war",
    ]].rename(columns={
        "p_mlber": "p_mlber_on",
        "p_star": "p_star_on",
        "projected_career_war": "war_on",
    })
    keep_off = df_off[[
        "player_id", "p_mlber", "p_star", "projected_career_war",
    ]].rename(columns={
        "p_mlber": "p_mlber_off",
        "p_star": "p_star_off",
        "projected_career_war": "war_off",
    })
    merged = keep_on.merge(keep_off, on="player_id", how="inner")
    merged["delta_mlber"] = merged["p_mlber_on"] - merged["p_mlber_off"]
    merged["delta_star"] = merged["p_star_on"] - merged["p_star_off"]
    merged["delta_war"] = merged["war_on"] - merged["war_off"]

    out = {}
    for pt in ("hitter", "pitcher"):
        sub = merged[merged["player_type"] == pt].copy()
        if sub.empty:
            continue
        cy_col = "current_year_pa" if pt == "hitter" else "current_year_ip"
        thresh = (
            _model_mod._CURRENT_YEAR_THIN_PA if pt == "hitter"
            else _model_mod._CURRENT_YEAR_THIN_IP
        )
        sub["_in_cur_year"] = (
            sub["year"].astype(float) == float(DEFAULT_SEASON_END)
        )
        sub["_cy_sample"] = sub[cy_col].astype(float)
        sub["_cohort"] = np.where(
            ~sub["_in_cur_year"], "prior_year",
            np.where(sub["_cy_sample"] < thresh, "thin", "settled"),
        )

        cohort_stats = {}
        for cohort, grp in sub.groupby("_cohort"):
            cohort_stats[cohort] = {
                "n": int(len(grp)),
                "mean_abs_delta_mlber": float(grp["delta_mlber"].abs().mean()),
                "mean_delta_mlber": float(grp["delta_mlber"].mean()),
                "max_abs_delta_mlber": float(grp["delta_mlber"].abs().max()),
                "mean_abs_delta_star": float(grp["delta_star"].abs().mean()),
                "max_abs_delta_star": float(grp["delta_star"].abs().max()),
                "mean_abs_delta_war": float(grp["delta_war"].abs().mean()),
            }

        # Thin-cohort top 10 movers
        thin = sub[sub["_cohort"] == "thin"].copy()
        if not thin.empty:
            thin = thin.reindex(
                thin["delta_mlber"].abs().sort_values(ascending=False).index
            ).head(10)
            cohort_stats["thin_top_10_movers"] = thin[[
                "player_id", "_cy_sample",
                "p_mlber_on", "p_mlber_off", "delta_mlber",
                "war_on", "war_off",
            ]].rename(columns={
                "_cy_sample": "current_year_sample",
            }).to_dict("records")

        out[pt] = cohort_stats
        print(f"\n  [{pt}] cohort deltas:")
        for cohort, stats in cohort_stats.items():
            if cohort == "thin_top_10_movers":
                continue
            print(f"    {cohort:<10}: n={stats['n']:>4} "
                  f"|Δ p_mlber|={stats['mean_abs_delta_mlber']:.4f}  "
                  f"(max {stats['max_abs_delta_mlber']:.4f})  "
                  f"|Δ p_star|={stats['mean_abs_delta_star']:.4f}")
    return out


def main() -> int:
    headline = headline_check()
    deltas = production_delta_check()
    out = {"headline": headline, "production_deltas": deltas}
    with open(
        "data/validation/current_year_thin_override_v1.json", "w",
    ) as f:
        json.dump(out, f, indent=2, default=str)
    print("\nwrote data/validation/current_year_thin_override_v1.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
