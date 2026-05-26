"""Sweep hitter FV-prior stage weights and measure per-stage AUC.

Path A found that 2x scaling improved the HEADLINE picker-averaged
AUC. Per-stage audit (2026-05-25) shows the 2x scaling REGRESSES
Draft+3 and Draft+4 hitter AUC relative to raw comp. Hypothesis:
the optimal weighting is stage-asymmetric — keep 2x at Draft+0/+1
where MiLB sample is thin, but back off at Draft+2/+3/+4 where the
prospect's MiLB performance is the stronger signal.

Variants tested:
  A. Production (current): heavier at every stage
  B. Keep early 2x, restore late to 1x (pitcher-equivalent)
  C. Pure 1x at all stages (rolls back Path A)
  D. Aggressive late zero-out
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from diamond_projections.validate import (
    _PRODUCTION_KNOBS,
    _auc,
    _build_frozen_features,
    _holdout_rows_stratified,
    _prepare_e2e_artifacts,
    _project_with_knobs,
    _rmse,
    DEFAULT_AS_OF_YEAR,
    DEFAULT_HOLDOUT_LOOKBACK,
    DEFAULT_MATURITY_BUFFER,
)


VARIANTS: dict[str, dict[str, float] | None] = {
    "A_production_2x":        None,  # module default
    "B_keep_early_drop_late": {
        "Draft+0": 0.90, "Draft+1": 0.60, "Draft+2": 0.18,
        "Draft+3": 0.10, "Draft+4": 0.0,  "Draft+5+": 0.0,
    },
    "C_pure_1x_pitcher_eq":   {
        "Draft+0": 0.45, "Draft+1": 0.30, "Draft+2": 0.18,
        "Draft+3": 0.10, "Draft+4": 0.04, "Draft+5+": 0.0,
    },
    "D_zero_late":            {
        "Draft+0": 0.90, "Draft+1": 0.60, "Draft+2": 0.36,
        "Draft+3": 0.0,  "Draft+4": 0.0,  "Draft+5+": 0.0,
    },
}


def evaluate_per_stage(bundle, strat_holdout, fv_weights):
    rows: list[dict] = []
    knobs = dict(_PRODUCTION_KNOBS)
    knobs["fv_prior_stage_weights"] = fv_weights
    for _, r in strat_holdout.iterrows():
        try:
            proj = _project_with_knobs(
                bundle["comp"], bundle["gbm"], bundle["calibrator"], r,
                n_comps=30, player_type="hitter", **knobs,
            )
        except Exception:
            continue
        if proj.get("p_mlber") is None or pd.isna(proj["p_mlber"]):
            continue
        rows.append({
            "stage": r.get("dev_stage"),
            "p_mlber": float(proj["p_mlber"]),
            "p_star":  float(proj["p_star"]),
            "war_pred": float(proj.get("projected_career_war", np.nan)),
            "is_mlber": bool(r["is_mlber"]),
            "is_star":  bool(r["is_star"]),
            "war_true": float(r["career_war"]),
        })
    df = pd.DataFrame(rows)
    by_stage: dict[str, dict] = {}
    for stage, sub in df.groupby("stage", dropna=True):
        if len(sub) < 20:
            continue
        y_m = sub["is_mlber"].astype(bool).values
        y_s = sub["is_star"].astype(bool).values
        by_stage[str(stage)] = {
            "n": int(len(sub)),
            "mlber_auc": _auc(y_m, sub["p_mlber"].values),
            "star_auc":  _auc(y_s, sub["p_star"].values),
            "war_rmse":  _rmse(sub["war_true"].values, sub["war_pred"].values),
        }
    y_m_all = df["is_mlber"].astype(bool).values
    y_s_all = df["is_star"].astype(bool).values
    return {
        "by_stage": by_stage,
        "pooled_mlber_auc": _auc(y_m_all, df["p_mlber"].values),
        "pooled_star_auc":  _auc(y_s_all, df["p_star"].values),
        "n_total": int(len(df)),
    }


def main() -> int:
    print("[hitter] building features...", flush=True)
    features = _build_frozen_features("hitter", as_of_year=DEFAULT_AS_OF_YEAR)

    print("[hitter] preparing e2e artifacts (once, reused across variants)...",
          flush=True)
    bundle = _prepare_e2e_artifacts(
        "hitter", DEFAULT_AS_OF_YEAR, DEFAULT_HOLDOUT_LOOKBACK,
        DEFAULT_MATURITY_BUFFER, 4, 30, features=features,
    )
    if bundle is None:
        print("ERROR: empty pool / holdout")
        return 1

    strat = _holdout_rows_stratified(
        features, DEFAULT_AS_OF_YEAR, DEFAULT_HOLDOUT_LOOKBACK,
    )
    print(f"[hitter] {len(strat)} stratified rows", flush=True)

    out = {}
    for name, fv_w in VARIANTS.items():
        t0 = time.time()
        print(f"\n=== {name} ===", flush=True)
        if fv_w:
            print(f"  weights: {fv_w}", flush=True)
        else:
            print("  weights: production (module default)", flush=True)
        res = evaluate_per_stage(bundle, strat, fv_w)
        print(f"  done in {time.time() - t0:.1f}s", flush=True)
        out[name] = res
        # Brief table
        bs = res["by_stage"]
        print(f"  pooled MLBer AUC = {res['pooled_mlber_auc']:.4f}, "
              f"Star AUC = {res['pooled_star_auc']:.4f}")
        stage_order = ["Draft+0", "Draft+1", "Draft+2", "Draft+3",
                       "Draft+4", "Draft+5+"]
        for s in stage_order:
            if s not in bs:
                continue
            d = bs[s]
            print(f"    {s:<10} MLBer {d['mlber_auc']:.4f}  "
                  f"Star {d['star_auc']:.4f}  WAR_RMSE {d['war_rmse']:.3f}")

    # Diff table — relative to A_production_2x
    print("\n=== DELTAS (variant - A_production_2x) ===")
    base = out["A_production_2x"]["by_stage"]
    print(f"{'stage':<10} {'metric':<10} "
          f"{'B':>10} {'C':>10} {'D':>10}")
    for s in ["Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4"]:
        if s not in base:
            continue
        for m in ("mlber_auc", "star_auc"):
            row = [s, m]
            for v in ("B_keep_early_drop_late", "C_pure_1x_pitcher_eq",
                      "D_zero_late"):
                vd = out[v]["by_stage"].get(s, {})
                d = vd.get(m, float("nan")) - base[s][m]
                row.append(f"{d:+.4f}")
            print(f"{row[0]:<10} {row[1]:<10} "
                  f"{row[2]:>10} {row[3]:>10} {row[4]:>10}")

    with open("data/validation/hitter_fv_prior_sweep.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nwrote data/validation/hitter_fv_prior_sweep.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
