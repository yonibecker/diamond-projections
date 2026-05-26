"""Sweep comp_weight per-stage to isolate GBM contribution.

Hitter Draft+3 regresses 0.939 (raw comp) → 0.920 (full pipeline).
FV prior sweep ruled out the prior as the cause. Remaining candidates:
1. GBM blend (comp_weight=0.4 means 60% GBM at Draft+3 — maybe GBM is worse than raw comp at later hitter stages)
2. Per-bucket Platt calibrator (might be poorly fit at Draft+3 cells)

This sweep varies comp_weight ∈ [0, 0.2, 0.4, 0.6, 0.8, 1.0] for
both hitter and pitcher and reports per-stage AUC. At comp_weight=1.0
the GBM is fully zeroed; the only remaining downstream effects are
Platt + FV prior. Recovery at 1.0 would point to GBM as the culprit.
No recovery → Platt is the issue.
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


COMP_WEIGHTS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def evaluate_per_stage(bundle, strat_holdout, player_type, comp_weight):
    rows: list[dict] = []
    knobs = dict(_PRODUCTION_KNOBS)
    knobs["comp_weight"] = comp_weight
    for _, r in strat_holdout.iterrows():
        try:
            proj = _project_with_knobs(
                bundle["comp"], bundle["gbm"], bundle["calibrator"], r,
                n_comps=30, player_type=player_type, **knobs,
            )
        except Exception:
            continue
        if proj.get("p_mlber") is None or pd.isna(proj["p_mlber"]):
            continue
        rows.append({
            "stage": r.get("dev_stage"),
            "p_mlber": float(proj["p_mlber"]),
            "p_star": float(proj["p_star"]),
            "is_mlber": bool(r["is_mlber"]),
            "is_star": bool(r["is_star"]),
        })
    df = pd.DataFrame(rows)
    by_stage = {}
    for stage, sub in df.groupby("stage", dropna=True):
        if len(sub) < 20:
            continue
        y_m = sub["is_mlber"].astype(bool).values
        y_s = sub["is_star"].astype(bool).values
        by_stage[str(stage)] = {
            "n": int(len(sub)),
            "mlber_auc": _auc(y_m, sub["p_mlber"].values),
            "star_auc": _auc(y_s, sub["p_star"].values),
        }
    return by_stage


def run(player_type: str) -> dict:
    print(f"\n##### {player_type.upper()} #####", flush=True)
    print(f"[{player_type}] building features...", flush=True)
    features = _build_frozen_features(player_type, as_of_year=DEFAULT_AS_OF_YEAR)
    bundle = _prepare_e2e_artifacts(
        player_type, DEFAULT_AS_OF_YEAR, DEFAULT_HOLDOUT_LOOKBACK,
        DEFAULT_MATURITY_BUFFER, 4, 30, features=features,
    )
    if bundle is None:
        return {"error": "empty"}
    strat = _holdout_rows_stratified(
        features, DEFAULT_AS_OF_YEAR, DEFAULT_HOLDOUT_LOOKBACK,
    )
    print(f"[{player_type}] {len(strat)} stratified rows", flush=True)

    out = {}
    for cw in COMP_WEIGHTS:
        t0 = time.time()
        bs = evaluate_per_stage(bundle, strat, player_type, cw)
        out[f"cw_{cw:.1f}"] = bs
        print(f"  comp_weight={cw:.1f} done in {time.time() - t0:.1f}s",
              flush=True)

    # Print MLBer AUC table per stage
    print(f"\n=== {player_type.upper()} MLBer AUC by stage × comp_weight ===")
    stages = ["Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4"]
    header = f"  {'stage':<10}" + "".join(
        f"{f'cw={cw:.1f}':>10}" for cw in COMP_WEIGHTS
    )
    print(header)
    for s in stages:
        cells = []
        for cw in COMP_WEIGHTS:
            v = out[f"cw_{cw:.1f}"].get(s, {}).get("mlber_auc")
            cells.append(f"{v:>10.4f}" if v is not None else f"{'—':>10}")
        print(f"  {s:<10}" + "".join(cells))

    print(f"\n=== {player_type.upper()} Star AUC by stage × comp_weight ===")
    print(header)
    for s in stages:
        cells = []
        for cw in COMP_WEIGHTS:
            v = out[f"cw_{cw:.1f}"].get(s, {}).get("star_auc")
            cells.append(f"{v:>10.4f}" if v is not None else f"{'—':>10}")
        print(f"  {s:<10}" + "".join(cells))
    return out


def main() -> int:
    out = {}
    for ptype in ("hitter", "pitcher"):
        out[ptype] = run(ptype)
    with open("data/validation/comp_weight_per_stage_sweep.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nwrote data/validation/comp_weight_per_stage_sweep.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
