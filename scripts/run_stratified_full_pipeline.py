"""Per-stage walk-forward AUC using the FULL production pipeline.

Differs from `validate_model_stratified` (which uses raw comp output)
by running every holdout row through comp -> GBM blend -> Platt
calibrator -> FV prior -> recent injury, i.e. the same pipeline that
powers production cards / rankings.

Reuses `_prepare_e2e_artifacts` for the artifacts (CompModel + GBM +
TierCalibrator) and swaps in the stratified holdout (one row per
(player, dev_stage)) before evaluating.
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
    _brier,
    _build_frozen_features,
    _holdout_rows_stratified,
    _prepare_e2e_artifacts,
    _project_with_knobs,
    _rmse,
    DEFAULT_AS_OF_YEAR,
    DEFAULT_HOLDOUT_LOOKBACK,
    DEFAULT_MATURITY_BUFFER,
)


def run_full_pipeline_stratified(
    player_type: str,
    as_of_year: int = DEFAULT_AS_OF_YEAR,
) -> dict:
    t0 = time.time()
    print(f"[{player_type}] building features...", flush=True)
    features = _build_frozen_features(player_type, as_of_year=as_of_year)

    print(f"[{player_type}] preparing e2e artifacts...", flush=True)
    bundle = _prepare_e2e_artifacts(
        player_type,
        as_of_year,
        DEFAULT_HOLDOUT_LOOKBACK,
        DEFAULT_MATURITY_BUFFER,
        4,  # calibrator_holdout_years
        30,  # n_comps
        features=features,
    )
    if bundle is None:
        return {"error": "empty pool / holdout / cal-fit cohort"}

    strat = _holdout_rows_stratified(
        features, as_of_year, DEFAULT_HOLDOUT_LOOKBACK,
    )
    if strat.empty:
        return {"error": "empty stratified holdout"}

    print(
        f"[{player_type}] projecting {len(strat)} (player, stage) rows...",
        flush=True,
    )

    rows: list[dict] = []
    for _, r in strat.iterrows():
        try:
            proj = _project_with_knobs(
                bundle["comp"],
                bundle["gbm"],
                bundle["calibrator"],
                r,
                n_comps=30,
                player_type=player_type,
                **_PRODUCTION_KNOBS,
            )
        except Exception:
            continue
        if proj.get("p_mlber") is None or pd.isna(proj["p_mlber"]):
            continue
        rows.append(
            {
                "stage": r.get("dev_stage"),
                "p_mlber": float(proj["p_mlber"]),
                "p_star": float(proj["p_star"]),
                "war_pred": float(proj.get("projected_career_war", np.nan)),
                "is_mlber": bool(r["is_mlber"]),
                "is_star": bool(r["is_star"]),
                "war_true": float(r["career_war"]),
            }
        )

    df = pd.DataFrame(rows)
    by_stage: dict[str, dict] = {}
    for stage, sub in df.groupby("stage", dropna=True):
        if len(sub) < 20:
            continue
        y_m = sub["is_mlber"].astype(bool).values
        y_s = sub["is_star"].astype(bool).values
        by_stage[str(stage)] = {
            "n": int(len(sub)),
            "mlber_rate": float(y_m.mean()),
            "mlber_auc": _auc(y_m, sub["p_mlber"].values),
            "star_auc": _auc(y_s, sub["p_star"].values),
            "mlber_brier": _brier(y_m, sub["p_mlber"].values),
            "star_brier": _brier(y_s, sub["p_star"].values),
            "war_rmse": _rmse(sub["war_true"].values, sub["war_pred"].values),
        }

    y_m_all = df["is_mlber"].astype(bool).values
    y_s_all = df["is_star"].astype(bool).values
    result = {
        "player_type": player_type,
        "as_of_year": as_of_year,
        "n_total": int(len(df)),
        "pooled_mlber_auc": _auc(y_m_all, df["p_mlber"].values),
        "pooled_star_auc": _auc(y_s_all, df["p_star"].values),
        "pooled_war_rmse": _rmse(df["war_true"].values, df["war_pred"].values),
        "by_stage": by_stage,
    }
    print(f"[{player_type}] done in {time.time() - t0:.1f}s", flush=True)
    return result


def fmt_table(res: dict) -> str:
    by_stage = res.get("by_stage", {})
    if not by_stage:
        return "  (no by_stage data)"

    stage_order = [
        "Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4", "Draft+5+",
    ]
    ordered = [s for s in stage_order if s in by_stage]
    ordered += sorted([s for s in by_stage if s not in stage_order])

    lines = [
        f"  {'stage':<10} {'n':>5} {'MLBer_rate':>10} {'MLBer_AUC':>10} "
        f"{'Star_AUC':>9} {'WAR_RMSE':>9}",
        "  " + "-" * 58,
    ]
    for s in ordered:
        d = by_stage[s]
        lines.append(
            f"  {s:<10} {d['n']:>5d} {d['mlber_rate']:>10.3f} "
            f"{d['mlber_auc']:>10.4f} {d['star_auc']:>9.4f} "
            f"{d['war_rmse']:>9.3f}"
        )
    lines.append("")
    lines.append(
        f"  pooled: MLBer AUC {res['pooled_mlber_auc']:.4f}, "
        f"Star AUC {res['pooled_star_auc']:.4f}, "
        f"WAR RMSE {res['pooled_war_rmse']:.3f}"
    )
    lines.append(f"  n_total = {res['n_total']}")
    return "\n".join(lines)


def main() -> int:
    out = {}
    for ptype in ("hitter", "pitcher"):
        res = run_full_pipeline_stratified(ptype)
        out[ptype] = res
        if "error" in res:
            print(f"  ERROR: {res['error']}")
            continue
        print()
        print(f"=== {ptype.upper()} per-stage (FULL pipeline) ===")
        print(fmt_table(res))
        print()

    with open("data/validation/stratified_full_pipeline_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("wrote data/validation/stratified_full_pipeline_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
