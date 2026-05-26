"""Run per-stage walk-forward AUC for hitter and pitcher.

Surfaces what the headline `_latest_per_player` AUC averages over.
"""
from __future__ import annotations

import json
import sys
import time

from diamond_projections.validate import (
    validate_model_stratified,
    DEFAULT_AS_OF_YEAR,
)


def run(player_type: str) -> dict:
    t0 = time.time()
    print(f"[{player_type}] running validate_model_stratified at as_of={DEFAULT_AS_OF_YEAR}...", flush=True)
    res = validate_model_stratified(player_type, as_of_year=DEFAULT_AS_OF_YEAR)
    print(f"[{player_type}] done in {time.time() - t0:.1f}s", flush=True)
    return res


def fmt_table(res: dict) -> str:
    by_stage = res.get("by_stage", {})
    if not by_stage:
        return "  (no by_stage data)"

    # Stage ordering by dev_stage rank
    stage_order = [
        "Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4", "Draft+5+",
    ]
    ordered = [s for s in stage_order if s in by_stage]
    # Append any stages not in the canonical list
    ordered += sorted([s for s in by_stage if s not in stage_order])

    lines = [
        f"  {'stage':<10} {'n':>5} {'MLBer_rate':>10} {'MLBer_AUC':>10} {'Star_AUC':>9} {'WAR_RMSE':>9}",
        "  " + "-" * 56,
    ]
    for s in ordered:
        d = by_stage[s]
        lines.append(
            f"  {s:<10} {d['n']:>5d} {d['mlber_rate']:>10.3f} "
            f"{d['p_mlber_auc']:>10.4f} {d['p_star_auc']:>9.4f} "
            f"{d['career_war_rmse']:>9.3f}"
        )
    lines.append("")
    lines.append(
        f"  pooled (all stages): MLBer AUC {res['p_mlber_auc_pooled']:.4f}, "
        f"Star AUC {res['p_star_auc_pooled']:.4f}"
    )
    lines.append(
        f"  n_holdout (stratified) = {res['n_holdout_stratified']}, "
        f"unique players = {res['n_unique_players']}"
    )
    return "\n".join(lines)


def main() -> int:
    out = {}
    for ptype in ("hitter", "pitcher"):
        res = run(ptype)
        out[ptype] = res
        if "error" in res:
            print(f"  ERROR: {res['error']}")
            continue
        print()
        print(f"=== {ptype.upper()} per-stage ===")
        print(fmt_table(res))
        print()

    # Persist raw for follow-up analysis.
    with open("data/validation/stratified_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("wrote data/validation/stratified_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
