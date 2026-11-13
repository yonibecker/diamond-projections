"""Sweep MLB comp-model knobs on the tuning as-of years (2012, 2016).

2019 / 2022 are held out from tuning and only scored in the final report.
Usage: PYTHONPATH=src python scripts/sweep_mlb_comp.py
"""
import itertools
import logging

import pandas as pd

from diamond_projections.mlb_features import load_fg_tables, load_side_tables
from diamond_projections.validate_mlb import _metrics, evaluate_as_of

logging.basicConfig(level=logging.WARNING)
TUNE_YEARS = (2012, 2016)

bat, pit = load_fg_tables()
side = load_side_tables()
rows = []
for pt in ("hitter", "pitcher"):
    for anchor, k in itertools.product((0.0, 0.5, 0.8, 1.0), (30, 50, 100)):
        ev = pd.concat([evaluate_as_of(pt, a, last_year=2026, bat=bat, pit=pit, side=side,
                                       n_comps=k, n_samples=600,
                                       model_kw={"anchor_strength": anchor})
                        for a in TUNE_YEARS])
        m = _metrics(ev)
        rows.append({"type": pt, "anchor": anchor, "k": k, **{
            c: m.get(c) for c in ("comp_next3_rmse", "marcel_next3_rmse",
                                  "comp_next3_rho", "marcel_next3_rho",
                                  "comp_next3_cov80", "comp_roc_rho",
                                  "marcel_roc_rho", "comp_roc_cov80")}})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("data/validation/mlb_comp_sweep.csv", index=False)
