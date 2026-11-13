"""Measure how far a (league, year) MiLBe factor moves as later seasons
are added (see CLAUDE.md, "MiLBe factor drift").

Refits the league-season engine as of each year in --as-of, plus once
with all data, then reports
settled / factor-at-age-k by level for k = 0..3. A cell counts as
settled when the all-data fit is >= 4 seasons past it. Takes ~10 min.

    python scripts/measure_factor_drift.py [--as-of 2022 2023 2024 2025]
"""

import argparse
import logging

import pandas as pd

from diamond_projections.milbe import run_league_season_engine

SETTLED_AGE = 4
MAX_K = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    a = ap.parse_args()
    logging.disable(logging.INFO)

    fits = {}
    for as_of in [*a.as_of, None]:
        r = run_league_season_engine(as_of_year=as_of)
        fits[as_of] = r
    last = max(y for (_, y) in fits[None]["batting_factors"])
    full_stats = fits[None]["cell_stats"]

    for kind in ("batting", "pitching"):
        rows = []
        for as_of in a.as_of:
            got = fits[as_of][f"{kind}_factors"]
            for (lg, y), f in got.items():
                k = as_of - y
                lvl = full_stats[kind].get((lg, y), {}).get("level")
                settled = fits[None][f"{kind}_factors"].get((lg, y))
                if (0 <= k <= MAX_K and last - y >= SETTLED_AGE and settled and f
                        and lvl not in (None, "MLB", "College")):
                    rows.append({"level": lvl, "k": k, "q": settled / f})
        t = pd.DataFrame(rows)
        print(f"\n{kind}: settled / factor at age k (mean [n cells])")
        print(t.groupby(["level", "k"]).q.agg(
            lambda x: f"{x.mean():.3f} [{len(x)}]").unstack().to_string())


if __name__ == "__main__":
    main()
