"""What free agents actually sign for: a market AAV (2026-12-07).

The site's fair contract prices projected WAR at a flat $8M with no market
inflation, so stars sign for well above it. This fits what clubs have paid
recently, so the Free agents page can show both.

- **Sample.** Every FanGraphs RosterResource contract with type "Free Agent"
  that still has a row on the saved payroll pages (deals running into 2027). AAV is total guaranteed salary plus the largest option buyout, over
  the guaranteed seasons. Deals with deferred money use the luxury-tax charge
  (present value) instead of cash. Deals that already ended aren't on the
  pages, so short and cheap deals are under-represented.
- **Feature.** Weighted fWAR of the three seasons before the deal (5/4/3,
  2020 prorated to 162 games): the same for past deals and for today's free
  agents, which a projection made at signing time would not be.
- **Fit.** AAV = a + b·wWAR by least squares on deals with wWAR ≥
  ``MIN_WWAR``. Below that the sample is a handful of minimum-salary deals,
  so no estimate is given.
- **No length.** A deal is on the pages only if it runs into 2027, so every
  start year is missing its shortest deals (no one-year deals at all; 2025
  starts are all 3+ years). A length fit on that sample comes out long, so
  the page compares the market AAV with the fair AAV at each length instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import text

MIN_WWAR = 0.5
SHORT_SEASON_SCALE = {2020: 162.0 / 60.0}


def season_war(con) -> dict[tuple[int, int], float]:
    """(mlbam, year) → fWAR, hitting + pitching, 2020 prorated."""
    rows = con.execute(text(
        "SELECT mlbam_id, year, war FROM fg_batting_seasons WHERE mlbam_id IS NOT NULL"
        " UNION ALL "
        "SELECT mlbam_id, year, war FROM fg_pitching_seasons WHERE mlbam_id IS NOT NULL"
    )).all()
    war: dict[tuple[int, int], float] = {}
    for m, y, w in rows:
        k = (int(m), int(y))
        war[k] = war.get(k, 0.0) + (w or 0.0) * SHORT_SEASON_SCALE.get(int(y), 1.0)
    return war


def weighted_war(war: dict, mlbam: int, first_season: int) -> float:
    """5/4/3-weighted fWAR of the three seasons before ``first_season``."""
    w = [war.get((mlbam, first_season - k), 0.0) for k in (1, 2, 3)]
    return (5 * w[0] + 4 * w[1] + 3 * w[2]) / 12


def deals(con, war: dict) -> pd.DataFrame:
    """One row per free-agent deal: first season, years, AAV ($M), wWAR."""
    c = pd.DataFrame(con.execute(text(
        "SELECT fg_contract_id, mlb_id, season, salary, cbt_hit, deferral_note, is_guaranteed,"
        " option_buyout FROM contracts WHERE contract_type = 'Free Agent'"
    )).all(), columns=["cid", "mlbam", "season", "salary", "cbt", "deferral", "gtd", "buyout"])
    out = []
    for cid, g in c.groupby("cid"):
        gtd = g[g["gtd"].astype(bool)]
        if gtd.empty:
            continue
        s0 = int(gtd["season"].min())
        mlbam = int(g["mlbam"].iloc[0])
        deferred = gtd["deferral"].notna().any()
        pay = gtd["cbt"] if deferred else gtd["salary"]
        total = float(pay.fillna(0).sum() + g["buyout"].fillna(0).max()) / 1e6
        if (mlbam, s0 - 1) not in war:  # no MLB line the season before: not a comparable FA
            continue
        out.append({"cid": int(cid), "mlbam": mlbam, "first_season": s0, "years": len(gtd),
                    "aav_m": total / len(gtd), "wwar": weighted_war(war, mlbam, s0)})
    return pd.DataFrame(out)


def fit(d: pd.DataFrame) -> dict | None:
    """Least-squares market curves; None with too few deals to fit."""
    if d.empty:   # no contracts ingested
        return None
    d = d[d["wwar"] >= MIN_WWAR]
    if len(d) < 10:
        return None
    X = np.c_[np.ones(len(d)), d["wwar"]]
    (a, b), *_ = np.linalg.lstsq(X, d["aav_m"].to_numpy(), rcond=None)
    return {
        "n_deals": int(len(d)),
        "first_seasons": [int(d["first_season"].min()), int(d["first_season"].max())],
        "min_wwar": MIN_WWAR,
        "intercept_m": round(float(a), 2),
        "per_war_m": round(float(b), 2),
    }


def estimate(model: dict | None, wwar: float) -> dict | None:
    """Market AAV for one free agent; None below the sample's support
    (``min_wwar``) or without a model."""
    if model is None or wwar < model["min_wwar"]:
        return None
    return {"wwar": round(wwar, 2),
            "aav_m": round(model["intercept_m"] + model["per_war_m"] * wwar, 1)}


def market_model(con) -> tuple[dict | None, dict]:
    """(fitted model, season WAR table); the table values today's FAs."""
    war = season_war(con)
    return fit(deals(con, war)), war
