"""Surplus value of a draft pick, by overall pick number.

A pick is worth what players taken around that slot have historically
given the club that drafted them, priced the way the site prices
prospects:

- Each drafted player's realized fWAR (hitting + pitching, 2020 prorated
  to 162 games) is run through ``value.surplus_value`` with the modeled
  control schedule from his MLB debut (``default_control_schedule``).
  A player who never reached MLB is worth 0.
- The club that makes the pick also pays the signing bonus, so the
  mean bonus at that slot in recent drafts is subtracted.
- Outcomes come from drafts 2005-2015, whose control years are observed
  through 2026 (a 2015 draftee debuting in 2019 is controlled through
  2024-25). The mean by pick is a fitted decreasing curve
  ``a * pick**-b + c`` (``_fit_curve``), since one slot has only ~11
  players; the spread around it is the empirical spread of a window of
  nearby picks (``_window``), with the positive outcomes scaled so the
  mean sits on the curve (``_recentre``; the bust share stays empirical).
- Like prospect valuations elsewhere on the site, every control season
  from debut is charged (pre-arb at the league minimum), including seasons
  after a bust has left MLB.

Every number is a realized outcome, so it carries the same flat
$8M/WAR and no discounting as the rest of the site; a pick in the next
draft pays off about four seasons later than a player who is in MLB now.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sqlalchemy import text

from diamond_projections import value as V

DRAFTS = range(2005, 2016)  # outcome drafts (control observed through 2026)
BONUS_DRAFTS = range(2019, 2025)  # recent drafts for the slot bonus
MAX_PICK = 80  # through the competitive balance round B
SHORT_SEASON_SCALE = {2020: 162.0 / 60.0}
DIST_QUANTILES = np.linspace(0.01, 0.99, 50)


def _window(pick: int) -> int:
    """Half-width of the pooling window: ±2 picks at the top, wider later."""
    return max(2, round(0.12 * pick))


def _war_by_season(s) -> pd.DataFrame:
    """mlbam_id, year, war: hitting + pitching fWAR, 2020 prorated."""
    rows = s.execute(text(
        "SELECT mlbam_id, year, SUM(war) AS war FROM ("
        " SELECT mlbam_id, year, war FROM fg_batting_seasons WHERE mlbam_id IS NOT NULL"
        " UNION ALL"
        " SELECT mlbam_id, year, war FROM fg_pitching_seasons WHERE mlbam_id IS NOT NULL"
        ") GROUP BY mlbam_id, year"
    )).all()
    df = pd.DataFrame(rows, columns=["mlbam_id", "year", "war"])
    df["war"] = df["war"].fillna(0.0) * df["year"].map(SHORT_SEASON_SCALE).fillna(1.0)
    return df


def draftee_outcomes(s, data_through: int) -> pd.DataFrame:
    """One row per drafted player in ``DRAFTS`` at picks 1..MAX_PICK:
    pick, draft_year, reached_mlb, surplus_m (before bonus), career_war, war3."""
    picks = pd.DataFrame(s.execute(text(
        "SELECT mlb_id, draft_year, draft_pick FROM players"
        " WHERE draft_pick BETWEEN 1 AND :mx AND draft_year BETWEEN :lo AND :hi"
        " AND mlb_id IS NOT NULL"
    ), {"mx": MAX_PICK, "lo": DRAFTS[0], "hi": DRAFTS[-1]}).all(),
        columns=["mlbam_id", "draft_year", "pick"])
    war = _war_by_season(s)
    war = war[war["year"] <= data_through]
    by_player = {k: g.set_index("year")["war"].to_dict() for k, g in war.groupby("mlbam_id")}
    out = []
    for r in picks.itertuples(index=False):
        seasons = by_player.get(r.mlbam_id, {})
        seasons = {y: w for y, w in seasons.items() if y > r.draft_year}
        career = float(sum(seasons.values()))
        war3 = float(sum(w for y, w in seasons.items() if y <= r.draft_year + 3))
        if seasons:
            debut = min(seasons)
            res = V.surplus_value(seasons, start_season=debut)
            surplus = res.point
        else:
            surplus = 0.0
        out.append((int(r.pick), int(r.draft_year), bool(seasons), surplus, career, war3))
    return pd.DataFrame(out, columns=["pick", "draft_year", "reached_mlb", "surplus_m",
                                      "career_war", "war3"])


def slot_bonus_m(s) -> dict[int, float]:
    """Mean signing bonus ($M) at each pick in ``BONUS_DRAFTS``, pooled
    over the same window as the outcomes."""
    df = pd.DataFrame(s.execute(text(
        "SELECT draft_pick, signing_bonus FROM players"
        " WHERE draft_pick BETWEEN 1 AND :mx AND draft_year BETWEEN :lo AND :hi"
        " AND signing_bonus IS NOT NULL"
    ), {"mx": MAX_PICK, "lo": BONUS_DRAFTS[0], "hi": BONUS_DRAFTS[-1]}).all(),
        columns=["pick", "bonus"])
    out = {}
    for p in range(1, MAX_PICK + 1):
        w = _window(p)
        b = df[(df["pick"] - p).abs() <= w]["bonus"]
        out[p] = float(b.mean() / 1e6) if len(b) else 0.0
    return out


def _power(p, a, b, c):
    return a * np.power(p, -b) + c


def _fit_curve(pick: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares ``a * pick**-b + c`` over players; → fitted mean at
    picks 1..MAX_PICK. Non-increasing for a, b ≥ 0."""
    (a, b, c), _ = curve_fit(_power, pick.astype(float), y.astype(float),
                             p0=(max(float(y[pick <= 3].mean() - y.mean()), 0.1), 0.5,
                                 float(y.mean())),
                             bounds=([0.0, 0.0, -np.inf], [np.inf, 3.0, np.inf]),
                             max_nfev=20000)
    return _power(np.arange(1, MAX_PICK + 1, dtype=float), a, b, c)


def _recentre(x: np.ndarray, target: float) -> np.ndarray:
    """Scale the positive values of ``x`` so its mean is ``target``; zero
    and negative outcomes (busts) are left alone."""
    pos = x > 0
    if not pos.any():
        return x
    k = (target * len(x) - x[~pos].sum()) / x[pos].sum()
    return np.where(pos, x * max(k, 0.0), x)


def _band(x: np.ndarray) -> dict:
    p10, p50, p90 = np.quantile(x, [0.1, 0.5, 0.9])
    return {"p10": round(float(p10), 1), "p50": round(float(p50), 1),
            "p90": round(float(p90), 1), "mean": round(float(x.mean()), 1)}


def _quantiles(x: np.ndarray) -> list[float]:
    return [round(float(v), 1) for v in np.quantile(x, DIST_QUANTILES)]


def pick_values(s, data_through: int) -> dict:
    """The ``/draft-picks`` body: one item per pick 1..MAX_PICK."""
    o = draftee_outcomes(s, data_through)
    bonus = slot_bonus_m(s)
    pk = o["pick"].to_numpy()
    curves = {col: _fit_curve(pk, o[col].to_numpy())
              for col in ("surplus_m", "career_war", "war3", "reached_mlb")}
    items = []
    for p in range(1, MAX_PICK + 1):
        g = o[(o["pick"] - p).abs() <= _window(p)]
        x = {col: _recentre(g[col].to_numpy(),
                            curves[col][p - 1] if col == "surplus_m" else max(curves[col][p - 1], 0.0))
             for col in ("surplus_m", "career_war", "war3")}
        sur = x["surplus_m"] - bonus[p]
        items.append({
            "pick": p,
            "n": int(len(g)),
            "bonus_m": round(bonus[p], 2),
            "p_mlb": round(float(np.clip(curves["reached_mlb"][p - 1], 0, 1)), 3),
            "surplus_m": _band(sur),
            "roc_war": _band(x["career_war"]),
            "war_3yr": _band(x["war3"]),
            "dist": {"roc": _quantiles(x["career_war"]), "war3": _quantiles(x["war3"]),
                     "surplus_m": _quantiles(sur)},
        })
    return {
        "drafts": [DRAFTS[0], DRAFTS[-1]],
        "bonus_drafts": [BONUS_DRAFTS[0], BONUS_DRAFTS[-1]],
        "data_through": data_through,
        "items": items,
    }
