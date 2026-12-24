"""In-season mode: projections while an MLB season is being played (2026-12-24).

Every model here is anchored on *finished* seasons. Between Opening Day and
the season's end the current season is therefore the first **projected**
season, and three things change (``build-snapshot`` does them automatically):

1. **Only what is left counts.** ``remaining`` is the share of the schedule
   still to play (from the standings, else the calendar). Rest-of-career WAR
   and surplus count that share of the current season's draws and salary.
   Next-3-year WAR is a rolling three seasons: the rest of this one, the next
   two, and the matching part of the fourth. Per-season trajectory points
   stay at a full-season pace, so clubs and players compare across dates.
2. **This season's line moves the projection.** The gap between a player's
   wOBA / FIP so far and what his previous three seasons implied is regressed
   by ``c * n / (n + K)`` (n = PA / IP so far), with ``c`` and ``K`` fit per
   horizon by ``scripts/fit_in_season.py``, and added to his played draws as
   runs -> WAR.
3. **The source is MLB StatsAPI** (``seasons`` + ``batting_stats`` /
   ``pitching_stats``, already pulled daily), not FanGraphs, which blocks
   scripted requests. Defense, framing and baserunning so far are not used.

Prospects in the minors need no update here: their 2027 lines already flow
through the prospect features.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from diamond_projections.config import PROJECT_ROOT

PARAMS_PATH = Path(PROJECT_ROOT) / "data" / "validation" / "in_season_update.json"

GAMES = 162
# The regular season ends between Sept 27 and Oct 3 (Oct 5 with makeup games).
SEASON_COMPLETE = (10, 5)
# Calendar fallback when there are no standings: late March to late September.
_CAL_START, _CAL_END = (3, 27), (9, 28)
# Only seasons since StatsAPI lines start here.
FIRST_YEAR = 2005

WOBA_SCALE = 1.2
RUNS_PER_WAR = 10.0
PRIOR_WEIGHTS = (5.0, 4.0, 3.0)      # y-1, y-2, y-3, as in the MLB comp model
FULL_PA, FULL_IP_SP, FULL_IP_RP = 600.0, 170.0, 60.0


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------

def last_complete_season(as_of: date) -> int:
    """Latest season whose regular season is over on ``as_of``."""
    return as_of.year if (as_of.month, as_of.day) >= SEASON_COMPLETE else as_of.year - 1


def calendar_remaining(season: int, as_of: date) -> float:
    start, end = date(season, *_CAL_START), date(season, *_CAL_END)
    return float(np.clip((end - as_of).days / (end - start).days, 0.0, 1.0))


@dataclass
class SeasonProgress:
    """How much of the first projected season is left."""
    season: int
    remaining: float = 1.0
    records: dict = field(default_factory=dict)      # org -> [wins, losses]

    @property
    def active(self) -> bool:
        return self.remaining < 1.0

    def to_meta(self) -> dict | None:
        """``/meta.season_progress``; null before the season's first game."""
        if not self.active:
            return None
        return {"season": self.season, "remaining": round(self.remaining, 4),
                "records": {k: list(v) for k, v in sorted(self.records.items())}}


def season_progress(first: int, as_of: date, standings: pd.DataFrame | None = None) -> SeasonProgress:
    """Progress of season ``first``. ``standings`` has org / season / wins /
    losses; without rows for the season the calendar decides."""
    if as_of < date(first, 3, 1):
        return SeasonProgress(first)
    d = standings if standings is not None else pd.DataFrame()
    d = d[d["season"] == first] if len(d) else d
    if len(d):
        records = {r.org: (int(r.wins), int(r.losses)) for r in d.itertuples(index=False)}
        played = sum(w + lo for w, lo in records.values()) / len(records)
        return SeasonProgress(first, float(np.clip(1.0 - played / GAMES, 0.0, 1.0)), records)
    return SeasonProgress(first, calendar_remaining(first, as_of))


# ---------------------------------------------------------------------------
# Counting only what is left
# ---------------------------------------------------------------------------

def remaining_draws(S: np.ndarray, remaining: float) -> np.ndarray:
    """Draws with the current season cut to the share still to play."""
    if remaining >= 1.0:
        return S
    out = np.array(S, dtype=float, copy=True)
    out[:, 0] *= remaining
    return out


def next3(S: np.ndarray, remaining: float = 1.0) -> np.ndarray:
    """Rolling next three seasons from full-season-pace draws: the rest of
    this one, two full seasons, and the matching part of the fourth. It is
    continuous at both ends (S0..S2 before the season, S1..S3 at its end)."""
    if remaining >= 1.0:
        return S[:, :3].sum(axis=1)
    return remaining * S[:, 0] + S[:, 1] + S[:, 2] + (1.0 - remaining) * S[:, 3]


# ---------------------------------------------------------------------------
# This season's lines (StatsAPI, MLB level)
# ---------------------------------------------------------------------------

BAT_SQL = """
select p.mlb_id as mlbam_id, s.year, sum(b.pa) pa, sum(coalesce(b.hits,0)) h,
  sum(coalesce(b.doubles,0)) d2, sum(coalesce(b.triples,0)) d3, sum(coalesce(b.home_runs,0)) hr,
  sum(coalesce(b.walks,0)) bb, sum(coalesce(b.hbp,0)) hbp
from seasons s join batting_stats b on b.season_id = s.id join players p on p.id = s.player_id
where s.level = 'MLB' and b.pa > 0 and p.mlb_id is not null and s.year between {lo} and {hi}
group by p.mlb_id, s.year"""
PIT_SQL = """
select p.mlb_id as mlbam_id, s.year, sum(b.ip) ip, sum(coalesce(b.home_runs_allowed,0)) hr,
  sum(coalesce(b.walks,0)) bb, sum(coalesce(b.strikeouts,0)) k, sum(coalesce(b.hits_allowed,0)) h,
  sum(coalesce(b.games_pitched,0)) g, sum(coalesce(b.games_started,0)) gs
from seasons s join pitching_stats b on b.season_id = s.id join players p on p.id = s.player_id
where s.level = 'MLB' and b.ip > 0 and p.mlb_id is not null and s.year between {lo} and {hi}
group by p.mlb_id, s.year"""


def woba_points(d) -> pd.Series:
    """wOBA numerator (the project's weights) from a counting line."""
    from diamond_projections.metrics import WOBA_WEIGHTS as W

    singles = d["h"] - d["d2"] - d["d3"] - d["hr"]
    return (W["bb"] * d["bb"] + W["hbp"] * d["hbp"] + W["single"] * singles + W["double"] * d["d2"]
            + W["triple"] * d["d3"] + W["hr"] * d["hr"])


def fip_points(d) -> pd.Series:
    """FIP numerator (13 HR + 3 BB - 2 K); no constant, it cancels."""
    return 13.0 * d["hr"] + 3.0 * d["bb"] - 2.0 * d["k"]


def load_lines(con, player_type: str, lo: int, hi: int) -> pd.DataFrame:
    """MLB lines per (mlbam_id, year): ``n`` (PA / IP), ``pts`` (rate
    numerator) and ``rel``, the rate minus that season's league rate."""
    sql = BAT_SQL if player_type == "hitter" else PIT_SQL
    d = pd.read_sql(sql.format(lo=int(lo), hi=int(hi)), con)
    if d.empty:
        return d.assign(n=[], pts=[], rel=[])
    d["n"] = d["pa" if player_type == "hitter" else "ip"].astype(float)
    d["pts"] = (woba_points(d) if player_type == "hitter" else fip_points(d)).astype(float)
    g = d.groupby("year")
    d["rel"] = d["pts"] / d["n"] - d["year"].map(g["pts"].sum() / g["n"].sum())
    return d


# ---------------------------------------------------------------------------
# The update
# ---------------------------------------------------------------------------

@dataclass
class UpdateParams:
    """Fit by ``scripts/fit_in_season.py``. ``mean`` / ``regress`` define the
    expected rate (relative to league); ``horizons`` holds {c, K} for the
    rest of this season, then +1, +2, +3 (later seasons reuse the last).
    ``war_scale`` is what a season's WAR shift is multiplied by, per season
    ahead: a hot or cold start fades with time (the last value carries on)."""
    mean: float
    regress: float
    horizons: list
    war_scale: list = field(default_factory=lambda: [1.0])

    def scale(self, k: int) -> float:
        return float(self.war_scale[min(k, len(self.war_scale) - 1)])

    def share(self, n: float, k: int) -> float:
        h = self.horizons[min(k, len(self.horizons) - 1)]
        return float(h["c"] * n / (n + h["K"])) if n > 0 else 0.0


def load_params(path: Path | None = None) -> dict[str, UpdateParams]:
    d = json.loads(Path(path or PARAMS_PATH).read_text())
    return {pt: UpdateParams(d[pt]["mean"], d[pt]["regress"], d[pt]["horizons"], d[pt]["war_scale"])
            for pt in ("hitter", "pitcher")}


def expected_rate(history: dict[int, tuple[float, float]], season: int, p: UpdateParams) -> float:
    """Expected league-relative rate from the three seasons before
    ``season`` ({year: (n, rel)}), regressed toward ``p.mean``."""
    num, den = p.regress * p.mean, p.regress
    for w, y in zip(PRIOR_WEIGHTS, (season - 1, season - 2, season - 3)):
        if y in history:
            n, rel = history[y]
            num += w * n * rel
            den += w * n
    return num / den


def full_volume(player_type: str, starter_share: float = 1.0) -> float:
    if player_type == "hitter":
        return FULL_PA
    return FULL_IP_RP + (FULL_IP_SP - FULL_IP_RP) * float(np.clip(starter_share, 0.0, 1.0))


def expected_volume(player_type: str, history: dict, season: int, n: float, elapsed: float,
                    starter_share: float = 1.0) -> float:
    """PA / IP a full season of his playing time is worth: the larger of last
    season's and this season's pace, capped at a full-time role."""
    last = history.get(season - 1, (0.0, 0.0))[0]
    pace = n / elapsed if elapsed > 0.05 else 0.0
    return float(min(max(last, pace), full_volume(player_type, starter_share)))


def war_shift(player_type: str, gap: float, volume: float) -> float:
    """WAR per season for a rate gap over ``volume`` PA / IP."""
    runs = gap / WOBA_SCALE * volume if player_type == "hitter" else -gap / 9.0 * volume
    return float(runs / RUNS_PER_WAR)


def season_update(player_type: str, line: dict, history: dict, season: int, elapsed: float,
                  params: UpdateParams, horizon: int) -> dict:
    """{expected, observed, shift[horizon]} from this season's line
    ({n, rel, starter_share})."""
    exp = expected_rate(history, season, params)
    gap = line["rel"] - exp
    vol = expected_volume(player_type, history, season, line["n"], elapsed,
                          line.get("starter_share", 1.0))
    shift = np.array([params.scale(k) * war_shift(player_type, params.share(line["n"], k) * gap, vol)
                      for k in range(horizon)])
    return {"n": line["n"], "expected": exp, "observed": line["rel"], "shift": shift}


def apply_shift(S: np.ndarray, PL: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Add the per-season shift to draws in which he plays."""
    return S + np.asarray(shift)[None, : S.shape[1]] * (np.asarray(PL) > 0)
