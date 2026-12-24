"""Phase 2 snapshot writer: one complete ranking run → the snapshot tables.

``build_snapshot()`` (CLI: ``diamond build-snapshot``) projects every
current player through ``trajectory`` and writes one ``projection_snapshots``
row plus its ``player_projections`` / ``player_trajectory_points`` /
``player_comps`` rows in a single transaction, flipping ``is_current``
atomically. The Phase 4 API serves these tables verbatim; field semantics
follow ``web/API_CONTRACT.md``.

Population (``build_population``)
---------------------------------
* every player in the Streamlit prospect table (``app_data``: young players,
  rookie-eligible or ≤3 years since debut, age ≤ 27, recent activity),
* plus every player with an MLB season (FanGraphs) in 2025-2026,
* plus every player with a ``contracts`` row.

Excluded (counted in ``meta_json.population_exclusions``):
* ``presumed_retired``: not in the prospect table, last MLB season 2025, no
  2026 MLB or MiLB season, no contract season ≥ 2027. (There is no
  retirement feed; this is the documented proxy.)
* ``no_projection_inputs``: a contract row but no MLB history in the last
  6 seasons and no prospect feature row (e.g. unsigned-stat international
  signings).
* ``no_draws``: neither source produced a trajectory.
``type_mismatch_kept_prospect`` is informational: the player is kept,
prospect-routed, because his prospect-table side differs from his
dominant MLB side. ``two_way`` is informational too: MLB-routed players
with a recent ≥100 PA / ≥20 IP season, projected on both sides with the
draws added (``combine_sides``); RoC, next-3 and surplus include both.
"""

from __future__ import annotations

import json
import logging
import zlib
import time
import unicodedata
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import text

from diamond_projections import in_season as IS
from diamond_projections import market as MK
from diamond_projections import pick_value as PV
from diamond_projections import player_stats
from diamond_projections import trajectory as T
from diamond_projections import value as V
from diamond_projections.mlb_features import HORIZON, RETIRED_GAP, classify_players

logger = logging.getLogger(__name__)

MODEL_VERSION = "4.3.0"
API_VERSION = "v1"
WAR_RATE_M = V.DOLLARS_PER_WAR / 1e6
COMPS_STORED = 30
MAX_AGE = 42
# Two-way: a season in the last TWO_WAY_LOOKBACK + 1 with both of these.
# The IP floor keeps out position players who throw mop-up innings.
TWO_WAY_MIN_PA = 100
TWO_WAY_MIN_IP = 20.0
TWO_WAY_LOOKBACK = 2


def two_way_players(bat: pd.DataFrame, pit: pd.DataFrame, data_through: int) -> set[int]:
    """MLBAM ids with a recent season of real MLB time on both sides."""
    lo = data_through - TWO_WAY_LOOKBACK
    b = bat[(bat["year"] >= lo) & (bat["year"] <= data_through)].dropna(subset=["mlbam_id"])
    p = pit[(pit["year"] >= lo) & (pit["year"] <= data_through)].dropna(subset=["mlbam_id"])
    b = b.groupby(["mlbam_id", "year"])["pa"].sum().reset_index()
    p = p.groupby(["mlbam_id", "year"])["ip"].sum().reset_index()
    m = b.merge(p, on=["mlbam_id", "year"])
    m = m[(m["pa"] >= TWO_WAY_MIN_PA) & (m["ip"] >= TWO_WAY_MIN_IP)]
    return {int(x) for x in m["mlbam_id"]}


def combine_sides(main: tuple, off: tuple) -> tuple:
    """Add a two-way player's other side, season by season.

    The two sides' draws are independent samples, so adding them row by row
    pairs them at random (no assumed correlation between hitting and
    pitching). ``played`` is either side playing.
    """
    (S, PL), (So, PLo) = main, off
    return S + So, np.maximum(PL, PLo)


def _views(draws: dict, remaining: float) -> dict:
    return {name: {"roc_war": T.band(IS.remaining_draws(S, remaining).sum(axis=1)),
                   "war_3yr": T.band(IS.next3(S, remaining))}
            for name, (S, _) in draws.items()}


def side_views(sides: dict, remaining: float = 1.0) -> dict:
    """Per-side RoC / next-3 bands for the detail panel."""
    return _views(sides, remaining)


REAL_MLBAM_MAX = 5_000_000      # synthetic amateur ids start at 9.5M
ROOKIE_AB, ROOKIE_IP = 130, 50.0

TEAMS = [
    ("angels", "LAA", "Los Angeles Angels"), ("astros", "HOU", "Houston Astros"),
    ("athletics", "ATH", "Athletics"), ("blue-jays", "TOR", "Toronto Blue Jays"),
    ("braves", "ATL", "Atlanta Braves"), ("brewers", "MIL", "Milwaukee Brewers"),
    ("cardinals", "STL", "St. Louis Cardinals"), ("cubs", "CHC", "Chicago Cubs"),
    ("diamondbacks", "ARI", "Arizona Diamondbacks"), ("dodgers", "LAD", "Los Angeles Dodgers"),
    ("giants", "SF", "San Francisco Giants"), ("guardians", "CLE", "Cleveland Guardians"),
    ("mariners", "SEA", "Seattle Mariners"), ("marlins", "MIA", "Miami Marlins"),
    ("mets", "NYM", "New York Mets"), ("nationals", "WSH", "Washington Nationals"),
    ("orioles", "BAL", "Baltimore Orioles"), ("padres", "SD", "San Diego Padres"),
    ("phillies", "PHI", "Philadelphia Phillies"), ("pirates", "PIT", "Pittsburgh Pirates"),
    ("rangers", "TEX", "Texas Rangers"), ("rays", "TB", "Tampa Bay Rays"),
    ("red-sox", "BOS", "Boston Red Sox"), ("reds", "CIN", "Cincinnati Reds"),
    ("rockies", "COL", "Colorado Rockies"), ("royals", "KC", "Kansas City Royals"),
    ("tigers", "DET", "Detroit Tigers"), ("twins", "MIN", "Minnesota Twins"),
    ("white-sox", "CWS", "Chicago White Sox"), ("yankees", "NYY", "New York Yankees"),
]
SLUG_TO_ABBR = {s: a for s, a, _ in TEAMS}
NAME_TO_ABBR = {n: a for _, a, n in TEAMS}
NAME_TO_ABBR.update({"Oakland Athletics": "ATH", "Cleveland Indians": "CLE"})
ABBR_TO_NAME = {a: n for _, a, n in TEAMS}

OPTION_LABEL = {V.STATUS_CLUB_OPTION: "club option", V.STATUS_PLAYER_OPTION: "player option",
                V.STATUS_MUTUAL_OPTION: "mutual option", V.STATUS_VESTING_OPTION: "vesting option"}
COUNTED = {"guaranteed", "controlled", "exercised", "stays"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def player_key(mlbam, player_id) -> str:
    if mlbam is not None and not pd.isna(mlbam) and 0 < int(mlbam) < REAL_MLBAM_MAX:
        return f"m{int(mlbam)}"
    return f"p{int(player_id)}"


def name_search(name: str) -> str:
    s = unicodedata.normalize("NFKD", name or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def season_age(birth: date | None, season: int, fallback: float | None = None) -> int | None:
    if birth is not None:
        return season - birth.year - (1 if (birth.month, birth.day) > (6, 30) else 0)
    return None if fallback is None else int(round(fallback))


def service_display(dec: float) -> dict:
    dec = max(0.0, float(dec or 0.0))
    years = int(dec)
    days = int(round((dec - years) * V.SERVICE_DAYS_PER_YEAR))
    if days >= V.SERVICE_DAYS_PER_YEAR:
        years, days = years + 1, 0
    return {"years": years, "days": days,
            "decimal": round(years + days / V.SERVICE_DAYS_PER_YEAR, 3),
            "display": f"{years}.{days:03d}"}


def estimate_service_days(bat_rows: pd.DataFrame, pit_rows: pd.DataFrame) -> float:
    """Service-time estimate (decimal years) from MLB volume, for players
    with no RosterResource row. Per season a fraction of 172 days:
    hitters max(PA/550, G/140), pitchers max(IP/160, G/60, GS/30), capped
    at 1. Bench players and September call-ups are approximated."""
    frac: dict[int, float] = {}
    for _, r in bat_rows.iterrows():
        f = max((r["pa"] or 0) / 550.0, (r["g"] or 0) / 140.0)
        frac[r["year"]] = max(frac.get(r["year"], 0.0), f)
    for _, r in pit_rows.iterrows():
        f = max((r["ip"] or 0) / 160.0, (r["g"] or 0) / 60.0, (r["gs"] or 0) / 30.0)
        frac[r["year"]] = max(frac.get(r["year"], 0.0), f)
    days = sum(round(V.SERVICE_DAYS_PER_YEAR * min(1.0, f)) for f in frac.values())
    return days // V.SERVICE_DAYS_PER_YEAR + (days % V.SERVICE_DAYS_PER_YEAR) / V.SERVICE_DAYS_PER_YEAR


def map_level(level: str | None, league: str | None) -> str:
    level = level if isinstance(level, str) else ""
    league = league if isinstance(league, str) else ""
    lv = level.strip()
    if lv in ("MLB", "AAA", "AA", "A+", "A"):
        return lv
    if lv == "Rookie":
        return "DSL" if "dominican" in (league or "").lower() else "CPX"
    return "CPX"   # College / unknown: entry level (no enum value for amateur)


MIN_POSITION_PA = 100  # latest MLB season must clear this to set a hitter's position


def latest_mlb_position(brows: pd.DataFrame) -> str | None:
    """FG position of the latest MLB season, or None below ``MIN_POSITION_PA``.

    A short call-up's position is noise (De Paula 2026: 11 games at DH, a
    career CF); the caller then falls back to the MiLB / roster position.
    """
    if not len(brows):
        return None
    last = brows.sort_values("year").iloc[-1]
    return last["position"] if float(last["pa"] or 0) >= MIN_POSITION_PA else None


def hitter_position(raw: str | None, primary: str | None) -> str:
    valid = {"C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"}
    first = str(raw or "").split("/")[0].upper()
    if first in valid:
        return first
    prim = str(primary or "").upper()
    if prim in valid:
        return prim
    if first == "OF" or prim == "OF":
        return "LF"   # generic OF: no slot info
    if first in ("IF", "UT") or prim in ("IF", "UT"):
        return "2B"
    return "DH"


# ---------------------------------------------------------------------------
# Contract fields + surplus
# ---------------------------------------------------------------------------

def contract_fields(rows: list[V.ContractYear], first_season: int) -> dict:
    fut = [c for c in rows if c.season >= first_season]
    guar = [c for c in fut if c.status == V.STATUS_GUARANTEED]
    opts = []
    for c in fut:
        if c.status in OPTION_LABEL:
            s = f"{c.season} {OPTION_LABEL[c.status]}"
            if c.salary is not None:
                s += f" ${c.salary / 1e6:.1f}M"
            if c.buyout:
                s += f" (${c.buyout / 1e6:.1f}M buyout)"
            opts.append(s)
        elif c.status == V.STATUS_OPT_OUT:
            opts.append(f"{c.season} opt-out")
    first_opt = next((c for c in fut if c.status in OPTION_LABEL), None)
    def cash(c):
        return c.nominal_salary if c.nominal_salary is not None else (c.salary or 0.0)

    buyout = first_opt.buyout if first_opt else 0.0
    guaranteed = sum(cash(c) for c in guar) + buyout
    deferred = any(c.nominal_salary is not None for c in guar)
    guaranteed_pv = sum(c.salary or 0.0 for c in guar) + buyout
    fa = next((c.season for c in fut if c.status == V.STATUS_FREE_AGENT), None)
    if fa is None and fut:
        fa = max(c.season for c in fut) + 1
    nxt = next((c for c in fut if c.season == first_season), None)
    if nxt is None:
        status = "free_agent"
    elif nxt.status == V.STATUS_ARB:
        status = "arb"
    elif nxt.status == V.STATUS_PRE_ARB:
        status = "pre_arb"
    elif nxt.status == V.STATUS_FREE_AGENT:
        status = "free_agent"
    else:
        status = "guaranteed"
    return {
        "status": status,
        "guaranteed_remaining_m": round(guaranteed / 1e6, 2),
        "guaranteed_through": max(c.season for c in guar) if guar else None,
        "aav_m": round(float(np.mean([cash(c) for c in guar])) / 1e6, 2) if guar else None,
        # Present value of the remaining guarantee, only for deals that
        # defer money; surplus uses these figures as the cost.
        "guaranteed_remaining_pv_m": round(guaranteed_pv / 1e6, 2) if deferred else None,
        "fa_eligible_season": None if status == "free_agent" else fa,
        "options": opts,
    }


def _empty_surplus(first_season: int) -> dict:
    z = {"p10": 0.0, "p50": 0.0, "p90": 0.0, "mean": 0.0}
    return {"horizon_war": dict(z), "value_m": dict(z), "cost_m": 0.0, "surplus_m": dict(z),
            "horizon_through": first_season - 1, "war_dollar_rate_m": WAR_RATE_M,
            "by_season": []}


def _surplus_group(S: np.ndarray, first_season: int, contract, start: int,
                   service: float, by_season: list | None = None,
                   remaining: float = 1.0) -> tuple[np.ndarray, np.ndarray, int | None, int | None]:
    """→ (surplus $M per draw, horizon WAR per draw, horizon_through, fa season).
    ``by_season``, when given, receives the per-season breakdown."""
    war = {first_season + k: S[:, k] for k in range(S.shape[1])}
    res = V.surplus_value(war, contract or None, start_season=start, service_years=service,
                          underway=(first_season, remaining) if remaining < 1.0 else None)
    if by_season is not None:
        by_season.extend(res.by_season)
    counted = sorted(b.season for b in res.by_season if b.decision in COUNTED)
    idx = [s - first_season for s in counted if 0 <= s - first_season < S.shape[1]]
    hw = S[:, idx].sum(axis=1) if idx else np.zeros(len(S))
    samples = res.samples_m if res.samples_m is not None else np.zeros(len(S))
    if len(samples) != len(S):
        samples = np.full(len(S), float(samples[0]))
    fa = None
    if not contract:
        sched = V.default_control_schedule(start, service)
        fa = next(c.season for c in sched if c.status == V.STATUS_FREE_AGENT)
    return samples, hw, (max(counted) if counted else None), fa


def surplus_for(S: np.ndarray, PL: np.ndarray, first_season: int,
                contract: list[V.ContractYear], *, modeled_control: bool,
                service: float, remaining: float = 1.0) -> tuple[dict, int | None]:
    """SurplusBreakdown dict and (for modeled control) the FA season.

    ``remaining`` < 1 (season underway): the first season counts that share
    of its WAR and salary; its row also carries ``full_cost_m``, the
    full-season salary, for payrolls.

    * contract rows → ``surplus_value`` on all draws at once.
    * ``modeled_control`` (minor-leaguer without a contract row): draws are
      grouped by their MLB debut season (first season with an MLB line) and
      each group is valued with ``default_control_schedule(debut, service)``;
      never-debut draws cost and earn nothing. ``horizon_through`` / FA
      season are reported for the median debut draw.
    * otherwise (free agent): empty horizon.
    """
    n = len(S)
    S = IS.remaining_draws(S, remaining)
    if contract:
        fut = [c for c in contract if c.season >= first_season]
        if not fut:
            return _empty_surplus(first_season), None
        seasons: list = []
        sur, hw, through, _ = _surplus_group(S, first_season, fut, first_season, service, seasons,
                                             remaining)
        fa_season = None
    elif modeled_control:
        debut = np.where(PL.any(axis=1), PL.argmax(axis=1), -1)
        sur = np.zeros(n)
        hw = np.zeros(n)
        info = {}
        for d in np.unique(debut[debut >= 0]):
            m = debut == d
            s, h, thr, fa = _surplus_group(S[m], first_season, [], first_season + int(d), service,
                                        remaining=remaining)
            sur[m], hw[m] = s, h
            info[int(d)] = (thr, fa)
        if not info:
            return _empty_surplus(first_season), None
        med = int(np.median(debut[debut >= 0]))
        med = min(info, key=lambda d: abs(d - med))
        through, fa_season = info[med]
    else:
        return _empty_surplus(first_season), None
    value = hw * WAR_RATE_M
    cost = float(value.mean() - sur.mean())
    out = {"horizon_war": T.band(hw), "value_m": T.band(value, 2),
           "cost_m": round(cost, 2), "surplus_m": T.band(sur, 2),
           "horizon_through": int(through) if through is not None else first_season - 1,
           "war_dollar_rate_m": WAR_RATE_M,
           "by_season": [season_row(b) for b in seasons] if contract else [],
           "_samples": sur}
    if remaining < 1.0:
        full = {c.season: c for c in contract}.get(first_season)
        for b in out["by_season"]:
            if b["season"] == first_season:
                known = full is not None and full.salary is not None
                b["full_cost_m"] = round(full.salary / 1e6 if known
                                         else b["cost_m"] / max(remaining, 0.05), 2)
    return out, fa_season


def season_row(b) -> dict:
    """A ``value.SeasonSurplus`` as served (``surplus.by_season``), $M."""
    return {"season": int(b.season), "status": b.status, "decision": b.decision,
            "war": round(b.war_mean, 2), "value_m": round(b.value_mean_usd / 1e6, 2),
            "cost_m": round(b.cost_mean_usd / 1e6, 2),
            "surplus_m": round(b.surplus_mean_usd / 1e6, 2)}


# Distribution summary served in ``detail_json.dist``: 50 evenly spaced
# quantiles (1%..99%) of RoC, next-3 and surplus. Enough for the trade
# page's win probability (players are drawn independently), ~1 KB a player.
DIST_QUANTILES = np.linspace(0.01, 0.99, 50)


def dist_summary(roc: np.ndarray, war3: np.ndarray, surplus: np.ndarray) -> dict:
    q = lambda x: [round(float(v), 1) for v in np.quantile(x, DIST_QUANTILES)]  # noqa: E731
    return {"roc": q(roc), "war3": q(war3), "surplus_m": q(surplus)}


def qo_one_club(inp: "Inputs", mlbam) -> bool | None:
    """True if his latest-season MLB line is with a single club (QO rule)."""
    if mlbam is None:
        return None
    rows = pd.concat([inp.bat[inp.bat["mlbam_id"] == mlbam], inp.pit[inp.pit["mlbam_id"] == mlbam]])
    rows = rows[rows["year"] == inp.data_through]
    if rows.empty:
        return None
    return not rows["team"].astype(str).str.contains("Tms").any()


def qo_eligible(inp: "Inputs", mlbam) -> bool | None:
    """QO candidate: one club all season and no QO received before."""
    if mlbam is not None and inp.qo.get(int(mlbam)):
        return False
    return qo_one_club(inp, mlbam)


def rule5_first_eligible(signed_year: int | None, age_at_signing: float | None) -> int | None:
    """First December Rule 5 draft a player is eligible for: four drafts
    after signing if he signed at 18 or younger, three if 19 or older."""
    if signed_year is None:
        return None
    young = age_at_signing is None or age_at_signing < 19
    return int(signed_year) + (4 if young else 3)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

class Inputs:
    """Everything the snapshot needs from the DB, loaded once."""

    def __init__(self, engine, data_through: int):
        from diamond_projections.mlb_features import load_fg_tables, load_side_tables

        self.data_through = data_through
        self.bat, self.pit = load_fg_tables(engine)
        # Finished seasons only: a season being played is projected, and its
        # lines reach the projections through ``in_season``.
        self.bat = self.bat[self.bat["year"] <= data_through].reset_index(drop=True)
        self.pit = self.pit[self.pit["year"] <= data_through].reset_index(drop=True)
        self.progress = IS.SeasonProgress(data_through + 1)
        self.this_season: dict = {}
        self.side = load_side_tables(engine)
        self.players = pd.read_sql(
            "select id, mlb_id, name_full, birth_date, height_inches, weight_lbs, bats, "
            "throws, draft_year, draft_round, draft_pick, country, primary_position "
            "from players", engine)
        self.players["birth_date"] = pd.to_datetime(self.players["birth_date"]).dt.date
        self.by_pid = self.players.set_index("id")
        self.mlbam_to_pid = dict(zip(self.players["mlb_id"], self.players["id"]))
        self.pid_to_mlbam = dict(zip(self.players["id"], self.players["mlb_id"]))
        self.contracts = pd.read_sql("select * from contracts", engine)
        # Offseason roster moves (signings, trades, releases, retirements)
        # since Sept 1 of the season just played; one latest move per player.
        from diamond_projections.transaction_ingest import latest_moves
        try:
            tx = pd.read_sql("select * from transactions where date >= :d", engine,
                             params={"d": f"{data_through}-09-01"})
        except Exception:  # noqa: BLE001 — table absent before the migration
            tx = pd.DataFrame()
        self.moves = latest_moves(tx)
        from diamond_projections.transaction_ingest import availability
        self.available = availability(tx)
        # Qualifying offers received (hand-kept list; a player gets one once).
        from diamond_projections import qualifying_offers as QO
        self.qo = QO.load()
        # Minor-league options (every optional assignment since 2010) and the
        # current 40-man rosters; both empty before their tables exist.
        from diamond_projections.transaction_ingest import option_years
        try:
            otx = pd.read_sql(
                "select tx_id, mlbam_id, date, effective_date, type_code from transactions "
                "where mlbam_id in (select mlbam_id from transactions where type_code = 'OPT')",
                engine)
        except Exception:  # noqa: BLE001 — table absent before the migration
            otx = pd.DataFrame()
        self.option_years = option_years(otx)
        try:
            r40 = pd.read_sql("select mlbam_id, org, as_of from roster_40man", engine)
        except Exception:  # noqa: BLE001 — table absent before the migration
            r40 = pd.DataFrame(columns=["mlbam_id", "org", "as_of"])
        self.forty_man_as_of = str(r40["as_of"].max())[:10] if len(r40) else ""
        self.forty_man = {int(m): o for m, o in zip(r40["mlbam_id"], r40["org"])}
        # Market AAV curve for free agents (market.py), fit on saved FA deals.
        with engine.connect() as con:
            self.market, self.market_war = MK.market_model(con)
        self.seasons = pd.read_sql(
            "select id, player_id, year, level, league, team, org, position, updated_at from seasons "
            f"where year >= {data_through - 6}", engine)
        self.mlb_ab = dict(pd.read_sql(
            "select s.player_id, sum(b.ab) ab from seasons s join batting_stats b "
            "on b.season_id = s.id where s.level = 'MLB' group by s.player_id",
            engine).values)
        # First pro season per player: the signing-year stand-in for
        # international signees (Rule 5 eligibility).
        self.first_pro = dict(pd.read_sql(
            "select player_id, min(year) y from seasons group by player_id", engine).values)
        self.fg_class = classify_players(self.bat, self.pit)
        self.hist = T.FGHistory(self.bat, self.pit, data_through)
        self.bat_by = {k: g for k, g in self.bat.dropna(subset=["mlbam_id"]).groupby("mlbam_id")}
        self.pit_by = {k: g for k, g in self.pit.dropna(subset=["mlbam_id"]).groupby("mlbam_id")}
        from diamond_projections.app_data import load_team_parent_map
        try:
            self.parent_map = load_team_parent_map()
        except Exception:  # noqa: BLE001
            self.parent_map = {}

    def load_season(self, engine, as_of: date) -> None:
        """Season underway: how much is left, and each player's line so far."""
        first = self.data_through + 1
        try:
            st = pd.read_sql("select org, season, wins, losses from mlb_standings", engine)
        except Exception:  # noqa: BLE001 — table absent before its migration
            st = pd.DataFrame()
        self.progress = IS.season_progress(first, as_of, st)
        if not self.progress.active:
            return
        self.update_params = IS.load_params()
        with engine.connect() as con:
            for pt in ("hitter", "pitcher"):
                d = IS.load_lines(con, pt, first - 3, first)
                hist: dict = {}
                cur: dict = {}
                for r in d.to_dict("records"):
                    mid = int(r["mlbam_id"])
                    if int(r["year"]) == first:
                        cur[mid] = {"n": r["n"], "rel": r["rel"], "rate": r["pts"] / r["n"],
                                    "starter_share": (r["gs"] / r["g"] if r.get("g") else 0.0)
                                    if pt == "pitcher" else 1.0}
                    else:
                        hist.setdefault(mid, {})[int(r["year"])] = (r["n"], r["rel"])
                self.this_season[pt] = (cur, hist)

    def season_update(self, player_type: str, mlbam) -> dict | None:
        """``in_season.season_update`` for a player with a line this season."""
        if mlbam is None or player_type not in self.this_season:
            return None
        cur, hist = self.this_season[player_type]
        line = cur.get(int(mlbam))
        if line is None:
            return None
        u = IS.season_update(player_type, line, hist.get(int(mlbam), {}), self.progress.season,
                             1.0 - self.progress.remaining, self.update_params[player_type], HORIZON)
        return {**u, "rate": line["rate"]}

    def deferral_note(self, mlbam) -> str | None:
        if mlbam is None or pd.isna(mlbam) or "deferral_note" not in self.contracts:
            return None
        d = self.contracts[(self.contracts["mlb_id"] == int(mlbam))
                           & self.contracts["deferral_note"].notna()]
        return None if d.empty else str(d.sort_values("season").iloc[-1]["deferral_note"])

    def incentive_note(self, mlbam) -> str | None:
        if mlbam is None or pd.isna(mlbam) or "incentive_note" not in self.contracts:
            return None
        d = self.contracts[(self.contracts["mlb_id"] == int(mlbam))
                           & self.contracts["incentive_note"].notna()]
        return None if d.empty else str(d.sort_values("season").iloc[-1]["incentive_note"])

    def contract_rows(self, mlbam) -> list[V.ContractYear]:
        if mlbam is None or pd.isna(mlbam):
            return []
        d = self.contracts[self.contracts["mlb_id"] == int(mlbam)]
        out: dict[int, V.ContractYear] = {}
        for _, c in d.sort_values(["season", "fg_contract_id"],
                                  ascending=[True, False]).iterrows():
            if c["season"] in out:
                continue
            salary = None if pd.isna(c["salary"]) else float(c["salary"])
            nominal = None
            cbt = c.get("cbt_hit")
            if (isinstance(c.get("deferral_note"), str) and salary is not None
                    and cbt is not None and not pd.isna(cbt)
                    and c["status"] == V.STATUS_GUARANTEED):
                # Deferred deal: surplus costs the present value (CBT hit).
                nominal, salary = salary, float(cbt)
            out[int(c["season"])] = V.ContractYear(
                season=int(c["season"]), status=c["status"], salary=salary,
                buyout=0.0 if pd.isna(c["option_buyout"]) else float(c["option_buyout"]),
                arb_year=None if pd.isna(c["arb_year"]) else int(c["arb_year"]),
                nominal_salary=nominal)
        return [out[s] for s in sorted(out)]


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------

def build_population(inp: Inputs, prospects: pd.DataFrame, feats: dict) -> tuple[pd.DataFrame, dict]:
    """One row per player with routing inputs; plus exclusion counts."""
    dt = inp.data_through
    fg = inp.fg_class.dropna(subset=["mlbam_id"]).copy()
    fg["mlbam_id"] = fg["mlbam_id"].astype(int)
    fg = fg.drop_duplicates("mlbam_id")
    yrs = pd.concat([inp.bat[["mlbam_id", "year"]], inp.pit[["mlbam_id", "year"]]]).dropna()
    last_mlb = yrs.groupby("mlbam_id")["year"].max().astype(int).to_dict()
    recent = {int(m) for m, y in last_mlb.items() if y >= dt - 1}
    con = inp.contracts
    con_any = set(con["mlb_id"].astype(int))
    con_future = set(con.loc[con["season"] > dt, "mlb_id"].astype(int))
    milb_now = set(inp.seasons.loc[(inp.seasons["year"] >= dt)
                                   & (inp.seasons["level"] != "MLB"), "player_id"])

    rows: dict[str, dict] = {}
    excl = {"presumed_retired": 0, "no_projection_inputs": 0, "type_mismatch_kept_prospect": 0}
    two_way = two_way_players(inp.bat, inp.pit, dt)
    for _, r in prospects.iterrows():
        pid = int(r["player_id"])
        mlbam = inp.pid_to_mlbam.get(pid)
        key = player_key(mlbam, pid)
        rows[key] = {"key": key, "player_id": pid,
                     "mlbam": int(mlbam) if mlbam is not None and int(mlbam) < REAL_MLBAM_MAX else None,
                     "player_type": r["player_type"], "in_prospect_table": True,
                     "routing": "prospect"}
    fg_type = dict(zip(fg["mlbam_id"], fg["player_type"]))
    for mlbam in sorted(recent | con_any):
        pid = inp.mlbam_to_pid.get(mlbam)
        key = player_key(mlbam, pid)
        if key in rows:
            rows[key]["mlb_type"] = fg_type.get(mlbam)
            if fg_type.get(mlbam) not in (None, rows[key]["player_type"]):
                # Prospect-table side differs from the dominant MLB side; the
                # player stays prospect-routed (no same-side MLB query row).
                excl["type_mismatch_kept_prospect"] += 1
            continue
        lm = last_mlb.get(mlbam)
        active = (lm == dt) or (mlbam in con_future) or (pid is not None and pid in milb_now)
        if not active:
            excl["presumed_retired"] += 1
            continue
        t = fg_type.get(mlbam)
        if t is not None and lm is not None and lm >= dt - 6:
            rows[key] = {"key": key, "player_id": pid, "mlbam": mlbam, "player_type": t,
                         "in_prospect_table": False, "routing": "mlb", "mlb_type": t,
                         "two_way": mlbam in two_way}
            continue
        # Contract row, no recent MLB line: try the prospect features.
        hit = None
        if pid is not None:
            for pt in ("hitter", "pitcher"):
                f = feats[pt]
                if (f["player_id"] == pid).any():
                    hit = pt
                    break
        if hit is None:
            excl["no_projection_inputs"] += 1
            continue
        rows[key] = {"key": key, "player_id": pid, "mlbam": mlbam, "player_type": hit,
                     "in_prospect_table": False, "routing": "prospect_outside_table"}
    # Retirements from the transactions feed (a real signal; the
    # presumed_retired rule above is only a proxy).
    retired = {k for k, r in rows.items()
               if r.get("mlbam") is not None
               and inp.moves.get(int(r["mlbam"]), {}).get("kind") == "retired"}
    for k in retired:
        del rows[k]
    excl["retired"] = len(retired)
    df = pd.DataFrame(rows.values())
    if "two_way" not in df:
        df["two_way"] = False
    df["two_way"] = df["two_way"].fillna(False).astype(bool)
    excl["two_way"] = int(df["two_way"].sum())
    return df, excl


# ---------------------------------------------------------------------------
# Comps
# ---------------------------------------------------------------------------

def _fg_span(inp: Inputs, mlbam) -> tuple[int | None, int | None]:
    yrs = []
    for d in (inp.bat_by, inp.pit_by):
        g = d.get(mlbam)
        if g is not None:
            yrs += list(g["year"])
    if not yrs:
        return None, None
    last = int(max(yrs))
    return int(min(yrs)), (None if last > inp.data_through - RETIRED_GAP else last)


def one_per_player(comps: list[dict]) -> list[dict]:
    """One row per comp player: the models match player-seasons, so a star can
    match several times. Keeps his most similar season (``comps`` is sorted)
    and adds up his weight. Display only; the draws use every match."""
    best: dict[str, dict] = {}
    for c in comps:
        if c["comp_key"] in best:
            best[c["comp_key"]]["weight"] = round(best[c["comp_key"]]["weight"] + c["weight"], 5)
        else:
            best[c["comp_key"]] = dict(c)
    return list(best.values())


def prospect_comps(proj: dict, row: pd.Series, inp: Inputs, pid_to_draft: dict,
                   player_type: str, first_season: int) -> list[dict]:
    comps = proj["comps"]
    w = T.comp_weights(comps)
    p_draft = row.get("effective_draft_year")
    if p_draft is None or pd.isna(p_draft):
        p_draft = int(row["year"]) - int(row.get("years_since_draft") or 0)
    offset = first_season - int(p_draft)
    out = []
    for i, c in comps.iterrows():
        pid = int(c["player_id"])
        mlbam = inp.pid_to_mlbam.get(pid)
        c_draft = pid_to_draft.get(pid)
        if c_draft is None or pd.isna(c_draft):
            c_draft = int(c["year"]) - (int(row["year"]) - int(p_draft))
        start = int(c_draft) + offset
        hist = inp.hist.seasons(player_type, mlbam)
        outcome = sum(v for y, v in hist.items() if y >= start)
        debut, final = _fg_span(inp, mlbam) if mlbam is not None else (None, None)
        prow = inp.by_pid.loc[pid] if pid in inp.by_pid.index else None
        bd = prow["birth_date"] if prow is not None else None
        out.append({
            "comp_key": player_key(mlbam, pid),
            "name": prow["name_full"] if prow is not None else str(pid),
            "debut_season": debut, "final_season": final,
            "match_age": season_age(bd if isinstance(bd, date) else None, start - 1),
            "match_season": start - 1,
            "outcome_war": round(float(outcome), 1),
            "outcome_censored": bool(debut is not None and final is None),
            "similarity": round(float(c["similarity"]), 4),
            "weight": round(float(w[i]), 5),
        })
    out.sort(key=lambda d: -d["similarity"])
    return one_per_player(out)[:COMPS_STORED]


def mlb_comps(proj: dict, model, inp: Inputs, player_type: str) -> list[dict]:
    comps = proj["comps"]
    h = max(float(np.median(comps["distance"])), 1e-6)
    fg_to_mlbam = dict(zip(inp.fg_class["fg_id"], inp.fg_class["mlbam_id"]))
    out = []
    for _, c in comps.iterrows():
        mlbam = fg_to_mlbam.get(c["fg_id"])
        mlbam = None if mlbam is None or pd.isna(mlbam) else int(mlbam)
        pid = inp.mlbam_to_pid.get(mlbam) if mlbam is not None else None
        anchor = int(c["anchor_year"])
        hist = inp.hist.seasons(player_type, mlbam)
        outcome = sum(v for y, v in hist.items() if y > anchor)
        debut, final = _fg_span(inp, mlbam) if mlbam is not None else (None, None)
        key = player_key(mlbam, pid) if (mlbam or pid) else f"f{int(c['fg_id'])}"
        out.append({
            "comp_key": key, "name": c.get("name") or key,
            "debut_season": debut, "final_season": final,
            "match_age": None if pd.isna(c.get("age")) else int(round(c["age"])),
            "match_season": anchor,
            "outcome_war": round(float(outcome), 1),
            "outcome_censored": bool(final is None),
            "similarity": round(float(np.exp(-0.5 * (c["distance"] / h) ** 2)), 4),
            "weight": round(float(c["weight"]), 5),
        })
    out.sort(key=lambda d: -d["similarity"])
    return one_per_player(out)[:COMPS_STORED]


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------

def _load_corrections():
    from diamond_projections.validate_trajectory import CORRECTIONS_PATH
    if not CORRECTIONS_PATH.exists():
        logger.warning("No %s; running uncorrected with default ramp", CORRECTIONS_PATH)
        return T.Corrections(), dict(T.RAMP), {}
    d = json.loads(CORRECTIONS_PATH.read_text())
    ramp = {k: tuple(v) for k, v in d.get("ramp", {}).items()} or dict(T.RAMP)
    return T.Corrections.from_json(d), ramp, d


def _validation_entries(corr_json: dict) -> list[dict]:
    """Methodology rows: the trajectory walk-forward entries, then Phase 1's."""
    ent = list(corr_json.get("validation") or [])
    if not ent:
        ent = [{"label": "Trajectory walk-forward", "value": None,
                "note": "run `diamond validate-trajectory`"}]
    ent += [
        {"label": "MLB comp next-3 fWAR RMSE, hitters (walk-forward 2012-2022)", "value": 3.01,
         "note": "Marcel 3.17; data/validation/mlb_walk_forward.md"},
        {"label": "MLB comp next-3 fWAR RMSE, pitchers (walk-forward 2012-2022)", "value": 2.31,
         "note": "Marcel 2.49; data/validation/mlb_walk_forward.md"},
    ]
    return ent


def latest_milb_org(ss: pd.DataFrame, parent_map: dict) -> str | None:
    """Org abbreviation of a player's most recent affiliated MiLB stint.

    College / indy / Mexican League rows don't resolve to a parent org.
    Stints within a season are ordered by last update, then row id:
    ``stint_order`` is always 1, and a traded player's old-team row stops
    updating at the trade. A missing ``org`` (NaN, which is truthy) falls
    back to the team -> parent map. Before 2026-11-13, NaN skipped the map
    and same-season stints came out in arbitrary order, so mid-season
    trades kept the old org (e.g. Zyhir Hope: LAD, not DET).
    """
    if not len(ss):
        return None
    cur = ss[ss["level"].isin(["AAA", "AA", "A+", "A", "Rookie"])]
    keys = [c for c in ("year", "updated_at", "id") if c in cur.columns]
    for _, t in cur.sort_values(keys, na_position="first").iloc[::-1].iterrows():
        org = t["org"] if isinstance(t["org"], str) and t["org"] else None
        abbr = NAME_TO_ABBR.get(org or parent_map.get(t["team"] or "", ""))
        if abbr:
            return abbr
    return None


def model_views(pros, mlbd, remaining: float = 1.0) -> dict | None:
    """Each model's own RoC / next-3 bands, when both projected the player.

    ``pros`` / ``mlbd`` are ``(S, PL)`` draw pairs (corrections applied) or
    None. Shown in the detail panel so a prospect with a short call-up shows
    both views, not just the weighted blend.
    """
    if pros is None or mlbd is None:
        return None
    return _views({"prospect": pros, "mlb": mlbd}, remaining)


def project_population(inp: Inputs, pop: pd.DataFrame, prospects: pd.DataFrame,
                       feats: dict, corrections: T.Corrections, ramp: dict,
                       n_draws: int = T.N_DRAWS, limit: int | None = None) -> list[dict]:
    """Run every player through the trajectory layer → per-player records."""
    from diamond_projections.app_data import _latest_per_player
    from diamond_projections.prospect_war import ProspectWARModel, production_pool
    from diamond_projections.validate_trajectory import fit_mlb_model, mlb_query_rows

    dt = inp.data_through
    first = dt + 1
    recs = []
    # Two-way players: MLB-routed under their dominant side; the other
    # side's draws are added after both loops (``combine_sides``).
    tw = pop[pop.get("two_way", pd.Series(False, index=pop.index)).astype(bool)]
    tw_main = dict(zip(tw["mlbam"].astype(int), tw["player_type"]))
    off_draws: dict[int, tuple] = {}
    for pt in ("hitter", "pitcher"):
        t0 = time.time()
        sub = pop[pop["player_type"] == pt]
        if limit:
            sub = sub.sample(min(limit, len(sub)), random_state=0)
        pool = production_pool(feats[pt], pt)
        pmodel = ProspectWARModel(pt).fit(pool)
        latest = _latest_per_player(feats[pt]).set_index("player_id")
        pid_draft = feats[pt].drop_duplicates("player_id").set_index(
            "player_id")["effective_draft_year"].to_dict()
        ctx = T.ProspectContext(pt, inp.hist, inp.pid_to_mlbam, pid_draft, first)
        model = fit_mlb_model(pt, dt, inp.bat, inp.pit, inp.side)
        off_side = {m for m, t in tw_main.items() if t != pt}
        q = mlb_query_rows(pt, dt, inp.bat, inp.pit, inp.side, lookback=6,
                           extra_mlbam_ids=off_side)
        q = q.dropna(subset=["mlbam_id"]).assign(mlbam_id=lambda d: d["mlbam_id"].astype(int))
        q = q.set_index("mlbam_id")
        vol = (inp.bat if pt == "hitter" else inp.pit).dropna(subset=["mlbam_id"]) \
            .groupby("mlbam_id")["pa" if pt == "hitter" else "ip"].sum().to_dict()
        cor = corrections.for_type(pt)
        for mlbam in off_side & set(q.index):
            qr = q.loc[mlbam]
            qr = qr.iloc[0] if isinstance(qr, pd.DataFrame) else qr
            m = T.mlb_draws(model, qr, first, rng_seed=int(zlib.crc32(f"{mlbam}:{pt}".encode())),
                            n_draws=n_draws, corrections=cor)
            if m is not None:
                u = inp.season_update(pt, mlbam)
                So = m[0] if u is None else IS.apply_shift(m[0], m[1], u["shift"])
                off_draws[mlbam] = (pt, So, m[1])
        logger.info("%s: %d players; prospect WAR model (pool %d) + MLB model + query rows "
                    "in %.0fs", pt, len(sub), len(pool), time.time() - t0)
        for i, (_, p) in enumerate(sub.iterrows()):
            rng = np.random.default_rng(zlib.crc32(p["key"].encode()))
            mlbam = p["mlbam"]
            mv = float(vol.get(mlbam, 0.0)) if mlbam is not None else 0.0
            has_q = mlbam is not None and mlbam in q.index
            pros = mlbd = None
            proj_p = proj_m = row = qr = None
            if p["routing"] in ("prospect", "prospect_outside_table") and p["player_id"] in latest.index:
                row = latest.loc[p["player_id"]].copy()
                row["player_id"] = p["player_id"]
                proj_p = pmodel.project(row)
                d = T.comp_draws(proj_p["comps"], row, ctx, rng, n_draws=n_draws) \
                    if proj_p is not None else None
                if d is not None:
                    pros = cor.apply_prospect(d[0], d[1], gbm_career=proj_p["gbm_career"])
                else:
                    proj_p = None
            if has_q and (p["routing"] == "mlb" or mv > 0):
                qr = q.loc[mlbam]
                if isinstance(qr, pd.DataFrame):
                    qr = qr.iloc[0]
                m = T.mlb_draws(model, qr, first, rng_seed=int(zlib.crc32(p["key"].encode())),
                                n_draws=n_draws, corrections=cor)
                if m is not None:
                    mlbd = (m[0], m[1])
                    proj_m = m[2]
            if p["routing"] == "mlb" or pros is None:
                w = 1.0 if mlbd is not None else 0.0
            else:
                w = T.ramp_weight(pt, mv, ramp) if mlbd is not None else 0.0
            upd = inp.season_update(pt, mlbam)
            if upd is not None:   # his line this season moves both models' draws
                pros, mlbd = (None if d is None else (IS.apply_shift(d[0], d[1], upd["shift"]), d[1])
                              for d in (pros, mlbd))
            draws = T.blend_draws(pros, mlbd, w, rng, n_draws)
            if draws is None:
                continue
            views = model_views(pros, mlbd, inp.progress.remaining)
            raw_p2 = float((draws[0].sum(axis=1) >= T.P_WAR2_THRESHOLD).mean())
            recs.append({"key": p["key"], "player_id": p["player_id"], "mlbam": mlbam,
                         "player_type": pt, "routing": p["routing"],
                         "in_prospect_table": p["in_prospect_table"], "mlb_vol": mv,
                         "w": w, "S": draws[0], "PL": draws[1], "row": row,
                         "views": views, "update": upd,
                         "p_war2": cor.calibrate_p_war2(raw_p2),
                         "qrow": qr,
                         "proj_p": proj_p, "proj_m": proj_m, "pid_draft": pid_draft,
                         "model": model})
            if (i + 1) % 1000 == 0:
                logger.info("  %s %d/%d (%.0fs)", pt, i + 1, len(sub), time.time() - t0)
        logger.info("%s done in %.0fs", pt, time.time() - t0)
    for rec in recs:
        off = off_draws.get(rec["mlbam"]) if rec["mlbam"] is not None else None
        if off is None or tw_main.get(rec["mlbam"]) != rec["player_type"]:
            continue
        off_pt, So, PLo = off
        sides = {rec["player_type"]: (rec["S"], rec["PL"]), off_pt: (So, PLo)}
        rec["sides"] = side_views({"hitting": sides["hitter"], "pitching": sides["pitcher"]},
                                  inp.progress.remaining)
        rec["S"], rec["PL"] = combine_sides((rec["S"], rec["PL"]), (So, PLo))
        logger.info("two-way %s: added %s side", rec["key"], off_pt)
    return recs


def assemble(rec: dict, inp: Inputs, prospects_by_pid: pd.DataFrame, first: int,
             as_of: date) -> dict:
    """Per-player record → projection columns, detail body, points, comps."""
    pt, mlbam, pid = rec["player_type"], rec["mlbam"], rec["player_id"]
    S, PL = rec["S"], rec["PL"]
    left = inp.progress.remaining
    summ = T.summarize(S, PL, left)
    prow = inp.by_pid.loc[pid] if pid is not None and pid in inp.by_pid.index else None
    bd = prow["birth_date"] if prow is not None and isinstance(prow["birth_date"], date) else None
    brows = inp.bat_by.get(mlbam, inp.bat.iloc[:0]) if mlbam is not None else inp.bat.iloc[:0]
    prows = inp.pit_by.get(mlbam, inp.pit.iloc[:0]) if mlbam is not None else inp.pit.iloc[:0]
    pros_row = prospects_by_pid.loc[pid] if pid is not None and pid in prospects_by_pid.index else None
    two_way = rec.get("sides") is not None

    # --- name / age ---
    fg_any = brows if pt == "hitter" and len(brows) else (prows if len(prows) else brows)
    name = (prow["name_full"] if prow is not None else None) or \
        (fg_any["name"].iloc[-1] if len(fg_any) else rec["key"])
    if bd is not None:
        age = (as_of - bd).days / 365.25
    elif len(fg_any):
        last = fg_any.sort_values("year").iloc[-1]
        age = float(last["age"]) + (as_of.year - int(last["year"])) + 0.37
    elif pros_row is not None and not pd.isna(pros_row.get("latest_age")):
        age = float(pros_row["latest_age"]) + 0.37
    else:
        age = float("nan")

    def _fallback(season: int):
        return None if np.isnan(age) else age - 0.37 + (season - as_of.year)

    # --- position ---
    if two_way:
        position = "TWP"
    elif pt == "pitcher":
        sp = None
        if rec["qrow"] is not None and rec["w"] > 0:
            sp = rec["qrow"].get("sp_fraction")
        if (sp is None or pd.isna(sp)) and rec["row"] is not None:
            sp = rec["row"].get("is_starter")
        position = "SP" if sp is not None and not pd.isna(sp) and float(sp) >= 0.5 else "RP"
    else:
        raw = latest_mlb_position(brows)
        if (raw is None or str(raw).upper() in ("", "P")) and rec["row"] is not None:
            raw = rec["row"].get("position")
        position = hitter_position(raw, prow["primary_position"] if prow is not None else None)

    # --- MLB history ---
    mlb_years = sorted(set(brows["year"]) | set(prows["year"]))
    debut = int(min(mlb_years)) if mlb_years else None
    def side_war(df):
        return df.groupby("year")["war"].sum() if len(df) else pd.Series(dtype=float)

    bw, pw = side_war(brows), side_war(prows)
    if two_way:
        past_war = bw.add(pw, fill_value=0)
    else:
        past_war = bw if pt == "hitter" else pw
    career_war = float(past_war.sum()) if len(past_war) else 0.0

    # --- level / org ---
    ss = inp.seasons[inp.seasons["player_id"] == pid] if pid is not None else inp.seasons.iloc[:0]
    played_now = inp.progress.active and len(ss) and int(ss["year"].max()) > inp.data_through
    if inp.data_through in mlb_years and not played_now:
        level = "MLB"
    elif len(ss):
        ly = ss[ss["year"] == ss["year"].max()]
        rank = {"MLB": 7, "AAA": 6, "AA": 5, "A+": 4, "A": 3, "Rookie": 2, "College": 0}
        top = ly.loc[ly["level"].map(lambda v: rank.get(v, 1)).idxmax()]
        level = map_level(top["level"], top["league"])
        if mlb_years and max(mlb_years) > int(top["year"]):
            level = "MLB"
    else:
        level = "MLB" if mlb_years else "CPX"

    contract = inp.contract_rows(mlbam)
    cf = contract_fields(contract, first) if contract else None
    org = None
    if contract:
        crow = inp.contracts[(inp.contracts["mlb_id"] == mlbam) & (inp.contracts["season"] >= first)]
        if len(crow):
            org = SLUG_TO_ABBR.get(crow.sort_values("season").iloc[0]["team"])
    milb_org = latest_milb_org(ss, inp.parent_map)
    if cf is not None and cf["status"] != "free_agent":
        contract_status = cf["status"]
    elif rec["routing"] != "mlb" or (milb_org is not None and level != "MLB"):
        # Prospect-table players without a 40-man row are minor-league
        # signees; so is a non-prospect whose 2026 was spent in an org's
        # minors. (Released players can't be told apart: no transaction feed.)
        contract_status, org = "minor_league", milb_org
    else:
        contract_status, org = "free_agent", None
    # Offseason moves override the last-stint org and the saved contract
    # status when they are newer than the saved payroll page.
    move = inp.moves.get(int(mlbam)) if mlbam is not None else None
    if move is not None:
        saved = str(inp.contracts.loc[inp.contracts["mlb_id"] == mlbam, "as_of"].max())[:10] \
            if contract else ""
        if move["date"] > saved:
            if move["kind"] == "released":
                org, contract_status, contract, cf = None, "free_agent", [], None
            elif move["kind"] == "signed":
                org = move["org"]
                if move["minor"]:
                    contract_status = "minor_league"
                elif contract_status in ("free_agent", "minor_league"):
                    contract_status = "guaranteed"   # MLB deal; terms not ingested yet
            elif move["kind"] == "joined" and move["org"]:
                org = move["org"]
    if cf is None:
        cf = {"status": contract_status, "guaranteed_remaining_m": 0.0, "guaranteed_through": None,
              "aav_m": None, "guaranteed_remaining_pv_m": None, "fa_eligible_season": None,
              "options": []}
    cf["status"] = contract_status
    # FG's note on deferred money ("$68 million deferred annually, ..."),
    # listed even when no remaining season is affected.
    cf["deferrals"] = inp.deferral_note(mlbam) if contract else None
    # FG's incentive terms; listed only, not valued.
    cf["incentives"] = inp.incentive_note(mlbam) if contract else None

    # --- service / status ---
    srv_rows = inp.contracts[(inp.contracts["mlb_id"] == mlbam) & inp.contracts["service_years"].notna()] \
        if mlbam is not None else inp.contracts.iloc[:0]
    if len(srv_rows):
        service = float(srv_rows.sort_values("season").iloc[-1]["service_years"])
    else:
        service = estimate_service_days(brows, prows) if mlb_years else 0.0
    st = service_display(service)
    # Claimed / traded / selected onto a club with no saved contract row: he's
    # under club control now, by service time.
    if (move is not None and move["kind"] == "joined" and move["org"]
            and contract_status == "free_agent"):
        contract_status = control_status(service)
    contract_status, org = apply_40man(
        contract_status, org, roster_org=inp.forty_man.get(int(mlbam)) if mlbam is not None else None,
        roster_as_of=inp.forty_man_as_of, move=move, service=service)
    if cf["status"] in ("free_agent", "minor_league") and contract_status in ("pre_arb", "arb"):
        # No contract on file. Valued on the modeled control schedule (with
        # Super Two inferred): from now for an established big leaguer, from
        # each draw's debut for a player still on the prospect model.
        contract = [] if rec["w"] < 1 else V.default_control_schedule(first, service)
        if contract:
            cf["fa_eligible_season"] = next(c.season for c in contract
                                            if c.status == V.STATUS_FREE_AGENT)
        debut_control = not contract
    else:
        debut_control = contract_status == "minor_league" and rec["w"] < 1
    cf["status"] = contract_status
    ab = inp.mlb_ab.get(pid) if pid is not None else None
    if ab is None or pd.isna(ab):
        ab = 0.89 * float(brows["pa"].sum()) if len(brows) else 0.0
    ip = float(prows["ip"].sum()) if len(prows) else 0.0
    if mlbam is not None and "pitcher" in inp.this_season:   # innings so far this season
        ip += float(inp.this_season["pitcher"][0].get(int(mlbam), {}).get("n", 0.0))
    if ab < ROOKIE_AB and ip < ROOKIE_IP:
        status = "prospect"
    elif st["decimal"] >= 6.0:
        status = "vet"
    else:
        status = "mlb"

    # --- surplus ---
    modeled = debut_control
    surplus, fa_mod = surplus_for(S, PL, first, contract if contract_status != "minor_league" else [],
                                  modeled_control=modeled, service=service, remaining=left)
    if modeled:
        cf["fa_eligible_season"] = fa_mod
    sur_samples = surplus.pop("_samples", None)
    if sur_samples is None or len(sur_samples) != len(S):
        sur_samples = np.zeros(len(S))
    # Luxury-tax charge per season: FG's TotalCBTHit where the payroll page
    # has one, otherwise the season's (expected) cost.
    cbt = {}
    if contract and mlbam is not None:
        crow = inp.contracts[inp.contracts["mlb_id"] == mlbam]
        for season, g in crow.groupby("season"):
            v = g["cbt_hit"].dropna() if "cbt_hit" in g else pd.Series(dtype=float)
            if len(v):
                cbt[int(season)] = float(v.sum()) / 1e6
    for b in surplus.get("by_season", []):
        b["cbt_m"] = round(cbt.get(b["season"], b.get("full_cost_m", b["cost_m"])), 2)

    w = rec["w"]
    source = T.model_source(w)
    comp_src = "mlb" if (w >= 0.5 and rec["proj_m"] is not None) or rec["proj_p"] is None else "prospect"
    if comp_src == "mlb":
        comps = mlb_comps(rec["proj_m"], rec["model"], inp, pt)
        comps_k = len(rec["proj_m"]["comps"])
    else:
        comps = prospect_comps(rec["proj_p"], rec["row"], inp, rec["pid_draft"], pt, first)
        comps_k = len(rec["proj_p"]["comps"])

    # --- trajectory points ---
    past = []
    for y in mlb_years:
        b = brows[brows["year"] == y]
        pr = prows[prows["year"] == y]
        fa = b if len(b) else pr
        past.append({"season": int(y),
                     "age": season_age(bd, int(y), float(fa["age"].iloc[0]) if len(fa) else None),
                     "war": round(float(past_war.get(y, 0.0)), 1),
                     "pa": int(b["pa"].sum()) if (pt == "hitter" or two_way) and len(b) else None,
                     "ip": round(float(pr["ip"].sum()), 1) if (pt == "pitcher" or two_way) and len(pr) else None})
    projected = []
    keep = 0
    for k in range(HORIZON):
        season = first + k
        a = season_age(bd, season, _fallback(season))
        if a is not None and a > MAX_AGE:
            break
        p50, p90 = round(float(summ["season_p50"][k]), 1), round(float(summ["season_p90"][k]), 1)
        projected.append({"season": season, "age": a,
                          "p10": round(float(summ["season_p10"][k]), 1), "p50": p50, "p90": p90,
                          "mean": round(float(summ["season_mean"][k]), 1),
                          "p_active": round(float(summ["p_active"][k]), 3)})
        if p50 != 0.0 or p90 != 0.0:
            keep = k + 1
    projected = projected[:max(keep, min(3, len(projected)))]

    # Rule 5: signed in the draft year (draftees) or, for others, the first
    # pro season; age at signing as of June 5 of that year.
    signed = None
    if prow is not None and not pd.isna(prow["draft_year"]):
        signed = int(prow["draft_year"])
    elif pid is not None and inp.first_pro.get(pid) is not None:
        signed = int(inp.first_pro[pid])
    sign_age = (season_age(bd, signed, None) if bd and signed else None)
    rule5 = rule5_first_eligible(signed, sign_age)

    draft = None
    if prow is not None and not pd.isna(prow["draft_year"]):
        draft = {"year": int(prow["draft_year"]),
                 "round": None if pd.isna(prow["draft_round"]) else int(prow["draft_round"]),
                 "pick": None if pd.isna(prow["draft_pick"]) else int(prow["draft_pick"])}
    country = (prow["country"] if prow is not None else None) or ""
    international = draft is None and country not in ("", "USA", "United States", "Unknown")

    row = {
        "id": rec["key"], "name": name, "position": position, "player_type": pt,
        "age": round(age, 1) if not np.isnan(age) else None, "org": org, "level": level,
        "status": status, "contract_status": contract_status, "service_time": st,
        "roc_war": summ["roc"], "war_3yr": summ["war3"], "surplus_m": surplus["surplus_m"],
        "model_source": source,
    }
    detail_extra = {
        "bats": (prow["bats"] if prow is not None and prow["bats"] in ("L", "R", "S") else None),
        "throws": (prow["throws"] if prow is not None and prow["throws"] in ("L", "R") else None),
        "birth_date": bd.isoformat() if bd else None,
        "height_in": None if prow is None or pd.isna(prow["height_inches"]) else int(prow["height_inches"]),
        "weight_lb": None if prow is None or pd.isna(prow["weight_lbs"]) else int(prow["weight_lbs"]),
        "draft": draft, "international": bool(international), "debut_season": debut,
        "career_war": round(career_war, 1), "contract": cf, "surplus": surplus,
        "mlb_model_weight": round(float(w), 3),
        "model_views": rec.get("views"),
        "two_way_sides": rec.get("sides"),
        "latest_move": ({"date": move["date"], "description": move["description"]}
                        if move is not None else None),
        # Prospects only: calibrated chance of a 2+ WAR career, read off the draws.
        "p_war2": (round(float(rec["p_war2"]), 3)
                   if status == "prospect" and rec.get("p_war2") is not None else None),
        # First December Rule 5 draft he is eligible for (approximate; see
        # rule5_first_eligible). Matters only off the 40-man roster.
        "rule5_eligible_season": rule5,
        # Waiver / DFA watch: latest unresolved designation, release or
        # free-agency election since Sept 1 (null if none).
        "availability": (inp.available.get(int(mlbam)) if mlbam is not None else None),
        # Previous club of a free agent (from that move), for qualifying offers.
        "last_org": ((inp.available.get(int(mlbam)) or {}).get("from_org")
                     if mlbam is not None and contract_status == "free_agent" else None),
        # Qualifying offer: only for a player with one club all season (an
        # "N Tms" FanGraphs line means he was traded) who never received one
        # (this offseason's offers included).
        "qo_eligible": (qo_eligible(inp, mlbam) if contract_status == "free_agent" else None),
        # Every QO he received: [{offseason, club, decision}], oldest first.
        "qo_history": (inp.qo.get(int(mlbam), []) if mlbam is not None else []),
        "dist": dist_summary(IS.remaining_draws(S, left).sum(axis=1), IS.next3(S, left), sur_samples),
        # Season underway: his line so far and what it moved (null otherwise).
        "season_to_date": season_to_date(rec.get("update"), pt, inp.progress.season),
        # Free agents: estimated market AAV from recent deals (market.py).
        "market": (MK.estimate(inp.market, MK.weighted_war(inp.market_war, int(mlbam), first))
                   if contract_status == "free_agent" and status in ("mlb", "vet") and mlbam is not None
                   else None),
        # 40-man membership and minor-league options; null without roster data.
        "options": _options_block(inp, mlbam, service),
    }
    return {"row": row, "detail_extra": detail_extra, "past": past, "projected": projected,
            "comps": comps, "comps_k": comps_k, "player_id": pid, "mlbam": mlbam,
            "comp_source": comp_src, "routing": rec["routing"]}


def _options_block(inp: "Inputs", mlbam, service_years) -> dict | None:
    from diamond_projections.transaction_ingest import options_summary
    if not inp.forty_man:
        return None
    mid = int(mlbam) if mlbam is not None else None
    return options_summary(inp.option_years.get(mid, []) if mid is not None else [],
                           mid in inp.forty_man, service_years)


def control_status(service_years: float) -> str:
    """pre_arb / arb by service time, with Super Two inferred."""
    return "pre_arb" if service_years < 3.0 and not V.is_super_two(service_years) else "arb"


def apply_40man(status: str, org: str | None, *, roster_org: str | None, roster_as_of: str,
                move: dict | None, service: float) -> tuple[str, str | None]:
    """(contract status, org) after checking the 40-man rosters.

    A 40-man player is under that club's control, whatever the payroll page
    (which lists only part of a 40-man roster) or his last stint said: a
    "free agent" or "minor leaguer" becomes pre-arb or arb by service time,
    or guaranteed with 6+ years (terms not ingested). A pre-arb / arb player
    outrighted off the 40-man is a minor leaguer. A move newer than the
    roster pull wins over it. With no roster data nothing changes.
    """
    if not roster_as_of or (move is not None and move["date"] > roster_as_of):
        return status, org
    if roster_org is not None:
        if status in ("free_agent", "minor_league"):
            status = "guaranteed" if service >= 6.0 else control_status(service)
        return status, roster_org
    outrighted = move is not None and " outright" in (move.get("description") or "").lower()
    if outrighted and status in ("pre_arb", "arb"):
        status = "minor_league"
    return status, org


def season_to_date(update: dict | None, player_type: str, season: int) -> dict | None:
    """Detail-panel block: this season's line against what was expected."""
    if update is None:
        return None
    from diamond_projections.metrics import get_year_constants

    const = 0.0 if player_type == "hitter" else float(get_year_constants(season)["fip_constant"])
    league = update["rate"] - update["observed"] + const
    nd = 3 if player_type == "hitter" else 2
    return {"season": season, "stat": "wOBA" if player_type == "hitter" else "FIP",
            "volume": round(float(update["n"]), 1),
            "observed": round(update["rate"] + const, nd),
            "expected": round(league + update["expected"], nd),
            "war_shift": round(float(update["shift"][0]), 1)}


def rank_population(items: list[dict]) -> None:
    """1-based ranks over the full population by the mean (expected
    value), per contract tie-breaks."""
    df = pd.DataFrame({"i": range(len(items)),
                       "id": [it["row"]["id"] for it in items],
                       "roc": [it["row"]["roc_war"]["mean"] for it in items],
                       "war3": [it["row"]["war_3yr"]["mean"] for it in items],
                       "surplus": [it["row"]["surplus_m"]["mean"] for it in items]})
    for metric, col in (("roc_war", "roc"), ("war_3yr", "war3"), ("surplus", "surplus")):
        order = df.sort_values([col, "roc", "id"], ascending=[False, False, True])
        for r, i in enumerate(order["i"], start=1):
            items[i]["row"].setdefault("ranks", {})[metric] = r


def default_data_through(engine, as_of: date) -> int:
    """Last finished MLB season with complete FanGraphs lines.

    A season counts once it is over *and* its rows were fetched after it
    ended, so a mid-season pull is never mistaken for a full season."""
    d = pd.read_sql("select year, max(updated_at) as fetched from fg_batting_seasons "
                    "group by year order by year desc", engine)
    done = IS.last_complete_season(as_of)
    for r in d.itertuples(index=False):
        y = int(r.year)
        if y > done:
            continue
        over = date(y, *IS.SEASON_COMPLETE).isoformat()
        if r.fetched is None or pd.isna(r.fetched) or str(r.fetched)[:10] >= over:
            if y < done:
                logger.warning("no complete FanGraphs lines for %d (run ingest-mlb-seasons "
                               "--start %d --end %d); projecting from %d", done, done, done, y)
            return y
    raise RuntimeError("no finished season in fg_batting_seasons; run ingest-mlb-seasons")


def build_snapshot(*, as_of: date | None = None, data_through: int | None = None,
                   n_draws: int = T.N_DRAWS, limit: int | None = None,
                   keep_snapshots: int = 2, engine=None) -> dict:
    """Project the population and write one snapshot. Returns a summary."""
    from diamond_projections.app_data import build_prospects_table, load_prebuilt_prospects
    from diamond_projections.db import engine as default_engine
    from diamond_projections.features import build_hitter_features, build_pitcher_features

    engine = engine or default_engine
    t0 = time.time()
    as_of = as_of or date.today()
    inp = Inputs(engine, data_through or default_data_through(engine, as_of))
    first = inp.data_through + 1
    inp.load_season(engine, as_of)
    if inp.progress.active:
        logger.info("season %d underway: %.0f%% left", first, 100 * inp.progress.remaining)
    prospects = load_prebuilt_prospects()
    if prospects is None:
        prospects = build_prospects_table()
    feats = {"hitter": build_hitter_features(use_cache=True),
             "pitcher": build_pitcher_features(use_cache=True)}
    pop, excl = build_population(inp, prospects, feats)
    logger.info("population %d (excluded %s) in %.0fs", len(pop), excl, time.time() - t0)
    corrections, ramp, corr_json = _load_corrections()
    recs = project_population(inp, pop, prospects, feats, corrections, ramp,
                              n_draws=n_draws, limit=limit)
    t_proj = time.time()
    pbp = prospects.drop_duplicates("player_id").set_index("player_id")
    items, failed = [], []
    for r in recs:
        try:
            items.append(assemble(r, inp, pbp, first, as_of))
        except Exception:  # noqa: BLE001 - one bad record must not sink the run
            logger.exception("assemble failed for %s", r["key"])
            failed.append(r["key"])
    if len(failed) > 0.01 * max(len(recs), 1):
        raise RuntimeError(f"{len(failed)} of {len(recs)} players failed to assemble")
    rank_population(items)
    t_asm = time.time()

    status_counts = pd.Series([it["row"]["status"] for it in items]).value_counts().to_dict()
    route_counts = pd.Series([it["routing"] for it in items]).value_counts().to_dict()
    source_counts = pd.Series([it["row"]["model_source"] for it in items]).value_counts().to_dict()
    n_dropped = len(pop) - len(recs)
    meta = {
        "api_version": API_VERSION, "model_version": MODEL_VERSION,
        "as_of_date": as_of.isoformat(), "war_dollar_rate_m": WAR_RATE_M,
        "pool": _pool_meta(recs, inp, feats),
        "population": {"total": len(items), "prospect": int(status_counts.get("prospect", 0)),
                       "mlb": int(status_counts.get("mlb", 0)), "vet": int(status_counts.get("vet", 0))},
        "validation": _validation_entries(corr_json),
        "is_fixture": False,
        "data_sources": data_freshness(engine),
        # Extras for Phase 4 (/filters labels) and provenance. Not in /meta.
        "org_labels": {**ABBR_TO_NAME, "FA": "Free agent"},
        "population_exclusions": {**excl, "no_draws": n_dropped,
                                  "assemble_failed": len(failed)},
        "routing_counts": route_counts, "model_source_counts": source_counts,
        "data_through": inp.data_through, "n_draws": n_draws,
        # Season underway: share left and current records (null before it starts).
        "season_progress": inp.progress.to_meta(),
        "ramp": {k: list(v) for k, v in ramp.items()},
        "corrections": {k: corr_json.get(k) for k in ("prospect", "mlb")},
        # /free-agents: the market AAV curve (market.py); null if too few deals.
        "market": inp.market,
        # /draft-picks: surplus value of a draft pick by slot (pick_value.py).
        "draft_picks": _draft_picks(engine, inp.data_through),
    }
    stats = player_stats.build(
        engine, [(it["row"]["id"], it["player_id"], it["mlbam"], it["row"]["player_type"])
                 for it in items])
    # A --limit run is partial: never make it current, prune or add history from it.
    snap_id = write_snapshot(engine, items, meta, as_of, keep_snapshots=keep_snapshots,
                             current=not limit, stats=stats)
    t_end = time.time()
    return {"snapshot_id": snap_id, "n": len(items), "meta": meta, "items": items,
            "timing_s": {"total": round(t_end - t0, 1), "projection": round(t_proj - t0, 1),
                         "assemble": round(t_asm - t_proj, 1), "write": round(t_end - t_asm, 1)}}


# (label, SQL for the source's latest row timestamp). Row timestamps move only
# when an ingest writes or changes a row, so this is "when each source last
# brought new data", not when a refresh last ran.
DATA_SOURCES = [
    ("FanGraphs MLB seasons",
     "select max(updated_at) from (select updated_at from fg_batting_seasons"
     " union all select updated_at from fg_pitching_seasons)"),
    ("Savant OAA", "select max(updated_at) from savant_oaa"),
    ("Statcast",
     "select max(updated_at) from (select updated_at from statcast_batting"
     " union all select updated_at from statcast_pitching)"),
    ("Minor-league stats",
     "select max(coalesce(updated_at, created_at)) from (select updated_at, created_at"
     " from batting_stats union all select updated_at, created_at from pitching_stats)"),
    ("Injuries (IL)", "select max(created_at) from player_injuries"),
    ("Contracts (RosterResource)", "select max(created_at) from contracts"),
    ("Scouting grades", "select max(coalesce(updated_at, created_at)) from scouting_grades"),
]


def _draft_picks(engine, data_through: int) -> dict | None:
    try:
        with engine.connect() as con:
            return PV.pick_values(con, data_through)
    except Exception:  # noqa: BLE001 - the trade page works without picks
        logger.exception("draft pick values failed")
        return None


def data_freshness(engine) -> list[dict]:
    """Latest row timestamp per data source, as ISO UTC strings (null if empty)."""
    out = []
    with engine.connect() as con:
        for label, sql in DATA_SOURCES:
            try:
                v = con.execute(text(sql)).scalar()
            except Exception:  # noqa: BLE001 - a missing table just reads as no data
                v = None
            if v is not None and not isinstance(v, datetime):
                v = datetime.fromisoformat(str(v))
            out.append({"source": label,
                        "updated_at": v.strftime("%Y-%m-%dT%H:%M:%SZ") if v else None})
    return out


def _pool_meta(recs, inp: Inputs, feats: dict) -> dict:
    yrs = pd.concat([inp.bat[["fg_id", "year"]], inp.pit[["fg_id", "year"]]])
    debut = yrs.groupby("fg_id")["year"].min()
    pool_debuts = debut[(debut >= 1995) & (debut <= inp.data_through - 1)]
    seen = {}
    for r in recs:
        if r["model"] is not None and r["model"].player_type not in seen:
            seen[r["model"].player_type] = len(r["model"].meta)
    n_pros = 0
    from diamond_projections.model import load_comp_model
    for pt in ("hitter", "pitcher"):
        cm = load_comp_model(pt)
        if cm is not None:
            n_pros += sum(len(m) for m in cm.pool_meta.values())
    return {"first_debut_season": int(pool_debuts.min()), "last_debut_season": int(pool_debuts.max()),
            "n_mlb_rows": int(sum(seen.values())), "n_prospect_rows": int(n_pros)}


# A history row is written when a mean moves at least this much (or the
# player is new, or the model version changed). See PlayerProjectionHistory.
HISTORY_WAR_STEP = 0.1
HISTORY_SURPLUS_STEP = 0.5


def history_rows(snap_id: int, as_of: date, model_version: str, proj_rows: list[dict],
                 last: dict[str, tuple]) -> list[dict]:
    """``player_projection_history`` rows for the players whose projection
    moved since their last stored row. ``last`` maps player_key ->
    (roc_mean, war3_mean, surplus_mean, model_version)."""
    out = []
    for r in proj_rows:
        prev = last.get(r["player_key"])
        if prev is not None and prev[3] == model_version \
                and abs(r["roc_mean"] - prev[0]) < HISTORY_WAR_STEP \
                and abs(r["war3_mean"] - prev[1]) < HISTORY_WAR_STEP \
                and abs(r["surplus_mean"] - prev[2]) < HISTORY_SURPLUS_STEP:
            continue
        out.append({"snapshot_id": snap_id, "player_key": r["player_key"], "as_of_date": as_of,
                    "model_version": model_version, "roc_mean": r["roc_mean"],
                    "war3_mean": r["war3_mean"], "surplus_mean": r["surplus_mean"],
                    "rank_roc": r["rank_roc"], "rank_war3": r["rank_war3"],
                    "rank_surplus": r["rank_surplus"], "org": r["org"],
                    "contract_status": r["contract_status"]})
    return out


def write_snapshot(engine, items: list[dict], meta: dict, as_of: date,
                   keep_snapshots: int = 2, current: bool = True,
                   stats: dict[str, dict] | None = None) -> int:
    """Insert everything and flip ``is_current`` inside one transaction.
    ``current=False`` (a partial debug run) only inserts the rows."""
    from diamond_projections.models import (
        PlayerComp, PlayerProjection, PlayerProjectionHistory, PlayerStatLines,
        PlayerTrajectoryPoint, ProjectionSnapshot,
    )

    with engine.begin() as conn:
        prev = conn.execute(text(
            "select id from projection_snapshots where is_current = 1 order by id desc limit 1"
        )).scalar()
        prev_ranks = {}
        if prev is not None:
            for k, a, b, c in conn.execute(text(
                    "select player_key, rank_roc, rank_war3, rank_surplus from player_projections "
                    "where snapshot_id = :s"), {"s": prev}):
                prev_ranks[k] = (a, b, c)
        snap_id = conn.execute(ProjectionSnapshot.__table__.insert().values(
            model_version=meta["model_version"], as_of_date=as_of,
            generated_at=datetime.now(timezone.utc).replace(tzinfo=None), is_current=False,
            meta_json=json.dumps(meta, default=_json_default))).inserted_primary_key[0]

        proj_rows, pt_rows, comp_rows = [], [], []
        for it in items:
            r = it["row"]
            pr = prev_ranks.get(r["id"])
            deltas = [None, None, None] if pr is None else \
                [pr[0] - r["ranks"]["roc_war"], pr[1] - r["ranks"]["war_3yr"],
                 pr[2] - r["ranks"]["surplus"]]
            r["rank_delta"] = deltas[0]
            detail = {**r, **it["detail_extra"]}
            proj_rows.append({
                "snapshot_id": snap_id, "player_key": r["id"], "player_id": it["player_id"],
                "mlbam_id": it["mlbam"], "name": r["name"], "name_search": name_search(r["name"]),
                "position": r["position"], "player_type": r["player_type"],
                "age": r["age"] if r["age"] is not None else 0.0,
                "org": r["org"], "level": r["level"], "status": r["status"],
                "contract_status": r["contract_status"],
                "service_decimal": r["service_time"]["decimal"],
                "roc_p10": r["roc_war"]["p10"], "roc_p50": r["roc_war"]["p50"],
                "roc_p90": r["roc_war"]["p90"],
                "war3_p10": r["war_3yr"]["p10"], "war3_p50": r["war_3yr"]["p50"],
                "war3_p90": r["war_3yr"]["p90"],
                "surplus_p10": r["surplus_m"]["p10"], "surplus_p50": r["surplus_m"]["p50"],
                "surplus_p90": r["surplus_m"]["p90"],
                "roc_mean": r["roc_war"]["mean"], "war3_mean": r["war_3yr"]["mean"],
                "surplus_mean": r["surplus_m"]["mean"],
                "rank_roc": r["ranks"]["roc_war"], "rank_war3": r["ranks"]["war_3yr"],
                "rank_surplus": r["ranks"]["surplus"],
                "rank_delta_roc": deltas[0], "rank_delta_war3": deltas[1],
                "rank_delta_surplus": deltas[2],
                "model_source": r["model_source"],
                "mlb_model_weight": it["detail_extra"]["mlb_model_weight"],
                "comps_k": it["comps_k"],
                "detail_json": json.dumps(detail, default=_json_default, ensure_ascii=False),
            })
            for p in it["past"]:
                pt_rows.append({"snapshot_id": snap_id, "player_key": r["id"], "kind": "past",
                                "season": p["season"], "age": p["age"] if p["age"] is not None else 0,
                                "war": p["war"], "pa": p["pa"], "ip": p["ip"],
                                "p10": None, "p50": None, "p90": None, "mean": None,
                                "p_active": None})
            for p in it["projected"]:
                pt_rows.append({"snapshot_id": snap_id, "player_key": r["id"], "kind": "projected",
                                "season": p["season"], "age": p["age"] if p["age"] is not None else 0,
                                "war": None, "pa": None, "ip": None, "p10": p["p10"],
                                "p50": p["p50"], "p90": p["p90"], "mean": p["mean"],
                                "p_active": p["p_active"]})
            for rank, c in enumerate(it["comps"], start=1):
                comp_rows.append({"snapshot_id": snap_id, "player_key": r["id"], "rank": rank, **c})
        conn.execute(PlayerProjection.__table__.insert(), proj_rows)
        if pt_rows:
            conn.execute(PlayerTrajectoryPoint.__table__.insert(), pt_rows)
        if comp_rows:
            conn.execute(PlayerComp.__table__.insert(), comp_rows)
        if not current:
            return int(snap_id)
        last = {k: (a, b, c, v) for k, a, b, c, v in conn.execute(text(
            "select h.player_key, h.roc_mean, h.war3_mean, h.surplus_mean, h.model_version "
            "from player_projection_history h join (select player_key, max(id) as id "
            "from player_projection_history group by player_key) m on m.id = h.id"))}
        hist = history_rows(snap_id, as_of, meta["model_version"], proj_rows, last)
        if hist:
            conn.execute(PlayerProjectionHistory.__table__.insert(), hist)
        if stats is not None:
            # Also created by Alembic; here so a daily refresh doesn't need a migration run.
            PlayerStatLines.__table__.create(conn, checkfirst=True)
            conn.execute(PlayerStatLines.__table__.delete())
            conn.execute(PlayerStatLines.__table__.insert(), [
                {"player_key": k, "stats_json": json.dumps(v, ensure_ascii=False, default=_json_default)}
                for k, v in stats.items()])
        conn.execute(text("update projection_snapshots set is_current = 0 where id != :s"),
                     {"s": snap_id})
        conn.execute(text("update projection_snapshots set is_current = 1 where id = :s"),
                     {"s": snap_id})
        if keep_snapshots:
            old = [r[0] for r in conn.execute(text(
                "select id from projection_snapshots order by id desc limit -1 offset :k"),
                {"k": keep_snapshots})]
            for sid in old:
                for tbl in ("player_comps", "player_trajectory_points", "player_projections"):
                    conn.execute(text(f"delete from {tbl} where snapshot_id = :s"), {"s": sid})
                conn.execute(text("delete from projection_snapshots where id = :s"), {"s": sid})
    return int(snap_id)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
