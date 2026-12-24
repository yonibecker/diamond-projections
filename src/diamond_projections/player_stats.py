"""Career stat lines for the player page (``GET /players/{id}/stats``).

One line per season and level, MLB and minors, newest first. Counting stats
come from ``batting_stats`` / ``pitching_stats`` (2005+); MLB lines add wRC+
or FIP and fWAR from FanGraphs, which also supplies MLB seasons before 2005.
Minor-league lines carry the MLB-equivalent wOBA or FIP the prospect model
reads (park-neutral, times the league factor).

``build-snapshot`` writes these into ``player_stat_lines``, one row per
ranked player, replaced whole each time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL_ORDER = {"MLB": 0, "AAA": 1, "AA": 2, "A+": 3, "A": 4, "CPX": 5, "DSL": 6, "College": 7}
# The other side of a player's game is shown only in seasons with a real role.
MIN_OTHER = {"hitter": 100, "pitcher": 20}
# PA / IP below which an MLB equivalent is noise and left out.
MIN_EQ = {"batting": 20, "pitching": 10}

_SQL = """
select s.player_id, s.year, s.age, s.level, s.league, s.team, s.games, {cols}
from seasons s join {table} b on b.season_id = s.id where b.{vol} > 0"""
_BAT = ("b.pa, b.ab, b.hits, b.doubles, b.triples, b.home_runs as hr, b.walks as bb, "
        "b.strikeouts as so, b.hbp, b.sb, b.cs")
_PIT = ("b.ip, b.hits_allowed as h, b.earned_runs as er, b.walks as bb, b.strikeouts as so, "
        "b.home_runs_allowed as hr, b.games_pitched as gp, b.games_started as gs, b.saves as sv")


def innings(ip: float) -> float:
    """Box-score innings (6.2 = 6 and two thirds) as a true number."""
    whole = int(ip)
    return whole + round((ip - whole) * 10) / 3.0


def box_innings(ip: float) -> float:
    """And back: 6.667 -> 6.2."""
    outs = int(round(ip * 3))
    return outs // 3 + (outs % 3) / 10


def _level(level: str | None, league: str | None) -> str:
    if level == "Rookie":
        return "DSL" if isinstance(league, str) and "dominican" in league.lower() else "CPX"
    return level if isinstance(level, str) else "CPX"


def _div(a: float, b: float, nd: int) -> float | None:
    return round(float(a) / float(b), nd) if b and b > 0 else None


def _num(v, nd: int) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), nd)


def _rates(d: pd.DataFrame, kind: str) -> tuple[list[float], list[float]]:
    """(wOBA or FIP, its MLB equivalent) per stint. The second is NaN for MLB
    and college rows."""
    from diamond_projections.metrics import BattingLine, PitchingLine, calc_fip, calc_woba
    from diamond_projections.milbe import (get_factor_with_level_fallback,
                                           load_league_season_factors, load_level_year_factors)
    from diamond_projections.park_factors import park_factor

    lf = load_league_season_factors().get(kind, {})
    lv = load_level_year_factors().get(kind, {})
    raw, eq = [], []
    for r in d.itertuples(index=False):
        if kind == "batting":
            v = calc_woba(BattingLine(pa=int(r.pa), ab=int(r.ab), hits=int(r.hits),
                                      doubles=int(r.doubles), triples=int(r.triples),
                                      home_runs=int(r.hr), walks=int(r.bb), strikeouts=int(r.so),
                                      hbp=int(r.hbp)), year=int(r.year))
        else:
            v = calc_fip(PitchingLine(ip=float(r.ip), hits_allowed=int(r.h), earned_runs=int(r.er),
                                      walks=int(r.bb), strikeouts=int(r.so),
                                      home_runs_allowed=int(r.hr)), year=int(r.year))
        raw.append(np.nan if v is None else v)
        f = None if v is None or r.level in ("MLB", "College") or not lf else \
            get_factor_with_level_fallback(lf, lv, r.league, r.level, int(r.year))
        eq.append(np.nan if f is None else v / (park_factor(r.team) or 1.0) * f)
    return raw, eq


def _by_level(d: pd.DataFrame, vol: str) -> dict[int, list]:
    """{player id: rows summed per (year, level)}, rates weighted by volume."""
    keys = ["player_id", "year", "level"]
    sums = [c for c in d.columns if c not in (*keys, "age", "league", "team", "raw", "eq")]
    for c in ("raw", "eq"):
        d[f"{c}_x"], d[f"{c}_w"] = d[c] * d[vol], d[vol].where(d[c].notna())
    g = d.groupby(keys)
    a = g[sums].sum()
    for c in ("raw", "eq"):
        w = g[f"{c}_w"].sum()
        a[c] = g[f"{c}_x"].sum() / w.where(w > 0)
    a["age"] = g["age"].max()
    a["teams"] = g["team"].agg(lambda t: list(dict.fromkeys(x for x in t if isinstance(x, str))))
    out: dict[int, list] = {}
    for r in a.reset_index().itertuples(index=False):
        out.setdefault(int(r.player_id), []).append(r)
    return out


def _load(con, kind: str) -> pd.DataFrame:
    bat = kind == "batting"
    d = pd.read_sql(_SQL.format(cols=_BAT if bat else _PIT, table=f"{kind}_stats",
                                vol="pa" if bat else "ip"), con)
    counts = [c for c in d.columns if c not in ("player_id", "year", "age", "level", "league", "team")]
    d[counts] = d[counts].apply(pd.to_numeric, errors="coerce").fillna(0)
    if not bat:
        d["ip"] = d["ip"].map(innings)
        d["games"] = d["gp"].where(d["gp"] > 0, d["games"])
    return d


def _bat_line(s) -> dict:
    tb = s.hits + s.doubles + 2 * s.triples + 3 * s.hr
    return {"pa": int(s.pa), "avg": _div(s.hits, s.ab, 3),
            "obp": _div(s.hits + s.bb + s.hbp, s.pa, 3), "slg": _div(tb, s.ab, 3),
            "hr": int(s.hr), "sb": int(s.sb), "cs": int(s.cs),
            "bb_pct": _div(s.bb, s.pa, 4), "k_pct": _div(s.so, s.pa, 4)}


def _pit_line(s) -> dict:
    return {"g": int(s.games), "gs": int(s.gs), "sv": int(s.sv), "ip": box_innings(s.ip),
            "era": _div(9 * s.er, s.ip, 2), "whip": _div(s.h + s.bb, s.ip, 2),
            "k9": _div(9 * s.so, s.ip, 1), "bb9": _div(9 * s.bb, s.ip, 1),
            "hr9": _div(9 * s.hr, s.ip, 1), "fip": _num(s.raw, 2)}


def _fg_line(r, kind: str) -> dict:
    """An MLB season known only from FanGraphs (before 2005)."""
    if kind == "batting":
        return {"pa": int(r.pa or 0), "avg": None, "obp": None, "slg": None,
                "hr": None, "sb": None, "cs": None,
                "bb_pct": _num(r.bb_pct, 4), "k_pct": _num(r.k_pct, 4)}
    return {"g": int(r.g or 0), "gs": int(r.gs or 0), "sv": None, "ip": box_innings(float(r.ip or 0)),
            "era": _num(r.era, 2), "whip": None, "k9": None, "bb9": None, "hr9": _num(r.hr9, 1),
            "fip": None}


def build(engine, players: list[tuple[str, int | None, int | None, str]]) -> dict[str, dict]:
    """{player_key: {"batting": [...], "pitching": [...]}} for
    ``players`` = (player_key, players.id, mlbam id, player type)."""
    pids = {int(p[1]) for p in players if p[1] is not None and not pd.isna(p[1])}
    mlbams = {int(p[2]) for p in players if p[2] is not None and not pd.isna(p[2])}
    out: dict[str, dict] = {p[0]: {"batting": [], "pitching": []} for p in players}
    for kind, table, side in (("batting", "fg_batting_seasons", "hitter"),
                              ("pitching", "fg_pitching_seasons", "pitcher")):
        bat = kind == "batting"
        d = _load(engine, kind)
        d = d[d["player_id"].isin(pids)].copy()
        vol = "pa" if bat else "ip"
        d["raw"], d["eq"] = _rates(d, kind)
        d["level"] = [_level(a, b) for a, b in zip(d["level"], d["league"])]
        seasons = _by_level(d, vol)
        fg = pd.read_sql(f"select * from {table}", engine)
        fg = fg[fg["mlbam_id"].isin(mlbams) & (fg[vol] > 0)]
        by_mlbam = dict(iter(fg.groupby("mlbam_id")))
        for key, pid, mlbam, ptype in players:
            fg_years = {int(r.year): r for r in by_mlbam[mlbam].itertuples(index=False)} \
                if mlbam in by_mlbam else {}
            lines = []
            for r in seasons.get(pid, ()):
                line = {"year": int(r.year), "level": r.level,
                        "age": None if pd.isna(r.age) else int(r.age), "teams": r.teams,
                        **(_bat_line(r) if bat else _pit_line(r)),
                        "mlb_eq": _num(r.eq, 3 if bat else 2)
                        if getattr(r, vol) >= MIN_EQ[kind] else None}
                f = fg_years.pop(int(r.year), None) if r.level == "MLB" else None
                lines.append(_with_fg(line, f, bat))
            for year, f in fg_years.items():
                lines.append(_with_fg(
                    {"year": year, "level": "MLB", "age": None if pd.isna(f.age) else int(f.age),
                     "teams": [f.team] if isinstance(f.team, str) else [],
                     **_fg_line(f, kind), "mlb_eq": None}, f, bat))
            if ptype != side:
                keep = {y for y in {x["year"] for x in lines}
                        if sum(x[vol] for x in lines if x["year"] == y) >= MIN_OTHER[side]}
                lines = [x for x in lines if x["year"] in keep]
            lines.sort(key=lambda x: (-x["year"], LEVEL_ORDER.get(x["level"], 9)))
            out[key][kind] = lines
    return out


def _with_fg(line: dict, f, bat: bool) -> dict:
    if bat:
        line["wrc_plus"] = None if f is None or pd.isna(f.wrc_plus) else int(round(f.wrc_plus))
    elif f is not None and not pd.isna(f.fip):
        line["fip"] = _num(f.fip, 2)
    line["war"] = None if f is None else _num(f.war, 1)
    return line
