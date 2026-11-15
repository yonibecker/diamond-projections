"""Historical (player, season) pool for the MLB comp model.

One row per ``(fg_id, anchor_year)`` for MLB players who debuted 1995+.
Features describe the player *as of the end of* ``anchor_year`` (only data
from ``anchor_year`` and earlier); targets are the fWAR the player actually
produced in each following season, ``war_y1 … war_y{HORIZON}``.

Censoring
---------
Everything is computed against a ``data_through`` year (the last season we
are allowed to see — ``as_of_year`` in walk-forward validation, the latest
complete season in production):

* ``war_y{k}`` is **observed** iff ``anchor_year + k <= data_through``. An
  observed season with no MLB line is a genuine 0 (the player produced no
  value that year). Unobserved seasons are NaN.
* A player is **retired** as of ``data_through`` when his last MLB season is
  ``<= data_through - RETIRED_GAP``; for retired players every forward year
  after the last season is a known 0, so their whole path is observed.
* ``roc_observed`` (rest-of-career fully known) = retired, or the horizon
  ``anchor_year + HORIZON`` is already observed.

Player type is decided once per player by dominant career volume
(TBF vs PA) — the same convention as the prospect model. Two-way players
(Ohtani) therefore lose their minority-side WAR; documented limitation.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from diamond_projections.db import engine

logger = logging.getLogger(__name__)

POOL_MIN_DEBUT = 1995
HORIZON = 20                 # forward years carried per trajectory
RETIRED_GAP = 3              # no MLB season in the last N years => retired
MIN_ANCHOR_PA = 50
MIN_ANCHOR_IP = 20.0
SHORT_SEASON_SCALE = {2020: 162.0 / 60.0}   # volume proration for features
OAA_FIRST_YEAR = 2016
INJURY_FIRST_YEAR = 2011     # need anchor-1 coverage; IL feed starts 2010
STATCAST_FIRST_YEAR = 2015
MILB_FIRST_YEAR = 2005       # MiLB seasons in the DB start in 2005

HITTER_FEATURES = [
    "age", "service_years", "career_war_to_date",
    "w_wrc_plus", "w_war_rate", "w_k_pct", "w_bb_pct", "w_iso", "w_babip",
    "w_bsr_rate", "w_fld_rate", "w_pos_rate",
    "pa_y0_log", "pa_3y_log", "war_y0", "war_ym1",
    "d_wrc_plus", "d_war_rate",
]
PITCHER_FEATURES = [
    "age", "service_years", "career_war_to_date",
    "w_fip_minus", "w_war_rate", "w_k_pct", "w_bb_pct", "w_hr9",
    "sp_fraction", "ip_y0_log", "ip_3y_log", "war_y0", "war_ym1",
    "d_fip_minus", "d_k_pct",
]
# Bilaterally-gated features: only compared when BOTH sides have values.
HITTER_GATED = {
    "oaa": ["oaa_rate"],
    "injury": ["il_days_2y_log", "il_count_2y"],
    "statcast": ["sc_xwoba", "sc_barrel_pct", "sc_sprint_speed"],
}
PITCHER_GATED = {
    "injury": ["il_days_2y_log", "il_count_2y"],
    "statcast": ["sc_avg_fb_velo", "sc_xwoba_allowed"],
}
# Hitters only: the anchor season's MiLB line. Not distance features
# (tested as gated comp features and rejected); mlb_model uses them for
# the MiLB level shift. ``milb_share_y0`` is the MiLB share of the
# season's PA (0 = whole season in MLB; NaN before 2005, when the DB has
# no MiLB seasons). ``milbe_woba_y0`` is the MiLBe-translated wOBA, NaN
# without MiLB PA. MiLBe values are not on the absolute MLB scale (AAA
# wOBA x0.79), so they are only compared with other MiLBe values.
MILB_COLS = ["milb_share_y0", "milbe_woba_y0"]
TARGET_COLS = [f"war_y{k}" for k in range(1, HORIZON + 1)]
PLAYED_COLS = [f"played_y{k}" for k in range(1, HORIZON + 1)]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_fg_tables(con=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = con or engine
    bat = pd.read_sql("select * from fg_batting_seasons", con)
    pit = pd.read_sql("select * from fg_pitching_seasons", con)
    return bat, pit


def load_side_tables(con=None) -> dict[str, pd.DataFrame]:
    """OAA, injuries and Statcast, all re-keyed on MLBAM id."""
    con = con or engine
    out = {}
    out["oaa"] = pd.read_sql(
        "select mlbam_id, year, oaa from savant_oaa", con)
    out["injury"] = pd.read_sql(
        "select p.mlb_id as mlbam_id, i.year, "
        "sum(coalesce(i.days_missed, 0)) as il_days, count(*) as il_count "
        "from player_injuries i join players p on p.id = i.player_id "
        "where i.year is not null group by p.mlb_id, i.year", con)
    out["sc_bat"] = pd.read_sql(
        "select p.mlb_id as mlbam_id, s.year, s.xwoba as sc_xwoba, "
        "s.barrel_pct as sc_barrel_pct, s.sprint_speed as sc_sprint_speed "
        "from statcast_batting s join players p on p.id = s.player_id", con)
    out["sc_pit"] = pd.read_sql(
        "select p.mlb_id as mlbam_id, s.year, s.avg_fb_velo as sc_avg_fb_velo, "
        "s.xwoba_allowed as sc_xwoba_allowed "
        "from statcast_pitching s join players p on p.id = s.player_id", con)
    out["milb_bat"] = load_milb_batting(con)
    out["il_actual"] = load_mlb_il_days(con)
    return out


def load_mlb_il_days(con=None) -> pd.DataFrame:
    """Actual MLB injured-list days per (mlbam_id, year), rebuilt from the
    transactions feed (``transaction_ingest.mlb_il_days``). Empty when the
    transactions table is missing or holds no history."""
    from diamond_projections.transaction_ingest import mlb_il_days
    try:
        tx = pd.read_sql("select tx_id, date, effective_date, mlbam_id, to_team_id, "
                         "from_team_id, description from transactions", con or engine)
    except Exception:  # noqa: BLE001 — table absent before its migration
        return pd.DataFrame(columns=["mlbam_id", "year", "il_days"])
    return mlb_il_days(tx) if len(tx) else pd.DataFrame(columns=["mlbam_id", "year", "il_days"])


def load_milb_batting(con=None) -> pd.DataFrame:
    """Per (mlbam_id, year) MiLB PA and PA-weighted MiLBe wOBA.

    Same translation as the prospect features: park-neutral wOBA times
    the (league, year) batting factor, with the level fallback. College
    and MLB rows are excluded.
    """
    from diamond_projections.metrics import BattingLine, calc_woba
    from diamond_projections.milbe import (get_factor_with_level_fallback,
                                           load_league_season_factors,
                                           load_level_year_factors)
    from diamond_projections.park_factors import park_factor

    con = con or engine
    lf = load_league_season_factors().get("batting", {})
    lv = load_level_year_factors().get("batting", {})
    b = pd.read_sql(
        "select p.mlb_id as mlbam_id, s.year, s.league, s.level, s.team, b.pa, b.ab, "
        "b.hits, b.doubles, b.triples, b.home_runs, b.walks, b.strikeouts, b.hbp "
        "from seasons s join players p on p.id = s.player_id "
        "join batting_stats b on b.season_id = s.id "
        "where s.level not in ('MLB', 'College') and p.mlb_id is not null "
        f"and s.year >= {MILB_FIRST_YEAR} and b.pa > 0", con)
    if len(b):
        b["woba"] = [calc_woba(BattingLine(
            pa=int(r.pa), ab=int(r.ab or 0), hits=int(r.hits or 0),
            doubles=int(r.doubles or 0), triples=int(r.triples or 0),
            home_runs=int(r.home_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0), hbp=int(r.hbp or 0)), year=int(r.year))
            / (park_factor(r.team) or 1.0) for r in b.itertuples()]
        b["milbe"] = b["woba"] * [
            get_factor_with_level_fallback(lf, lv, r.league, r.level, int(r.year))
            for r in b.itertuples()]
        b["wx"] = b["milbe"] * b["pa"]
        b = (b.dropna(subset=["wx"]).groupby(["mlbam_id", "year"], as_index=False)
             .agg(milb_pa=("pa", "sum"), wx=("wx", "sum")))
        b["milbe_woba"] = b["wx"] / b["milb_pa"]
        b = b.drop(columns="wx")
    return b


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def classify_players(bat: pd.DataFrame, pit: pd.DataFrame) -> pd.DataFrame:
    """Per fg_id: player_type, debut year, mlbam_id, name."""
    b = bat.groupby("fg_id").agg(pa=("pa", "sum"), b_first=("year", "min"),
                                 b_mlbam=("mlbam_id", "max"), b_name=("name", "last"))
    p = pit.groupby("fg_id").agg(tbf=("tbf", "sum"), p_first=("year", "min"),
                                 p_mlbam=("mlbam_id", "max"), p_name=("name", "last"))
    df = b.join(p, how="outer")
    df["pa"] = df["pa"].fillna(0)
    df["tbf"] = df["tbf"].fillna(0)
    df["player_type"] = np.where(df["tbf"] > df["pa"], "pitcher", "hitter")
    df["debut_year"] = df[["b_first", "p_first"]].min(axis=1)
    df["mlbam_id"] = df["b_mlbam"].fillna(df["p_mlbam"])
    df["name"] = df["b_name"].fillna(df["p_name"])
    return df[["player_type", "debut_year", "mlbam_id", "name"]].reset_index()


def position_group(pos: str | None) -> str:
    if not pos:
        return "UT"
    first = str(pos).split("/")[0].upper()
    if first == "C":
        return "C"
    if first in ("SS", "2B"):
        return "MI"
    if first in ("1B", "3B"):
        return "CI"
    if first in ("LF", "CF", "RF", "OF"):
        return "OF"
    if first == "DH":
        return "DH"
    if first == "P":
        return "P"
    return "UT"


def _wavg(vals: list, wts: list) -> float:
    v = np.array(vals, dtype=float)
    w = np.array(wts, dtype=float)
    m = ~np.isnan(v) & (w > 0)
    if not m.any():
        return np.nan
    return float((v[m] * w[m]).sum() / w[m].sum())


def _vol(year: int, x: float) -> float:
    return x * SHORT_SEASON_SCALE.get(year, 1.0)


# ---------------------------------------------------------------------------
# Pool construction
# ---------------------------------------------------------------------------

def _player_seasons(df: pd.DataFrame, vol_col: str) -> dict:
    """fg_id -> {year: row-dict} for fast lookups."""
    out: dict = {}
    for r in df.to_dict("records"):
        out.setdefault(r["fg_id"], {})[r["year"]] = r
    return out


def build_mlb_pool(
    player_type: str,
    data_through: int,
    *,
    bat: pd.DataFrame | None = None,
    pit: pd.DataFrame | None = None,
    side: dict | None = None,
    min_debut: int = POOL_MIN_DEBUT,
    anchor_years: tuple[int, int] | None = None,
    min_anchor_vol: float | None = None,
    extra_mlbam_ids: set | None = None,
) -> pd.DataFrame:
    """Build one row per (player, anchor_year) with features and targets.

    Only seasons ``<= data_through`` are visible. ``anchor_years`` optionally
    restricts which anchors are emitted (inclusive range).
    ``min_anchor_vol`` overrides the anchor-season PA/IP floor (used to
    build *query* rows for current low-volume players; the fit pool keeps
    the default floor). ``extra_mlbam_ids`` adds those players even when
    their dominant side is the other one (two-way query rows; the fit pool
    never passes it).
    """
    if bat is None or pit is None:
        bat, pit = load_fg_tables()
    if side is None:
        side = load_side_tables()
    bat = bat[bat["year"] <= data_through]
    pit = pit[pit["year"] <= data_through]

    players = classify_players(bat, pit)
    same_side = players["player_type"] == player_type
    if extra_mlbam_ids:
        same_side |= players["mlbam_id"].isin(extra_mlbam_ids)
    players = players[same_side & (players["debut_year"] >= min_debut)]
    src = bat if player_type == "hitter" else pit
    src = src[src["fg_id"].isin(players["fg_id"])]
    by_player = _player_seasons(src, "pa" if player_type == "hitter" else "ip")
    meta = players.set_index("fg_id")

    oaa = _index_side(side.get("oaa"), data_through)
    inj = _index_side(side.get("injury"), data_through)
    sc = _index_side(side.get("sc_bat" if player_type == "hitter" else "sc_pit"),
                     data_through)
    milb = _index_side(side.get("milb_bat"), data_through)
    il_act = _index_side(side.get("il_actual"), data_through)
    # Coverage starts when the transactions history does; before that the
    # actual-days columns stay NaN rather than reading as "never injured".
    il_first = min((y for (_, y) in il_act), default=None)
    # No MiLB table at all (old side dicts / caches): leave the columns NaN
    # so the shift never fires, rather than reading every row as "share 0".
    has_milb = bool(milb)

    rows = []
    for fg_id, seasons in by_player.items():
        m = meta.loc[fg_id]
        years = sorted(seasons)
        last_year = years[-1]
        retired = last_year <= data_through - RETIRED_GAP
        cum_war = 0.0
        for t in range(years[0], last_year + 1):
            s0 = seasons.get(t)
            if s0 is not None:
                cum_war += s0.get("war") or 0.0
            if s0 is None:
                continue
            if anchor_years and not (anchor_years[0] <= t <= anchor_years[1]):
                continue
            vol0 = s0.get("pa") if player_type == "hitter" else s0.get("ip")
            min_vol = MIN_ANCHOR_PA if player_type == "hitter" else MIN_ANCHOR_IP
            if min_anchor_vol is not None:
                min_vol = min_anchor_vol
            if vol0 is None or _vol(t, vol0) < min_vol:
                continue
            row = _features(player_type, seasons, t, cum_war, m)
            row.update(_gated(player_type, m["mlbam_id"], t, oaa, inj, sc, seasons))
            if player_type == "hitter":
                row.update(_milb(m["mlbam_id"], t, s0, milb if has_milb else None))
            row.update(_il_actual(m["mlbam_id"], t, il_act, il_first))
            row.update(_targets(seasons, t, data_through, retired))
            row.update(dict(fg_id=fg_id, mlbam_id=m["mlbam_id"], name=m["name"],
                            anchor_year=t, debut_year=int(m["debut_year"]),
                            retired=retired, last_mlb_year=last_year,
                            data_through=data_through))
            rows.append(row)
    df = pd.DataFrame(rows)
    logger.info("MLB %s pool through %d: %d rows / %d players",
                player_type, data_through, len(df),
                df["fg_id"].nunique() if len(df) else 0)
    return df


def _index_side(df: pd.DataFrame | None, data_through: int) -> dict:
    if df is None or df.empty:
        return {}
    df = df[df["year"] <= data_through].dropna(subset=["mlbam_id"])
    return {(int(r["mlbam_id"]), int(r["year"])): r
            for r in df.to_dict("records")}


def _features(player_type: str, seasons: dict, t: int, cum_war: float, m) -> dict:
    s = [seasons.get(t - i) for i in range(3)]
    wts = [5, 4, 3]
    f: dict = {}
    first = min(seasons)
    f["age"] = s[0].get("age")
    f["service_years"] = sum(1 for y in seasons if y <= t)
    f["career_war_to_date"] = cum_war
    f["war_y0"] = s[0].get("war") or 0.0
    f["war_ym1"] = (s[1].get("war") or 0.0) if s[1] else (0.0 if t - 1 >= first else np.nan)
    # Raw (unprorated) volume + WAR for y0, y-1, y-2 — not distance
    # features; consumed by the Marcel baseline.
    vkey = "pa" if player_type == "hitter" else "ip"
    for i in range(3):
        f[f"raw_vol_{i}"] = float((s[i].get(vkey) or 0.0)) if s[i] else 0.0
        f[f"raw_war_{i}"] = float((s[i].get("war") or 0.0)) if s[i] else 0.0

    if player_type == "hitter":
        pa = [_vol(t - i, x.get("pa") or 0) if x else 0.0 for i, x in enumerate(s)]
        w = [wt * p for wt, p in zip(wts, pa)]

        def rate(key, per=600.0):
            return [((x.get(key) or 0.0) / (x.get("pa") or 1) * per) if x and x.get("pa") else np.nan
                    for x in s]

        def col(key):
            return [x.get(key) if x else np.nan for x in s]

        f["w_wrc_plus"] = _wavg(col("wrc_plus"), w)
        f["w_war_rate"] = _wavg(rate("war"), w)
        f["w_k_pct"] = _wavg(col("k_pct"), w)
        f["w_bb_pct"] = _wavg(col("bb_pct"), w)
        f["w_iso"] = _wavg(col("iso"), w)
        f["w_babip"] = _wavg(col("babip"), w)
        f["w_bsr_rate"] = _wavg(rate("baserunning_runs"), w)
        f["w_fld_rate"] = _wavg(rate("fielding_runs"), w)
        f["w_pos_rate"] = _wavg(rate("positional_runs"), w)
        f["pa_y0_log"] = np.log1p(pa[0])
        f["pa_3y_log"] = np.log1p(sum(pa))
        f["d_wrc_plus"] = ((s[0].get("wrc_plus") - s[1].get("wrc_plus"))
                           if s[1] and s[1].get("wrc_plus") is not None
                           and s[0].get("wrc_plus") is not None
                           and (s[1].get("pa") or 0) >= MIN_ANCHOR_PA else np.nan)
        r0, r1 = rate("war")[0], rate("war")[1]
        f["d_war_rate"] = (r0 - r1) if s[1] and (s[1].get("pa") or 0) >= MIN_ANCHOR_PA else np.nan
        f["position_group"] = position_group(s[0].get("position"))
    else:
        ip = [_vol(t - i, x.get("ip") or 0.0) if x else 0.0 for i, x in enumerate(s)]
        w = [wt * p for wt, p in zip(wts, ip)]

        def col(key):
            return [x.get(key) if x else np.nan for x in s]

        war_rate = [((x.get("war") or 0.0) / x["ip"] * 180.0) if x and x.get("ip") else np.nan
                    for x in s]
        f["w_fip_minus"] = _wavg(col("fip_minus"), w)
        f["w_war_rate"] = _wavg(war_rate, w)
        f["w_k_pct"] = _wavg(col("k_pct"), w)
        f["w_bb_pct"] = _wavg(col("bb_pct"), w)
        f["w_hr9"] = _wavg(col("hr9"), w)
        g = sum((x.get("g") or 0) for x in s if x)
        gs = sum((x.get("gs") or 0) for x in s if x)
        f["sp_fraction"] = gs / g if g else np.nan
        f["ip_y0_log"] = np.log1p(ip[0])
        f["ip_3y_log"] = np.log1p(sum(ip))
        ok1 = s[1] and (s[1].get("ip") or 0) >= MIN_ANCHOR_IP
        f["d_fip_minus"] = (s[0].get("fip_minus") - s[1].get("fip_minus")) if ok1 and \
            s[0].get("fip_minus") is not None and s[1].get("fip_minus") is not None else np.nan
        f["d_k_pct"] = (s[0].get("k_pct") - s[1].get("k_pct")) if ok1 and \
            s[0].get("k_pct") is not None and s[1].get("k_pct") is not None else np.nan
        f["position_group"] = "SP" if (f["sp_fraction"] or 0) >= 0.5 else "RP"
    return f


def _il_actual(mlbam_id, t: int, il_act: dict, il_first: int | None) -> dict:
    """Actual MLB IL days in the anchor season (gates ``usual_pt``)."""
    if il_first is None or t < il_first or mlbam_id is None or pd.isna(mlbam_id):
        return {"il_days_y0": np.nan}
    return {"il_days_y0": float((il_act.get((int(mlbam_id), t)) or {}).get("il_days", 0.0))}


def _gated(player_type, mlbam_id, t, oaa, inj, sc, seasons) -> dict:
    f: dict = {}
    mid = None if mlbam_id is None or pd.isna(mlbam_id) else int(mlbam_id)
    if player_type == "hitter":
        val = np.nan
        if mid is not None and t >= OAA_FIRST_YEAR:
            vals, wts = [], []
            for i, wt in enumerate((5, 4, 3)):
                y = t - i
                if y < OAA_FIRST_YEAR:
                    continue
                r = oaa.get((mid, y))
                s = seasons.get(y)
                if r is not None and s and s.get("pa"):
                    vals.append(r["oaa"] / s["pa"] * 600.0)
                    wts.append(wt * s["pa"])
            # Fielders with no OAA row in an OAA year (DH, catchers) stay NaN.
            val = _wavg(vals, wts) if vals else np.nan
        f["oaa_rate"] = val
    if mid is not None and t >= INJURY_FIRST_YEAR:
        d = sum((inj.get((mid, y)) or {}).get("il_days", 0) for y in (t, t - 1))
        c = sum((inj.get((mid, y)) or {}).get("il_count", 0) for y in (t, t - 1))
        f["il_days_2y_log"] = float(np.log1p(d))
        f["il_count_2y"] = float(c)
    else:
        f["il_days_2y_log"] = np.nan
        f["il_count_2y"] = np.nan
    cols = (HITTER_GATED if player_type == "hitter" else PITCHER_GATED)["statcast"]
    r = sc.get((mid, t)) if mid is not None and t >= STATCAST_FIRST_YEAR else None
    for c in cols:
        v = r.get(c) if r is not None else None
        f[c] = np.nan if v is None else float(v)
    return f


def _milb(mlbam_id, t, s0, milb) -> dict:
    """Hitter's anchor-season MiLB share and MiLBe wOBA (``MILB_COLS``)."""
    f = {c: np.nan for c in MILB_COLS}
    mid = None if mlbam_id is None or pd.isna(mlbam_id) else int(mlbam_id)
    if milb is None or mid is None or t < MILB_FIRST_YEAR:
        return f
    r = milb.get((mid, t))
    mv = float(s0.get("pa") or 0.0)
    lv = float(r["milb_pa"]) if r is not None else 0.0
    if r is not None:
        f["milbe_woba_y0"] = float(r["milbe_woba"])
    f["milb_share_y0"] = lv / (lv + mv) if (lv + mv) > 0 else np.nan
    return f


def _targets(seasons: dict, t: int, data_through: int, retired: bool) -> dict:
    out: dict = {}
    for k in range(1, HORIZON + 1):
        y = t + k
        if y <= data_through or retired:
            s = seasons.get(y)
            out[f"war_y{k}"] = float(s.get("war") or 0.0) if s else 0.0
            out[f"played_y{k}"] = 1.0 if s else 0.0
        else:
            out[f"war_y{k}"] = np.nan
            out[f"played_y{k}"] = np.nan
    out["n_obs_years"] = int(sum(1 for k in range(1, HORIZON + 1)
                                 if not np.isnan(out[f"war_y{k}"])))
    out["roc_observed"] = bool(retired or t + HORIZON <= data_through)
    out["roc_war"] = (float(np.nansum([out[c] for c in TARGET_COLS]))
                      if out["roc_observed"] else np.nan)
    out["next3_observed"] = bool(retired or t + 3 <= data_through)
    out["next3_war"] = (float(sum(out[f"war_y{k}"] for k in (1, 2, 3)))
                        if out["next3_observed"] else np.nan)
    return out
