"""MLB season-level ingest for the MLB comp model (front-office rebuild).

Sources (all free, no auth):

* FanGraphs major-league leaderboard JSON
  (``/api/leaders/major-league/data``, ``type=8`` dashboard, ``qual=0``,
  ``ind=1``). One request per (season, stats ∈ {bat, pit}). Gives per-season
  fWAR, wRC+, wOBA, K%/BB%, ISO, BABIP, FIP/FIP-, and the WAR run components
  (Batting / BaseRunning / Fielding / Positional / CFraming). FanGraphs'
  "Fielding" is Total Zone before 2002 and UZR from 2002, moving to an
  OAA-based blend in recent seasons — it is the pre-OAA defensive fallback.
  Catcher framing (``CFraming``) is populated 2008+.
* Baseball Savant Outs Above Average leaderboard CSV (2016+, fielders only;
  catchers are not covered by OAA).

Not available for free (reported, not faked):

* DRS proper. FanGraphs' fielding leaderboard (``stats=fld``) timed out from
  here during the audit, and DRS is SIS-licensed; we use FG ``Fielding`` runs.
* Pre-2008 catcher framing.

Rows are keyed on FanGraphs ``fg_id``; ``mlbam_id`` (FG's ``xMLBAMID``) is
stored alongside so Savant / StatsAPI / ``players`` joins work.
"""

from __future__ import annotations

import csv
import io
import logging
import time

import httpx

from diamond_projections.db import Session, engine
from diamond_projections.models import (
    Base,
    FGBattingSeason,
    FGPitchingSeason,
    SavantOAA,
)

logger = logging.getLogger(__name__)

_FG_URL = "https://www.fangraphs.com/api/leaders/major-league/data"
_OAA_URL = "https://baseballsavant.mlb.com/leaderboard/outs_above_average"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
}
OAA_FIRST_YEAR = 2016


def _get(url: str, params: dict, *, retries: int = 4, timeout: float = 180.0) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = httpx.get(url, params=params, headers=_HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except (httpx.HTTPError, httpx.TimeoutException) as exc:  # pragma: no cover - network
            last = exc
            wait = 5 * 2 ** attempt
            logger.warning("GET %s failed (%s); retry in %ss", url, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def _f(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v) -> int | None:
    x = _f(v)
    return None if x is None else int(round(x))


def baseball_ip_to_true(ip) -> float | None:
    """Convert baseball-notation innings (``253.2`` = 253⅔) to true innings."""
    x = _f(ip)
    if x is None:
        return None
    whole = int(x)
    outs = int(round((x - whole) * 10))
    return whole + min(outs, 2) / 3.0


def _int_id(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_fg_batting(rows: list[dict], year: int) -> list[dict]:
    out = []
    for r in rows:
        fg_id = _int_id(r.get("playerid"))
        if fg_id is None:
            continue
        out.append(dict(
            fg_id=fg_id, mlbam_id=_int_id(r.get("xMLBAMID")), year=year,
            name=r.get("PlayerName"), team=r.get("TeamNameAbb"),
            age=_f(r.get("Age")), position=r.get("position"),
            g=_i(r.get("G")), pa=_i(r.get("PA")), war=_f(r.get("WAR")),
            wrc_plus=_f(r.get("wRC+")), woba=_f(r.get("wOBA")),
            k_pct=_f(r.get("K%")), bb_pct=_f(r.get("BB%")),
            iso=_f(r.get("ISO")), babip=_f(r.get("BABIP")),
            batting_runs=_f(r.get("Batting")),
            baserunning_runs=_f(r.get("BaseRunning")),
            fielding_runs=_f(r.get("Fielding")),
            positional_runs=_f(r.get("Positional")),
            framing_runs=_f(r.get("CFraming")),
        ))
    return out


def parse_fg_pitching(rows: list[dict], year: int) -> list[dict]:
    out = []
    for r in rows:
        fg_id = _int_id(r.get("playerid"))
        if fg_id is None:
            continue
        out.append(dict(
            fg_id=fg_id, mlbam_id=_int_id(r.get("xMLBAMID")), year=year,
            name=r.get("PlayerName"), team=r.get("TeamNameAbb"),
            age=_f(r.get("Age")), g=_i(r.get("G")), gs=_i(r.get("GS")),
            ip=baseball_ip_to_true(r.get("IP")), tbf=_i(r.get("TBF")),
            war=_f(r.get("WAR")), fip=_f(r.get("FIP")),
            fip_minus=_f(r.get("FIP-")), era=_f(r.get("ERA")),
            k_pct=_f(r.get("K%")), bb_pct=_f(r.get("BB%")),
            hr9=_f(r.get("HR/9")),
        ))
    return out


def parse_oaa_csv(text: str, year: int) -> list[dict]:
    out = []
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    for r in reader:
        pid = _int_id(r.get("player_id"))
        if pid is None:
            continue
        out.append(dict(
            mlbam_id=pid, year=year, name=r.get("last_name, first_name"),
            position=r.get("primary_pos_formatted"),
            oaa=_f(r.get("outs_above_average")),
            fielding_runs_prevented=_f(r.get("fielding_runs_prevented")),
        ))
    return out


def fetch_fg(year: int, stats: str) -> list[dict]:
    params = dict(pos="all", stats=stats, lg="all", qual=0, season=year,
                  season1=year, ind=1, pageitems=10000, pagenum=1, type=8,
                  month=0)
    data = _get(_FG_URL, params).json()
    rows = data.get("data", [])
    if data.get("totalCount") and len(rows) < data["totalCount"]:
        raise RuntimeError(f"FG {stats} {year}: got {len(rows)} of {data['totalCount']}")
    return rows


def fetch_oaa(year: int) -> str:
    params = dict(type="Fielder", startYear=year, endYear=year, split="no",
                  team="", range="year", min=0, pos="", roles="", viz="hide",
                  csv="true")
    return _get(_OAA_URL, params, timeout=60.0).text


def _replace_year(model, year: int, rows: list[dict]) -> int:
    with Session() as s:
        s.query(model).filter(model.year == year).delete()
        # FG occasionally lists the same fg_id twice in one season (rare
        # data glitches); keep the higher-volume line.
        seen: dict = {}
        key = "mlbam_id" if model is SavantOAA else "fg_id"
        vol = "pa" if model is FGBattingSeason else ("tbf" if model is FGPitchingSeason else None)
        for r in rows:
            k = r[key]
            if k in seen and vol and (seen[k].get(vol) or 0) >= (r.get(vol) or 0):
                continue
            if k in seen and not vol:
                continue
            seen[k] = r
        s.bulk_insert_mappings(model, list(seen.values()))
        s.commit()
        return len(seen)


def ingest_mlb_seasons(start: int, end: int, *, kinds=("bat", "pit", "oaa"),
                       sleep: float = 3.0) -> dict:
    """Fetch and store FG batting/pitching and Savant OAA for [start, end]."""
    Base.metadata.create_all(engine, tables=[
        FGBattingSeason.__table__, FGPitchingSeason.__table__, SavantOAA.__table__,
    ], checkfirst=True)
    counts: dict = {}
    for year in range(start, end + 1):
        if "bat" in kinds:
            n = _replace_year(FGBattingSeason, year, parse_fg_batting(fetch_fg(year, "bat"), year))
            counts[(year, "bat")] = n
            logger.info("FG batting %d: %d rows", year, n)
            time.sleep(sleep)
        if "pit" in kinds:
            n = _replace_year(FGPitchingSeason, year, parse_fg_pitching(fetch_fg(year, "pit"), year))
            counts[(year, "pit")] = n
            logger.info("FG pitching %d: %d rows", year, n)
            time.sleep(sleep)
        if "oaa" in kinds and year >= OAA_FIRST_YEAR:
            n = _replace_year(SavantOAA, year, parse_oaa_csv(fetch_oaa(year), year))
            counts[(year, "oaa")] = n
            logger.info("Savant OAA %d: %d rows", year, n)
            time.sleep(sleep)
    return counts
