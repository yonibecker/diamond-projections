"""Statcast loader — ingest Baseball Savant metrics into the local DB.

Two routes are supported:

  1. ``load_batting_csv`` / ``load_pitching_csv`` — read a pre-downloaded
     Savant export (CSV with an ``mlb_id`` and ``year`` column).
  2. ``fetch_savant_batting_leaderboard`` — hit Savant's public JSON
     leaderboard directly for a single season and persist every player
     with ≥100 balls-in-play.

Expected CSV columns for ``load_batting_csv``:

    mlb_id, year, avg_ev, max_ev, hard_hit_pct, barrel_pct, avg_la,
    sweet_spot_pct, xwoba, xba, xslg, sprint_speed

For ``load_pitching_csv``:

    mlb_id, year, avg_fb_velo, max_fb_velo, avg_fb_spin,
    avg_breaking_spin, stuff_plus, command_plus, xera, xwoba_allowed

Network fetches hit ``https://baseballsavant.mlb.com/leaderboard/`` — no
API key required. Respect the site: we fetch a single year at a time
and cache the raw response under ``data/statcast/raw/``.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

import httpx
import pandas as pd

from diamond_projections.config import DATA_DIR
from diamond_projections.db import Session
from diamond_projections.models import (
    Player,
    StatcastBatting,
    StatcastPitching,
)

SAVANT_BAT_URL = (
    "https://baseballsavant.mlb.com/leaderboard/custom"
    "?year={year}&type=batter&filter=&min=100&selections="
    "player_id,year,avg_hit_speed,max_hit_speed,hit_100_percent,"
    "brl_percent,avg_hit_angle,sweet_spot_percent,"
    "xwoba,xba,xslg,sprint_speed"
    "&chart=false&x=player_name&y=player_name&r=no&chartType=beeswarm&csv=true"
)
# Savant's exit-velocity / barrel / hard-hit / launch-angle metrics live
# on the ``/leaderboard/statcast`` endpoint. The ``/leaderboard/custom``
# URL above used to return these via ``avg_hit_speed``/``max_hit_speed``/
# ``hit_100_percent``/``brl_percent``/``avg_hit_angle`` selections, but as
# of late-2025 it silently returns empty cells for those columns (xwoba
# / xba / xslg / sprint_speed still work). The statcast endpoint returns
# them under similar names plus a few extras (ev95percent is hard-hit %).
SAVANT_BAT_EV_URL = (
    "https://baseballsavant.mlb.com/leaderboard/statcast"
    "?type=batter&year={year}&position=&team=&min=100&csv=true"
)
SAVANT_PIT_URL = (
    "https://baseballsavant.mlb.com/leaderboard/custom"
    "?year={year}&type=pitcher&filter=&min={min_threshold}&selections="
    "player_id,year,ff_avg_speed,ff_max_speed,ff_avg_spin,"
    "bb_avg_spin,xera,xwoba"
    "&chart=false&x=player_name&y=player_name&r=no&chartType=beeswarm&csv=true"
)
# Back-compat
SAVANT_CSV_URL = SAVANT_BAT_URL

logger = logging.getLogger(__name__)


def _mlb_id_to_player_id(session) -> dict[int, int]:
    return {int(p.mlb_id): int(p.id)
            for p in session.query(Player).all()
            if p.mlb_id is not None}


def load_batting_csv(path: Path | str, source: str = "baseball_savant") -> int:
    """Load a Statcast batting CSV into statcast_batting. Returns row count."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if df.empty:
        logger.info("Empty Statcast file: %s", path)
        return 0

    session = Session()
    mlb_to_pid = _mlb_id_to_player_id(session)
    n = 0
    try:
        for _, r in df.iterrows():
            pid = mlb_to_pid.get(int(r.get("mlb_id", -1)), None)
            if pid is None:
                continue
            existing = (
                session.query(StatcastBatting)
                .filter_by(player_id=pid, year=int(r["year"]))
                .one_or_none()
            )
            if existing is None:
                existing = StatcastBatting(player_id=pid, year=int(r["year"]))
                session.add(existing)
            for col in (
                "avg_ev", "max_ev", "hard_hit_pct", "barrel_pct",
                "avg_la", "sweet_spot_pct",
                "xwoba", "xba", "xslg", "sprint_speed",
            ):
                if col in r and pd.notna(r[col]):
                    setattr(existing, col, float(r[col]))
            existing.source = source
            n += 1
        session.commit()
    finally:
        session.close()
    logger.info("Ingested %d Statcast batting rows from %s", n, path)
    return n


def _fetch_url_to_cache(url: str, cache_path: Path) -> bool:
    """Fetch a URL into cache_path if not already cached. Returns True
    on success (cache file usable), False on failure. Small files (<500B)
    are treated as failure even at HTTP 200 — Savant returns short error
    bodies under that threshold."""
    if cache_path.exists():
        return True
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(url)
    except Exception as e:
        logger.warning("Savant fetch failed (%s): %s", cache_path.name, e)
        return False
    if resp.status_code != 200 or len(resp.content) < 500:
        logger.warning("Savant %s returned %d / %d bytes",
                       cache_path.name, resp.status_code, len(resp.content))
        return False
    cache_path.write_bytes(resp.content)
    return True


def fetch_savant_batting_leaderboard(year: int) -> int:
    """Fetch a full season of batting Statcast from Savant and persist
    into the DB.

    Combines two Savant endpoints:
      * ``/leaderboard/custom`` — xwoba / xba / xslg / sprint_speed
      * ``/leaderboard/statcast`` — exit velo / barrel / hard-hit / LA

    Merged on player_id. Raw CSVs are cached under data/statcast/raw/
    for auditability.
    """
    raw_dir = DATA_DIR / "statcast" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    custom_path = raw_dir / f"savant_batting_{year}.csv"
    ev_path = raw_dir / f"savant_batting_ev_{year}.csv"

    ok_custom = _fetch_url_to_cache(
        SAVANT_BAT_URL.format(year=year), custom_path,
    )
    ok_ev = _fetch_url_to_cache(
        SAVANT_BAT_EV_URL.format(year=year), ev_path,
    )
    if not ok_custom and not ok_ev:
        return 0

    df_custom = pd.read_csv(custom_path) if ok_custom else pd.DataFrame()
    df_ev = pd.read_csv(ev_path) if ok_ev else pd.DataFrame()

    # Drop duplicate columns Savant echoes in custom output.
    if not df_custom.empty:
        df_custom = df_custom.loc[:, ~df_custom.columns.duplicated()]
    if not df_ev.empty:
        df_ev = df_ev.loc[:, ~df_ev.columns.duplicated()]

    # Rename to the canonical schema. The EV endpoint and the custom
    # endpoint use slightly different column names for the same fields
    # (e.g. ``ev95percent`` is hard-hit %, ``brl_percent`` is barrel %).
    custom_rename = {
        "player_id": "mlb_id",
        "xwoba": "xwoba", "xba": "xba", "xslg": "xslg",
        "sprint_speed": "sprint_speed",
        # These columns exist in the custom CSV but Savant now returns
        # empty cells — kept here for back-compat with already-cached
        # historical files that DO have values.
        "avg_hit_speed": "avg_ev",
        "max_hit_speed": "max_ev",
        "hit_100_percent": "hard_hit_pct",
        "brl_percent": "barrel_pct",
        "avg_hit_angle": "avg_la",
        "sweet_spot_percent": "sweet_spot_pct",
    }
    ev_rename = {
        "player_id": "mlb_id",
        "avg_hit_speed": "avg_ev",
        "max_hit_speed": "max_ev",
        "avg_hit_angle": "avg_la",
        "ev95percent": "hard_hit_pct",
        "brl_percent": "barrel_pct",
        "anglesweetspotpercent": "sweet_spot_pct",
    }
    if not df_custom.empty:
        df_custom = df_custom.rename(columns=custom_rename)
        if "year" not in df_custom.columns:
            df_custom["year"] = year
    if not df_ev.empty:
        df_ev = df_ev.rename(columns=ev_rename)
        if "year" not in df_ev.columns:
            df_ev["year"] = year

    # Merge: EV columns are authoritative when present, custom fills
    # everything else.
    if df_custom.empty:
        df = df_ev
    elif df_ev.empty:
        df = df_custom
    else:
        # Restrict EV side to canonical columns to avoid clobbering custom.
        ev_keep = ["mlb_id", "year", "avg_ev", "max_ev", "avg_la",
                   "hard_hit_pct", "barrel_pct", "sweet_spot_pct"]
        df_ev_subset = df_ev[[c for c in ev_keep if c in df_ev.columns]]
        df = df_custom.merge(
            df_ev_subset, on=["mlb_id", "year"], how="outer",
            suffixes=("", "_ev"),
        )
        # For each EV column, prefer the EV-endpoint value when the
        # custom one is NaN (the typical case post-2025-Savant-change).
        for col in ("avg_ev", "max_ev", "avg_la",
                    "hard_hit_pct", "barrel_pct", "sweet_spot_pct"):
            ev_col = f"{col}_ev"
            if ev_col in df.columns:
                df[col] = df[col].fillna(df[ev_col])
                df = df.drop(columns=[ev_col])

    if df.empty:
        return 0

    tmp_path = raw_dir / f"savant_batting_{year}_normalized.csv"
    df.to_csv(tmp_path, index=False)
    return load_batting_csv(tmp_path, source=f"baseball_savant_{year}")


def fetch_savant_pitching_leaderboard(year: int, min_threshold: int = 100) -> int:
    """Fetch one season of pitching Statcast (fastball velo / spin, xERA,
    xwOBA allowed) from Savant's custom leaderboard.

    ``min_threshold`` controls Savant's batters-faced / pitches floor.
    100 is the default, matching the rest of the catalog. The 2020
    pandemic-shortened 60-game season needs a relaxed floor (~25) since
    no pitcher faced 100 batters in such a short window.
    """
    raw_dir = DATA_DIR / "statcast" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"savant_pitching_{year}.csv"

    if not raw_path.exists():
        try:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                resp = client.get(SAVANT_PIT_URL.format(
                    year=year, min_threshold=min_threshold,
                ))
        except Exception as e:
            logger.warning("Savant pitcher fetch failed (%s): %s", year, e)
            return 0
        if resp.status_code != 200 or len(resp.content) < 500:
            return 0
        raw_path.write_bytes(resp.content)

    df = pd.read_csv(raw_path)
    if df.empty:
        return 0
    df = df.loc[:, ~df.columns.duplicated()]

    rename = {
        "player_id": "mlb_id",
        "ff_avg_speed": "avg_fb_velo",
        "ff_max_speed": "max_fb_velo",
        "ff_avg_spin": "avg_fb_spin",
        "bb_avg_spin": "avg_breaking_spin",
        "xwoba": "xwoba_allowed",
    }
    df = df.rename(columns=rename)
    if "year" not in df.columns:
        df["year"] = year

    tmp_path = raw_dir / f"savant_pitching_{year}_normalized.csv"
    df.to_csv(tmp_path, index=False)
    return load_pitching_csv(tmp_path, source=f"baseball_savant_{year}")


def load_pitching_csv(path: Path | str, source: str = "baseball_savant") -> int:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if df.empty:
        return 0

    session = Session()
    mlb_to_pid = _mlb_id_to_player_id(session)
    n = 0
    try:
        for _, r in df.iterrows():
            pid = mlb_to_pid.get(int(r.get("mlb_id", -1)), None)
            if pid is None:
                continue
            existing = (
                session.query(StatcastPitching)
                .filter_by(player_id=pid, year=int(r["year"]))
                .one_or_none()
            )
            if existing is None:
                existing = StatcastPitching(player_id=pid, year=int(r["year"]))
                session.add(existing)
            for col in (
                "avg_fb_velo", "max_fb_velo",
                "avg_fb_spin", "avg_breaking_spin",
                "stuff_plus", "command_plus",
                "xera", "xwoba_allowed",
            ):
                if col in r and pd.notna(r[col]):
                    setattr(existing, col, float(r[col]))
            existing.source = source
            n += 1
        session.commit()
    finally:
        session.close()
    logger.info("Ingested %d Statcast pitching rows from %s", n, path)
    return n
