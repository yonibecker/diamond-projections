"""International-league stat loader (NPB, KBO, CPBL, Cuban Series).

Current state: **scaffold**. Structured data for these leagues requires
scraping (no official CSV/JSON API available without login):

- **NPB**: https://npb.jp/bis/eng/ (official stats, HTML tables)
  Also: https://www.baseball-reference.com/register (has NPB under
  "International Leagues" subheader — scrapeable via stathead).
- **KBO**: https://www.koreabaseball.com (official stats, has English site).
- **CPBL** (Taiwan): https://www.cpbl.com.tw/eng
- **Cuban Series**: historical data on baseball-reference.

The model schema already has InternationalSeason + InternationalBattingStats
tables ready. This module provides a CSV-ingest path so a user can
drop in a hand-curated or scraper-produced file with columns:

    player_mlb_id, year, league, level, team, pa, ab, h, 2b, 3b, hr,
    bb, so, hbp

Pitching equivalent:

    player_mlb_id, year, league, level, team, ip, h, er, bb, so, hr

Once loaded, these rows get picked up by the standard MiLBe engine —
NPB plays roughly at an AAA-to-MLB level, KBO at AA-to-AAA, CPBL around
A+/AA. The league names used here must exist in `milbe_factors` (or
the fallback to league-level mean will dominate).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from diamond_projections.db import Session
from diamond_projections.models import (
    BattingStats,
    PitchingStats,
    Player,
    Season,
)

logger = logging.getLogger(__name__)


SUPPORTED_LEAGUES = {
    "Nippon Professional Baseball", "NPB Central", "NPB Pacific",
    "Korea Baseball Organization", "KBO",
    "Chinese Professional Baseball League", "CPBL",
    "Cuban National Series",
}


def _player_id_for_mlb(session, mlb_id: int) -> int | None:
    p = session.query(Player).filter(Player.mlb_id == int(mlb_id)).one_or_none()
    return int(p.id) if p else None


def load_intl_batting_csv(path: Path | str) -> int:
    """Ingest a CSV of international batting stats into seasons +
    batting_stats tables."""
    path = Path(path)
    df = pd.read_csv(path)
    if df.empty:
        return 0
    session = Session()
    n = 0
    try:
        for _, r in df.iterrows():
            pid = _player_id_for_mlb(session, r["player_mlb_id"])
            if pid is None:
                continue
            league = r.get("league", "")
            if league not in SUPPORTED_LEAGUES:
                logger.debug("Skipping unsupported league %s", league)
                continue
            s = Season(
                player_id=pid,
                year=int(r["year"]),
                league=league,
                level=r.get("level", "NPB"),
                team=r.get("team") or None,
                position=r.get("position") or None,
                age=r.get("age") or None,
            )
            session.add(s)
            session.flush()
            session.add(BattingStats(
                season_id=s.id,
                pa=int(r.get("pa", 0)),
                ab=int(r.get("ab", 0)),
                hits=int(r.get("h", 0)),
                doubles=int(r.get("2b", 0)),
                triples=int(r.get("3b", 0)),
                home_runs=int(r.get("hr", 0)),
                walks=int(r.get("bb", 0)),
                strikeouts=int(r.get("so", 0)),
                hbp=int(r.get("hbp", 0)),
            ))
            n += 1
        session.commit()
    finally:
        session.close()
    logger.info("Ingested %d intl batting rows from %s", n, path)
    return n


def load_intl_pitching_csv(path: Path | str) -> int:
    path = Path(path)
    df = pd.read_csv(path)
    if df.empty:
        return 0
    session = Session()
    n = 0
    try:
        for _, r in df.iterrows():
            pid = _player_id_for_mlb(session, r["player_mlb_id"])
            if pid is None:
                continue
            league = r.get("league", "")
            if league not in SUPPORTED_LEAGUES:
                continue
            s = Season(
                player_id=pid,
                year=int(r["year"]),
                league=league,
                level=r.get("level", "NPB"),
                team=r.get("team") or None,
                position=r.get("position") or "P",
                age=r.get("age") or None,
            )
            session.add(s)
            session.flush()
            session.add(PitchingStats(
                season_id=s.id,
                ip=float(r.get("ip", 0)),
                hits_allowed=int(r.get("h", 0)),
                earned_runs=int(r.get("er", 0)),
                walks=int(r.get("bb", 0)),
                strikeouts=int(r.get("so", 0)),
                home_runs_allowed=int(r.get("hr", 0)),
            ))
            n += 1
        session.commit()
    finally:
        session.close()
    logger.info("Ingested %d intl pitching rows from %s", n, path)
    return n
