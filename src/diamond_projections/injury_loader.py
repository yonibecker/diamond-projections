"""Injury CSV loader.

Free structured injury data is limited, so this module provides a
straightforward CSV ingest path rather than a scraper. A user can
drop in a hand-curated file (or one scraped from a paid source like
ProSportsTransactions / BaseballHQ) and we'll persist it.

Expected columns (header row):

    player_mlb_id, year, injury_type, severity, days_missed, notes, source

Where:
  - ``player_mlb_id`` — MLB statsapi ID (we resolve to internal player_id)
  - ``year`` — calendar year of the event (int, optional)
  - ``injury_type`` — short tag ("TJ", "shoulder", "knee", "hamstring", ...)
  - ``severity`` — one of {"minor", "moderate", "season-ending",
                           "career-ending"}
  - ``days_missed`` — integer, optional
  - ``notes`` — free text
  - ``source`` — where this came from (URL, file name, analyst name)

Rows with unknown player_mlb_id are silently skipped; duplicates
(same player × year × injury_type) are not prevented — caller should
dedupe upstream.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from diamond_projections.db import Session
from diamond_projections.models import Player, PlayerInjury

logger = logging.getLogger(__name__)


def load_injury_csv(path: Path | str) -> int:
    """Load injury records from a CSV. Returns rows inserted."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if df.empty:
        return 0

    session = Session()
    mlb_to_pid = {
        int(p.mlb_id): int(p.id)
        for p in session.query(Player).all()
        if p.mlb_id is not None
    }

    n = 0
    try:
        for _, r in df.iterrows():
            pid = mlb_to_pid.get(int(r.get("player_mlb_id", -1)))
            if pid is None:
                continue
            injury = PlayerInjury(
                player_id=pid,
                year=int(r["year"]) if pd.notna(r.get("year")) else None,
                injury_type=str(r.get("injury_type") or "") or None,
                severity=str(r.get("severity") or "") or None,
                days_missed=(int(r["days_missed"])
                             if pd.notna(r.get("days_missed")) else None),
                notes=str(r.get("notes") or "") or None,
                source=str(r.get("source") or "") or None,
            )
            session.add(injury)
            n += 1
        session.commit()
    finally:
        session.close()

    logger.info("Ingested %d injury rows from %s", n, path)
    return n
