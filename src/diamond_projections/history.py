"""Persist per-player projection history so cards can show run-over-run
WAR deltas ("↑ 1.2 WAR vs last run").

Stored as a JSONL file at data/projection_history.jsonl. Each line is a
single projection snapshot:

    {"player_id": 123, "run_date": "2026-04-21",
     "career_war": 25.3, "peak_war": 4.7, "headline_tier": "Elite"}

Cards pull the most recent OTHER (i.e. prior-run) record for a player
to compute delta vs. current.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

from diamond_projections.config import DATA_DIR

logger = logging.getLogger(__name__)

HISTORY_PATH = DATA_DIR / "projection_history.jsonl"


def append_snapshot(player_id: int, projection: dict,
                    run_date: str | None = None) -> None:
    """Append one projection record to the history JSONL."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "player_id": int(player_id),
        "run_date": run_date or date.today().isoformat(),
        "career_war": float(projection.get("projected_career_war") or 0.0),
        "peak_war": float(projection.get("projected_peak_war") or 0.0),
        "headline_tier": projection.get("headline_tier") or projection.get("role_tier"),
    }
    with open(HISTORY_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")


def previous_snapshot(player_id: int,
                      before_date: str | None = None) -> dict | None:
    """Return the MOST RECENT history row for player_id whose run_date
    is strictly before ``before_date`` (default: today). None if none
    exist yet.
    """
    if not HISTORY_PATH.exists():
        return None
    target = before_date or date.today().isoformat()
    latest = None
    with open(HISTORY_PATH) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(r.get("player_id", -1)) != int(player_id):
                continue
            if r.get("run_date") >= target:
                continue
            if latest is None or r["run_date"] > latest["run_date"]:
                latest = r
    return latest


def run_over_run_delta(player_id: int, current_projection: dict) -> dict | None:
    """Return {delta_career_war, delta_peak_war, prev_run_date} or None.

    "Previous run" means the most recent snapshot whose run_date is
    strictly before the latest snapshot's run_date for this player. Using
    `previous_snapshot(before_date=today)` was wrong — yesterday's snapshot
    is the one we just took ("this run"), so the delta has to compare
    against the run before THAT, not before today.
    """
    if not HISTORY_PATH.exists():
        return None
    snaps: list[dict] = []
    with open(HISTORY_PATH) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(r.get("player_id", -1)) != int(player_id):
                continue
            snaps.append(r)
    if not snaps:
        return None
    snaps.sort(key=lambda r: r["run_date"])
    latest_date = snaps[-1]["run_date"]
    prior = [r for r in snaps if r["run_date"] < latest_date]
    if not prior:
        return None
    prev = prior[-1]
    curr_career = float(current_projection.get("projected_career_war") or 0.0)
    curr_peak = float(current_projection.get("projected_peak_war") or 0.0)
    return {
        "delta_career_war": curr_career - prev["career_war"],
        "delta_peak_war": curr_peak - prev["peak_war"],
        "prev_run_date": prev["run_date"],
    }
