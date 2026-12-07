"""Qualifying-offer history (hand-kept reference list).

A player can receive the qualifying offer (QO) only once in his career, so a
free agent who already got one is not a QO candidate. MLB publishes no feed of
QOs, so ``data/reference/qualifying_offers.csv`` is compiled by hand from
MLB.com's yearly QO decision pages: one row per offer, keyed by MLBAM id.
``offseason`` is the season just ended (QOs made in November 2026, for 2027,
are offseason 2026). Add each November's offers when they are announced.
"""
from __future__ import annotations

import csv
from pathlib import Path

from diamond_projections.config import DATA_DIR

QO_CSV = DATA_DIR / "reference" / "qualifying_offers.csv"


def load(path: Path | str = QO_CSV) -> dict[int, list[dict]]:
    """{mlbam: [{offseason, club, decision}, ...]} sorted by offseason.

    A missing file gives an empty dict (no history known)."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[int, list[dict]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["mlbam_id"]), []).append(
                {"offseason": int(r["offseason"]), "club": r["club"], "decision": r["decision"]})
    for v in out.values():
        v.sort(key=lambda q: q["offseason"])
    return out
