"""Injury ingest from MLB StatsAPI transactions.

The /api/v1/transactions endpoint returns every "Status Change" — IL
placements, activations, etc. — for both MLB and MiLB teams from
2010 forward. Each transaction has:

  - ``person.id``   — MLBAM player ID (matches Player.mlb_id)
  - ``description`` — free text, e.g. "St. Lucie Mets placed RHP Jorge
                      Rodriguez on the 60-day injured list. Right
                      shoulder strain."
  - ``effectiveDate`` / ``resolutionDate`` — used to compute days_missed

We filter for placements (description contains "injured list" or
"disabled list"), parse out the IL type ("7-day", "10-day", "15-day",
"60-day", "full-season"), and extract injury keywords from the trailing
sentence.

This replaces the older CSV-only ``injury_loader``: the StatsAPI is
free, structured, and covers minor-league IL events back to 2010 — the
sweet spot for the model's pool window.
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import httpx

from diamond_projections.db import Session
from diamond_projections.models import Player, PlayerInjury

logger = logging.getLogger(__name__)

_BASE_URL = "https://statsapi.mlb.com/api/v1/transactions"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36"
}

# Patterns for IL-type extraction
_IL_TYPE_RE = re.compile(
    r"\b(7-day|10-day|15-day|60-day|full-season|day-to-day|paternity|bereavement)\b"
    r".{0,40}?(injured list|disabled list)",
    re.IGNORECASE,
)

# Map of common keywords to short injury_type tags
_INJURY_KEYWORDS = [
    # Pitching arm
    ("Tommy John", "tj"),
    ("UCL", "tj"),
    ("ulnar collateral", "tj"),
    ("elbow", "elbow"),
    ("shoulder", "shoulder"),
    ("forearm", "forearm"),
    ("rotator cuff", "shoulder"),
    ("labrum", "shoulder"),
    # Lower body
    ("hamstring", "hamstring"),
    ("quad", "quad"),
    ("groin", "groin"),
    ("knee", "knee"),
    ("ankle", "ankle"),
    ("calf", "calf"),
    ("foot", "foot"),
    ("hip", "hip"),
    # Upper body / hand
    ("oblique", "oblique"),
    ("wrist", "wrist"),
    ("hand", "hand"),
    ("finger", "finger"),
    ("thumb", "thumb"),
    ("back", "back"),
    ("neck", "neck"),
    # Other
    ("concussion", "concussion"),
    ("covid", "covid"),
]


def _classify_injury(description: str) -> str | None:
    """Return a short injury_type tag (e.g. 'tj', 'shoulder', 'hamstring').
    Returns None if no recognized keyword. The description's last
    sentence usually carries the body part — we scan the whole string
    case-insensitively."""
    desc = description.lower()
    for kw, tag in _INJURY_KEYWORDS:
        if kw.lower() in desc:
            return tag
    return None


def _il_severity(description: str) -> tuple[str | None, int | None]:
    """Return (severity, suggested_days) parsed from the description's
    IL-type token. ``severity`` is one of {minor, moderate,
    season-ending}; ``suggested_days`` is the IL-type's nominal
    duration as a fallback when effectiveDate-resolutionDate isn't
    available.
    """
    m = _IL_TYPE_RE.search(description)
    if not m:
        return (None, None)
    il_type = m.group(1).lower()
    if il_type in ("7-day", "10-day"):
        return ("minor", 10)
    if il_type == "15-day":
        return ("minor", 15)
    if il_type == "60-day":
        return ("moderate", 60)
    if il_type == "full-season":
        return ("season-ending", 162)
    if il_type in ("day-to-day", "paternity", "bereavement"):
        return ("minor", 3)
    return (None, None)


def _is_il_placement(tx: dict) -> bool:
    """True iff this transaction places a player on an injured list.
    StatsAPI also has activation events ('reinstated from the IL') —
    we want only placements, not the matching activation."""
    desc = (tx.get("description") or "").lower()
    if not ("injured list" in desc or "disabled list" in desc):
        return False
    # Activations — skip
    if "reinstated" in desc or "activated" in desc or "transferred" in desc:
        return False
    # Placements
    if "placed" in desc or "moved" in desc:
        return True
    return False


def fetch_injuries_year(year: int, *,
                       client: httpx.Client | None = None) -> list[dict]:
    """Pull all IL-placement transactions for a single calendar year.

    StatsAPI rate-limits aren't aggressive, but we chunk by month to
    keep the response payload manageable (April 2024 alone = 1.5MB)
    and to surface partial-year errors.
    """
    own = client is None
    if own:
        client = httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0),
                              headers=_HEADERS, follow_redirects=True)
    try:
        out: list[dict] = []
        for month in range(1, 13):
            start = date(year, month, 1)
            # Last day of month
            if month == 12:
                end = date(year, 12, 31)
            else:
                end = date(year, month + 1, 1) - timedelta(days=1)
            url = (
                f"{_BASE_URL}"
                f"?startDate={start.isoformat()}&endDate={end.isoformat()}"
            )
            try:
                r = client.get(url)
                r.raise_for_status()
                data = r.json()
            except (httpx.HTTPError, ValueError) as e:
                logger.warning(
                    "transactions fetch %s failed: %s", url, e,
                )
                continue
            for tx in data.get("transactions", []):
                if _is_il_placement(tx):
                    out.append(tx)
        return out
    finally:
        if own:
            client.close()


def _days_missed(tx: dict, severity_default: int | None) -> int | None:
    """Compute days missed from effectiveDate -> resolutionDate.
    Falls back to the IL-type's nominal duration if dates are absent
    or equal (open-ended IL stint)."""
    eff = tx.get("effectiveDate")
    res = tx.get("resolutionDate")
    if eff and res and eff != res:
        try:
            eff_d = date.fromisoformat(eff)
            res_d = date.fromisoformat(res)
            d = (res_d - eff_d).days
            if d > 0:
                return d
        except (ValueError, TypeError):
            pass
    return severity_default


def ingest_injuries(start_year: int = 2010,
                    end_year: int | None = None) -> dict:
    """Backfill IL placements from StatsAPI transactions for the given
    year range. Returns counts dict.

    Idempotent on (player_id, year, injury_type, days_missed) — duplicates
    are skipped via the ``source`` tag we stamp.
    """
    if end_year is None:
        end_year = date.today().year
    if start_year > end_year:
        raise ValueError(f"start_year {start_year} > end_year {end_year}")

    session = Session()
    mlb_to_pid = {
        int(p.mlb_id): int(p.id)
        for p in session.query(Player).all()
        if p.mlb_id is not None
    }
    logger.info("Loaded %d MLB-id -> player-id mappings", len(mlb_to_pid))

    # Skip pairs we've already ingested via this scraper. ``source``
    # carries the tx id so re-runs are no-ops.
    existing_sources = {
        s for (s,) in session.query(PlayerInjury.source).distinct().all()
        if s and s.startswith("statsapi:")
    }
    logger.info("Skipping %d already-ingested IL events", len(existing_sources))

    inserted = 0
    skipped_no_player = 0
    skipped_dup = 0
    fetched = 0
    try:
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0),
                          headers=_HEADERS, follow_redirects=True) as client:
            for year in range(start_year, end_year + 1):
                logger.info("Fetching IL transactions for %d...", year)
                events = fetch_injuries_year(year, client=client)
                fetched += len(events)
                logger.info("  %d IL placements in %d", len(events), year)
                for tx in events:
                    person = tx.get("person") or {}
                    mlbam_id = person.get("id")
                    if mlbam_id is None:
                        continue
                    pid = mlb_to_pid.get(int(mlbam_id))
                    if pid is None:
                        skipped_no_player += 1
                        continue

                    source_key = f"statsapi:{tx.get('id')}"
                    if source_key in existing_sources:
                        skipped_dup += 1
                        continue

                    desc = tx.get("description") or ""
                    severity, default_days = _il_severity(desc)
                    days = _days_missed(tx, default_days)
                    injury_type = _classify_injury(desc)

                    session.add(PlayerInjury(
                        player_id=pid,
                        year=year,
                        injury_type=injury_type,
                        severity=severity,
                        days_missed=days,
                        notes=desc[:512],
                        source=source_key,
                    ))
                    inserted += 1
                # Commit per-year so a mid-loop crash doesn't lose
                # everything.
                session.commit()
                existing_sources.update({
                    f"statsapi:{tx.get('id')}" for tx in events
                })

    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

    logger.info(
        "Injury ingest complete: %d fetched, %d inserted, %d dup-skipped, "
        "%d no-player-match",
        fetched, inserted, skipped_dup, skipped_no_player,
    )
    return {
        "fetched": fetched,
        "inserted": inserted,
        "skipped_duplicate": skipped_dup,
        "skipped_no_player": skipped_no_player,
    }
