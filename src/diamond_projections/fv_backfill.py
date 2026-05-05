"""Backfill historical FanGraphs FV grades from archived prospect-board pages.

The ``scouting_grades`` table currently holds ~1,121 rows almost entirely
from the *current* FG prospect board (draft years 2019-2023 dominate).
For Wave 3 #1 (a learned per-``(level_rank, fv_tier)`` calibrator), we
need at-the-time FV grades for HISTORICAL prospect cohorts so the
calibrator can learn outcome rates conditional on the FV the player
actually carried back when they were a prospect — not their current
"graduated, here's a placeholder" status.

The current ``ingest_scouting_grades`` in ``ingest.py`` hits FG's
``/api/prospects/board/data`` JSON endpoint, which only serves the
*current* board regardless of the ``draft=YYYY`` parameter (verified
2026-05-05: ``draft=2018`` returns Jordan Lawlar at top, an active
2026 prospect, not a 2018-era list). The historical archive lives at a
*different* URL — the Next.js page at
``/prospects/the-board/YYYY-prospect-list`` server-side renders the
archived board into ``__NEXT_DATA__``. Earliest valid year on that
URL is 2017; 2016 and earlier silently fall back to the current
board.

Source: ``https://www.fangraphs.com/prospects/the-board/<slug>`` where
slug is e.g. ``2018-prospect-list`` or ``2018-in-season-prospect-list``.
The data array lives at
``props.pageProps.dehydratedState.queries[N].state.data`` in the
``__NEXT_DATA__`` script tag.

Usage:
    from diamond_projections.fv_backfill import backfill
    backfill(years=[2017, 2018])

CLI:
    diamond backfill-fv --years 2017-2018
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

from sqlalchemy import select

from diamond_projections.db import Session
from diamond_projections.models import Player, ScoutingGrades

logger = logging.getLogger(__name__)

_BASE = "https://www.fangraphs.com/prospects/the-board"
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DEFAULT_RATE_LIMIT_S = 2.5  # spec mandates ≥2s between FG requests
_RETRY_ATTEMPTS = 3
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
    flags=re.DOTALL,
)

# Earliest year FG's archive serves on this URL pattern. 2016 and
# earlier slugs are accepted by the route handler but the page silently
# falls back to the CURRENT (2026) board — verified 2026-05-05 by
# comparing top-3 entries. If FG ever extends archive coverage, lower
# this bound; for now the function refuses earlier years to avoid
# silently inserting current-board grades under a historical year tag.
_EARLIEST_VALID_YEAR = 2017


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def _fetch_board(year: int, in_season: bool = False,
                 timeout_s: float = 30.0) -> str:
    """Fetch one (year, kind) board HTML page. Returns body text.

    Uses subprocess curl rather than httpx: not strictly required for
    FG (their endpoints don't seem to TLS-fingerprint), but it
    matches the ``bonus_backfill.py`` convention so a single shared
    UA / fingerprint footprint shows up at the source side.

    Backoff: exponential (2s, 4s, 8s) on transient errors. FG
    429-rate-limits sporadically; longer waits handled at the
    ``backfill`` level by ``rate_limit_s`` between requests.
    """
    slug = f"{year}-in-season-prospect-list" if in_season else f"{year}-prospect-list"
    url = f"{_BASE}/{slug}"
    last_err: Exception | None = None
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            result = subprocess.run(
                [
                    "curl", "-sSL",
                    "--max-time", str(int(timeout_s)),
                    "--retry", "0",
                    "-H", f"User-Agent: {_USER_AGENT}",
                    "-w", "%{http_code}",
                    url,
                ],
                capture_output=True, text=True, check=True,
            )
            body_with_code = result.stdout
            body, code_str = body_with_code[:-3], body_with_code[-3:]
            try:
                code = int(code_str)
            except ValueError:
                raise RuntimeError(f"curl trailer not numeric: {code_str!r}")
            if code >= 400:
                raise RuntimeError(f"HTTP {code} fetching {url}")
            return body
        except (subprocess.CalledProcessError, RuntimeError) as e:
            last_err = e
            wait = 2 ** (attempt + 1)
            logger.warning(
                "FG board %d fetch attempt %d failed (%s); retrying in %ds",
                year, attempt + 1, e, wait,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _extract_prospects(html: str, year: int) -> list[dict]:
    """Pull the prospect array out of the Next.js __NEXT_DATA__ blob.

    The page server-renders the dehydrated react-query cache into a
    JSON script tag. The prospect list is one of ``queries[].state.data``.
    We pick the first list whose entries carry ``FV_Current`` — only
    the prospect query has that field.

    Sanity-check against ``Season`` field. FG redirects unknown years
    to the current board WITHOUT changing the URL slug, so the returned
    array's ``Season`` field is the only reliable way to know which
    year FG actually served. Mismatch raises so caller can stop.
    """
    m = _NEXT_DATA_RE.search(html)
    if not m:
        raise RuntimeError(f"No __NEXT_DATA__ found for year {year}")
    data = json.loads(m.group(1))
    queries = (data.get("props", {})
                   .get("pageProps", {})
                   .get("dehydratedState", {})
                   .get("queries", []))
    arr = None
    for q in queries:
        d = q.get("state", {}).get("data")
        if (isinstance(d, list) and d and isinstance(d[0], dict)
                and "FV_Current" in d[0]):
            arr = d
            break
    if arr is None:
        raise RuntimeError(
            f"No FV_Current array in __NEXT_DATA__ for year {year}; "
            f"FG schema may have changed."
        )

    # FG silently redirects unknown years to current board. Verify
    # by checking the first entry's Season tag matches the request.
    sample_seasons = {p.get("Season") for p in arr[:20]}
    if sample_seasons and year not in sample_seasons:
        raise RuntimeError(
            f"Requested year {year} but FG returned Season={sample_seasons}. "
            f"Likely a silent redirect; refusing to insert."
        )
    return arr


def _parse_grade(grade_str) -> tuple[int | None, int | None]:
    """Parse '35 / 55' or '55' (or int) into (present, future)."""
    if grade_str is None:
        return None, None
    if isinstance(grade_str, (int, float)):
        v = int(grade_str)
        return v, v
    parts = str(grade_str).split("/")
    try:
        if len(parts) == 2:
            return int(parts[0].strip()), int(parts[1].strip())
        if len(parts) == 1:
            v = int(parts[0].strip())
            return v, v
    except (ValueError, TypeError):
        pass
    return None, None


def _parse_single_grade(val) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _excel_date_to_date(serial) -> date | None:
    if not serial:
        return None
    try:
        serial = int(float(serial))
        return date(1899, 12, 30) + timedelta(days=serial)
    except (ValueError, TypeError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# Matching + DB write
# ---------------------------------------------------------------------------
_SUFFIX_RE = re.compile(r",?\s+(Jr\.?|Sr\.?|II|III|IV)$", re.IGNORECASE)


def _normalize_name(name: str) -> str:
    """Strip generational suffixes ('Vladimir Guerrero, Jr.' →
    'Vladimir Guerrero'). FG uses comma + Jr.; our DB sometimes
    omits it. Matches the convention in ``bonus_backfill._normalize_name``
    but extended to handle the comma form FG specifically uses.
    """
    return _SUFFIX_RE.sub("", name).strip()


@dataclass
class FVBackfillReport:
    fetched_prospects: int = 0
    matched_players: int = 0
    inserted_rows: int = 0
    skipped_already_present: int = 0
    skipped_unmatched: list[tuple[int, str]] = field(default_factory=list)
    skipped_ambiguous: list[tuple[int, str]] = field(default_factory=list)
    by_year: dict[int, dict[str, int]] = field(default_factory=dict)


_HS_RE = re.compile(r"\b(HS|High School|H\.S\.)\b", re.IGNORECASE)


def _school_type(fg: dict) -> str | None:
    """Pull school_type, with a couple of historical-board fallbacks.

    Current FG boards expose ``School_Type`` directly (values: HS,
    4YR, JUCO, J2, DII, DIII, NAIA). The 2018 archive does NOT — it
    only has a free-text ``School`` plus ``Draft`` (e.g. ``"2nd rd
    2016"`` for US picks, ``"J2 2017"`` for international amateurs).

    Conservative fallback:
      1. ``School_Type`` if present.
      2. ``Draft`` field starts with ``J2`` → ``"J2"``.
      3. ``School`` string contains ``HS`` / ``High School`` → ``"HS"``.
      4. Otherwise None — better null than guessing 4YR vs JUCO from
         a school name.
    """
    direct = fg.get("School_Type")
    if direct:
        return direct
    draft = (fg.get("Draft") or "").strip()
    if draft.startswith("J2"):
        return "J2"
    school = (fg.get("School") or "").strip()
    if school and _HS_RE.search(school):
        return "HS"
    return None


def _variance_normalize(v) -> str | None:
    """Map FG variance shorthand (Low / Med / High) to the canonical
    label the current board uses (Low / Medium / High)."""
    if not v:
        return None
    s = str(v).strip()
    if s.lower() in ("med", "medium"):
        return "Medium"
    if s.lower() == "low":
        return "Low"
    if s.lower() == "high":
        return "High"
    return s  # unknown labels — pass through


# 2018 board uses ``Sign_Bonus`` (and current does too); historical
# boards may also expose ``Bonus`` or omit it entirely.
_BONUS_KEYS = ("Sign_Bonus", "Bonus", "Signing_Bonus")


def _signed_bonus(fg: dict) -> int | None:
    for k in _BONUS_KEYS:
        v = fg.get(k)
        if v not in (None, "", 0):
            return _parse_single_grade(v)
    return None


def _build_grade_record(fg: dict, year: int) -> dict:
    """Map a FG prospect dict → ScoutingGrades constructor kwargs.

    Tolerates schema drift across archive years — present/future grades
    parsed via ``_parse_grade`` regardless of slash format, school_type
    falls back to ``Draft`` token, signed bonus tries multiple keys.
    """
    hit_p, hit_f = _parse_grade(fg.get("Hit"))
    raw_p, raw_f = _parse_grade(fg.get("Raw"))
    spd_p, spd_f = _parse_grade(fg.get("Spd"))
    fld_p, fld_f = _parse_grade(fg.get("Fld"))
    game_p, game_f = _parse_grade(fg.get("Game"))
    return {
        "fg_player_id": str(fg.get("PlayerId") or ""),
        "fg_minor_master_id": str(fg.get("minorMasterId") or ""),
        "fv": _parse_single_grade(fg.get("FV_Current")),
        "ovr_rank": _parse_single_grade(fg.get("Ovr_Rank")),
        "org_rank": _parse_single_grade(fg.get("Org_Rank")),
        "hit_present": hit_p, "hit_future": hit_f,
        "raw_present": raw_p, "raw_future": raw_f,
        "spd_present": spd_p, "spd_future": spd_f,
        "fld_present": fld_p, "fld_future": fld_f,
        "game_present": game_p, "game_future": game_f,
        # FB/CB/SL/CH may be either single-int ("55") or paired
        # ("50 / 60"); the schema only stores one int, so use future
        # grade when paired.
        "fb_grade": _parse_grade(fg.get("FB"))[1],
        "cb_grade": _parse_grade(fg.get("CB"))[1],
        "sl_grade": _parse_grade(fg.get("SL"))[1],
        "ch_grade": _parse_grade(fg.get("CH"))[1],
        "cmd_grade": _parse_grade(fg.get("CMD"))[1],
        "school_type": _school_type(fg),
        "variance": _variance_normalize(fg.get("Variance")),
        "signed_bonus": _signed_bonus(fg),
        # Encode the snapshot year in data_source so the historical
        # rows are queryable separately from the current-board rows
        # (which are tagged plain "fangraphs").
        "data_source": f"fangraphs_{year}",
    }


def _match_player(name_lookup: dict, fg: dict) -> Player | None | str:
    """Match a FG entry to a Player via name + age/DOB.

    Tries multiple name keys in order:
      1. ``playerName`` (the display form FG uses, e.g.
         ``"Vladimir Guerrero Jr."``) — matches our DB convention
         most closely on suffixed names.
      2. ``FirstName + " " + LastName`` exact form
         (e.g. ``"Vladimir Guerrero, Jr."``).
      3. Suffix-normalized form (strips trailing Jr./Sr./II/III/IV).

    On multiple candidates, disambiguate by birth date (within 1
    year). Historical FG boards (verified 2018) lack ``BirthDate``
    but expose ``Age`` as a string; we fall back to ``Age``-based
    age matching (within 1 year of the player's age in the snapshot
    year). Returns Player, ``"ambiguous"``, or None.
    """
    first = (fg.get("FirstName") or "").strip()
    last = (fg.get("LastName") or "").strip()
    display = (fg.get("playerName") or "").strip()
    if not first or not last:
        return None
    fg_full = f"{first} {last}"
    fg_birth = _excel_date_to_date(fg.get("BirthDate"))
    try:
        fg_age = int(fg.get("Age")) if fg.get("Age") else None
    except (ValueError, TypeError):
        fg_age = None

    keys = []
    if display:
        keys.append(display.lower())
    keys.append(fg_full.lower())
    keys.append(_normalize_name(fg_full).lower())
    keys.append(_normalize_name(display).lower() if display else "")

    seen_keys = set()
    for key in keys:
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        candidates = name_lookup.get(key, [])
        if not candidates:
            continue
        if len(candidates) == 1:
            return candidates[0]
        # Multiple — try DOB first, then Age.
        if fg_birth:
            for c in candidates:
                if c.birth_date and abs((c.birth_date - fg_birth).days) < 365:
                    return c
        if fg_age:
            for c in candidates:
                if not c.birth_date:
                    continue
                # Estimate the player's age as of the FG snapshot
                # year (close enough; ages on FG are integer-rounded).
                est_age = (date(fg.get("Season") or date.today().year, 7, 1)
                           - c.birth_date).days // 365
                if abs(est_age - fg_age) <= 1:
                    return c
        return "ambiguous"
    return None


def backfill(
    years: Iterable[int],
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
    in_season: bool = False,
) -> FVBackfillReport:
    """Run the FV backfill across ``years``.

    For each year, fetches the archived board page, extracts the
    prospect array, matches each prospect to a Player row, and INSERTS
    a new ScoutingGrades row IFF the player has no existing row.
    Existing rows are NEVER mutated (per the bounded-scope spec).

    The ``ScoutingGrades.player_id`` UNIQUE constraint means we can't
    store BOTH the at-the-time and current FV for the same player on
    one row — current-prospect rows are left alone, and we only add
    historical FV for graduated/washed-out players the current board
    no longer covers. That's exactly the cohort the learned-calibrator
    work needs (current prospects already have current FV; the gap is
    historical outcome data).

    Side effects: per-year DB commit so a mid-run failure doesn't
    roll back already-saved years.
    """
    bad_years = [y for y in years if y < _EARLIEST_VALID_YEAR]
    if bad_years:
        raise ValueError(
            f"FG board archive only goes back to {_EARLIEST_VALID_YEAR} "
            f"(earlier years silently redirect to current board). "
            f"Refusing years: {bad_years}"
        )

    report = FVBackfillReport()
    session = Session()
    try:
        # Build name lookup once — the player table is ~50k rows so
        # this is faster than per-prospect queries even on the first
        # year. Keys are lowercased + suffix-normalized.
        all_players = session.query(Player).all()
        name_lookup: dict[str, list[Player]] = defaultdict(list)
        for p in all_players:
            full = (p.name_full or "").strip()
            if not full:
                continue
            name_lookup[full.lower()].append(p)
            norm = _normalize_name(full).lower()
            if norm != full.lower():
                name_lookup[norm].append(p)

        # Pre-load existing player_id set so we don't issue per-prospect
        # SELECTs against scouting_grades.
        existing_player_ids: set[int] = set(
            r[0] for r in session.execute(
                select(ScoutingGrades.player_id)
            ).all()
        )
        logger.info(
            "FV backfill: %d Players in lookup, %d existing scouting_grades rows",
            len(all_players), len(existing_player_ids),
        )

        for year in years:
            year_stats = {"fetched": 0, "matched": 0,
                          "inserted": 0, "already_present": 0}
            try:
                logger.info("Fetching FG board: year=%d in_season=%s",
                            year, in_season)
                html = _fetch_board(year, in_season=in_season)
                prospects = _extract_prospects(html, year)
            except Exception:
                logger.exception("Year %d fetch/parse failed; skipping.", year)
                continue

            year_stats["fetched"] = len(prospects)
            report.fetched_prospects += len(prospects)
            logger.info("  parsed %d prospects from %d board",
                        len(prospects), year)

            for fg in prospects:
                matched = _match_player(name_lookup, fg)
                first = (fg.get("FirstName") or "").strip()
                last = (fg.get("LastName") or "").strip()
                fg_full = f"{first} {last}".strip()

                if matched == "ambiguous":
                    report.skipped_ambiguous.append((year, fg_full))
                    continue
                if matched is None:
                    report.skipped_unmatched.append((year, fg_full))
                    continue

                year_stats["matched"] += 1
                report.matched_players += 1

                if matched.id in existing_player_ids:
                    year_stats["already_present"] += 1
                    report.skipped_already_present += 1
                    continue

                grade_data = _build_grade_record(fg, year)
                # Skip if no FV — useless for the calibrator goal
                if grade_data["fv"] is None:
                    continue

                sg = ScoutingGrades(player_id=matched.id, **grade_data)
                session.add(sg)
                # Add to set so a later year doesn't try to insert again
                # for the same player (e.g. Acuña on both 2017 + 2018).
                existing_player_ids.add(matched.id)
                year_stats["inserted"] += 1
                report.inserted_rows += 1

            try:
                session.commit()
                logger.info(
                    "  year %d committed: %d/%d matched, %d inserted, "
                    "%d already present",
                    year, year_stats["matched"], year_stats["fetched"],
                    year_stats["inserted"], year_stats["already_present"],
                )
            except Exception:
                session.rollback()
                logger.exception("year %d commit failed; rolled back", year)
                raise
            report.by_year[year] = year_stats

            time.sleep(rate_limit_s)
    finally:
        session.close()
    return report
