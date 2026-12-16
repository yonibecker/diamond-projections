"""Ingest the FanGraphs amateur-draft board into Player + ScoutingGrades.

Populates `players` and `scouting_grades` rows for an upcoming amateur
draft class (HS + 4YR US prospects, plus the rare J2/UDFA tag if it
shows up). Foundation for the predraft.py mock-draft tool — that
model needs Draft+0 features (FV, tools, height/weight, school_type)
*before* the player has any pro stats. Until this ingest ran, the
2026 amateur class wasn't in the DB at all (`predraft.py` could
project a draftee but had no draftees to project).

Source: ``https://www.fangraphs.com/prospects/the-board/<year>-mlb-draft``.
This is a SEPARATE board from ``<year>-prospect-list`` — the prospect
list shows already-signed pro prospects (Konnor Griffin et al.); the
mlb-draft board is the upcoming-class scouting list. Both server-side
render their data into ``__NEXT_DATA__`` the same way the
``fv_backfill.py`` archive endpoint does, so the parsing is shared.

The board's row count tracks the publication cycle: pre-cycle (early
fall) it's a sparse top-50 preview; mid-cycle (spring) FG expands to
the full 200-300-deep ranking. As of 2026-05-05 the 2026 board
holds 51 prospects with a top FV of 55 — early-cycle. Re-run this
ingest once FG publishes the deeper update (typically late spring),
which will pick up the marquee names everyone expects to be at the
top (Holliday / Parker / Arnold for the 2026 class). The
update-instead-of-skip semantics in `_upsert_player` /
`_upsert_grades` mean a re-run refreshes ranks/grades on existing
rows without duplicating.

Player creation strategy. Amateurs have no MLB ID — `Player.mlb_id`
is `unique nullable=False` so we can't use NULL. We use a synthetic
`mlb_id = 9_000_000 + fg_id`, where ``fg_id`` is the integer ``ID``
field FG assigns each draft-board entry (NOT ``PlayerId``, which is
the alphanumeric scout-assigned form ``"sa3028866"`` for amateurs
and is non-unique on the early-cycle 2026 board — 31 unique strings
across 51 entries, with ``None`` for ~20 of them). ``ID`` is always
int, always unique, and currently sits in the 2.7M range, so the 9M
offset keeps us well above the live MLB ID ceiling (~840k as of
2026-05-05). If the player is later drafted and gets a real MLB ID,
the daily-ingest match-by-name step will create a parallel row — at
that point a manual reconciliation drops the synthetic.

CLI:
    diamond ingest-amateur-class --year 2026

Idempotent: re-running upserts (no duplicate rows). Per the project
spec, ≥2.5s rate limit between FG fetches — only one fetch happens
per run today, but the constant is kept for symmetry with
`fv_backfill.py`.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy import select

from diamond_projections.db import Session
from diamond_projections.models import Player, ScoutingGrades

logger = logging.getLogger(__name__)


_BASE = "https://www.fangraphs.com/prospects/the-board"
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DEFAULT_RATE_LIMIT_S = 2.5
_RETRY_ATTEMPTS = 3
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
    flags=re.DOTALL,
)

# Synthetic mlb_id offset for amateur draftees without a real MLB ID.
# FG PlayerId space is ~35k today; 9M offset puts us well above the
# real MLB ID ceiling (~840k as of 2026-05-05). Same offset is safe
# across years — FG PlayerIds are stable identifiers.
_SYNTHETIC_MLB_ID_OFFSET = 9_000_000

# Slug used by FG. Verified 2026-05-05 — listed in the directory at
# /prospects/the-board next to the per-year prospect-list slugs.
_DRAFT_SLUG_TEMPLATE = "{year}-mlb-draft"


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
class BoardBlockedError(RuntimeError):
    """FanGraphs answered 403 (its Cloudflare challenge)."""


def _fetch_draft_board(year: int, timeout_s: float = 30.0) -> str:
    """Fetch the FG amateur-draft board HTML for ``year``.

    Mirrors `fv_backfill._fetch_board` mechanics (curl subprocess,
    exponential backoff, captured trailing HTTP code) but hits the
    `<year>-mlb-draft` slug instead of the prospect-list slug.
    """
    slug = _DRAFT_SLUG_TEMPLATE.format(year=year)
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
            if code == 403:
                # Cloudflare's bot challenge: retrying won't clear it.
                raise BoardBlockedError(f"HTTP 403 fetching {url}")
            if code >= 400:
                raise RuntimeError(f"HTTP {code} fetching {url}")
            return body
        except BoardBlockedError:
            raise
        except (subprocess.CalledProcessError, RuntimeError) as e:
            last_err = e
            wait = 2 ** (attempt + 1)
            logger.warning(
                "FG draft board %d fetch attempt %d failed (%s); "
                "retrying in %ds", year, attempt + 1, e, wait,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _extract_prospects(html: str, year: int) -> list[dict]:
    """Pull the prospect array out of __NEXT_DATA__.

    Same shape rule as `fv_backfill._extract_prospects` — find the
    first `queries[*].state.data` list whose entries carry
    ``FV_Current``. Verifies ``Type`` matches ``"<year> Draft"`` to
    catch a silent redirect to the prospect-list board (which would
    have ``Type='<year> Report'``). Without this guard a 2027 query
    that FG doesn't yet recognize might silently 200 with the
    current prospect-list (verified empirically — they don't 404,
    they fall back).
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
            f"No FV_Current array in __NEXT_DATA__ for {year}-mlb-draft; "
            f"FG schema may have changed."
        )

    expected_type = f"{year} Draft"
    type_counts = Counter(p.get("Type") for p in arr)
    if expected_type not in type_counts:
        raise RuntimeError(
            f"Expected Type={expected_type!r} on {year}-mlb-draft board "
            f"but got {dict(type_counts)}. Likely a silent redirect to "
            f"the prospect-list board; refusing to insert."
        )
    return arr


# ---------------------------------------------------------------------------
# Field parsers
# ---------------------------------------------------------------------------
def _parse_grade(grade_str) -> tuple[int | None, int | None]:
    """Parse '35 / 55' or '55' (or int) into (present, future).

    Forked from `fv_backfill._parse_grade` to avoid an import dep
    on a backfill-specific module.
    """
    if grade_str is None or grade_str == "":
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
    if val in (None, ""):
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
# Position / position-group mapping
# ---------------------------------------------------------------------------
# Pitcher position codes across both amateur sources. FG uses SP /
# SIRP / RP / MIRP / P; MLB Pipeline uses RHP / LHP. Kept as a single
# union here (and re-exported to ``pipeline_ingest``) so the two
# modules can't drift apart and miss-classify a pitcher whose source
# emits a code outside its own native vocabulary.
_PITCHER_POSITIONS = frozenset(
    {"SP", "SIRP", "RP", "MIRP", "P", "RHP", "LHP"}
)
# Non-pitcher position groups — `features._position_group` covers
# hitters but doesn't classify pitchers into SP/RP. Done locally.
_POSITION_GROUP_MAP = {
    "C": "C",
    "1B": "CI", "3B": "CI",
    "2B": "MI", "SS": "MI",
    "OF": "OF", "LF": "OF", "CF": "OF", "RF": "OF",
    "DH": "CI",
}


def _is_pitcher(position: str | None, player_type: str | None) -> bool:
    """True if the prospect is a pitcher.

    Two signals — ``Position`` and ``Player_Type`` — used together
    because FG's draft board tags ``Player_Type`` (HSp/COLp vs
    HSh/COLh) cleanly even when the position string is missing.
    """
    if position and position.upper() in _PITCHER_POSITIONS:
        return True
    if player_type and player_type.lower().endswith("p"):
        return True
    return False


def _position_group(position: str | None, is_pitcher: bool) -> str:
    if is_pitcher:
        # Default amateur pitchers to SP — most amateurs ranked on
        # FG's board are starters by training; relief assignment
        # comes later. SIRP amateurs go to SP too (swingman-leaning
        # starters).
        return "SP"
    return _POSITION_GROUP_MAP.get((position or "").upper(), "OF")


# ---------------------------------------------------------------------------
# Player + ScoutingGrades upsert
# ---------------------------------------------------------------------------
def _build_player_kwargs(fg: dict, year: int) -> dict | None:
    """Map a FG draft-board entry → Player constructor kwargs.

    Returns None if the entry lacks an FG PlayerId (we need it to
    derive the synthetic mlb_id).
    """
    # ``ID`` is the always-int, always-unique key on the draft board.
    # ``PlayerId`` is the alphanumeric "sa…" string (FG's amateur
    # scout-assigned form), which is None for ~40% of entries and
    # non-unique among the rest — useless as a synthetic-mlb_id seed.
    fg_id = fg.get("ID")
    if not isinstance(fg_id, int):
        return None
    synthetic_mlb_id = _SYNTHETIC_MLB_ID_OFFSET + fg_id

    first = (fg.get("FirstName") or "").strip().rstrip("*").strip()
    last = (fg.get("LastName") or "").strip().rstrip("*").strip()
    display = (fg.get("playerName") or f"{first} {last}").strip()
    # FG marks already-signed prior-year draftees on the current board with
    # a trailing asterisk (e.g. "Chris Rembert*"). The asterisk blocked
    # name-based dedup against the existing real-MLB-ID Player row,
    # producing parallel synthetic + real rows for the same human.
    display = display.rstrip("*").strip()
    if not first or not last:
        return None

    position = (fg.get("Position") or "").strip().upper() or None
    is_p = _is_pitcher(position, fg.get("Player_Type"))
    pg = _position_group(position, is_p)

    bd = _excel_date_to_date(fg.get("BirthDate"))
    height = _parse_single_grade(fg.get("Height"))  # already inches
    weight = _parse_single_grade(fg.get("Weight"))
    bats = (fg.get("Bats") or "").strip().upper() or None
    throws = (fg.get("Throws") or "").strip().upper() or None
    if bats and bats not in {"R", "L", "S"}:
        bats = None
    if throws and throws not in {"R", "L"}:
        throws = None

    country = (fg.get("Country") or "USA").strip() or "USA"

    # primary_position truncated to fit the VARCHAR(2) column.
    # SIRP / SP / RP map to themselves where they fit; SIRP doesn't,
    # so it gets stored as SP (the Player.is_pitcher boolean carries
    # the rest of the signal anyway).
    pp = position if position and len(position) <= 2 else (
        "SP" if is_p else (position[:2] if position else None)
    )

    return {
        "mlb_id": synthetic_mlb_id,
        "name_first": first,
        "name_last": last,
        "name_full": display,
        "birth_date": bd,
        "height_inches": height,
        "weight_lbs": weight,
        "bats": bats,
        "throws": throws,
        "draft_year": year,
        "draft_round": None,
        "draft_pick": None,
        "country": country,
        "primary_position": pp,
        "position_group": pg,
        "is_pitcher": is_p,
    }


def _build_grade_kwargs(fg: dict) -> dict:
    hit_p, hit_f = _parse_grade(fg.get("Hit"))
    raw_p, raw_f = _parse_grade(fg.get("Raw"))
    spd_p, spd_f = _parse_grade(fg.get("Spd"))
    fld_p, fld_f = _parse_grade(fg.get("Fld"))
    game_p, game_f = _parse_grade(fg.get("Game"))
    return {
        "fg_player_id": str(fg.get("PlayerId") or fg.get("ID") or ""),
        "fg_minor_master_id": str(fg.get("minorMasterId") or ""),
        "fv": _parse_single_grade(fg.get("FV_Current")),
        # DraftRank is the canonical ranking field on the draft board
        # (Ovr_Rank is 0 for every entry). cRank is identical so we
        # don't need it.
        "ovr_rank": _parse_single_grade(fg.get("DraftRank")),
        "org_rank": None,
        "hit_present": hit_p, "hit_future": hit_f,
        "raw_present": raw_p, "raw_future": raw_f,
        "spd_present": spd_p, "spd_future": spd_f,
        "fld_present": fld_p, "fld_future": fld_f,
        "game_present": game_p, "game_future": game_f,
        "fb_grade": _parse_grade(fg.get("FB"))[1],
        "cb_grade": _parse_grade(fg.get("CB"))[1],
        "sl_grade": _parse_grade(fg.get("SL"))[1],
        "ch_grade": _parse_grade(fg.get("CH"))[1],
        "cmd_grade": _parse_grade(fg.get("CMD"))[1],
        "school_type": fg.get("School_Type"),
        "variance": fg.get("Variance"),
        "signed_bonus": _parse_single_grade(fg.get("Sign_Bonus")),
        "data_source": "fangraphs",
    }


@dataclass
class AmateurIngestReport:
    year: int = 0
    fetched_prospects: int = 0
    players_created: int = 0
    players_updated: int = 0
    players_matched_existing: int = 0  # already had a non-synthetic row
    grades_created: int = 0
    grades_updated: int = 0
    skipped_no_id: int = 0
    skipped_no_name: int = 0
    top_by_fv: list[tuple[int, int, str, str]] = field(default_factory=list)
    position_dist: dict = field(default_factory=dict)
    school_type_dist: dict = field(default_factory=dict)
    country_dist: dict = field(default_factory=dict)
    no_dob_count: int = 0
    no_height_count: int = 0


def _find_existing_player(session, fg: dict, synthetic_mlb_id: int,
                          name_lookup: dict) -> Player | None:
    """Match a FG draft entry against an existing Player.

    Two-step: synthetic mlb_id (re-running over the same year), then
    fall back to (name, birth_date) so an amateur who was previously
    ingested via a different path doesn't get duplicated. Birth-date
    proximity (1-year window) handles the common FG/MLBAM date drift.
    """
    existing = session.execute(
        select(Player).where(Player.mlb_id == synthetic_mlb_id)
    ).scalar_one_or_none()
    if existing:
        return existing

    # FG marks already-signed prior-year draftees with a trailing
    # asterisk on FirstName / LastName / playerName. Strip it before
    # name lookup or the player won't match an existing real-MLB-ID row.
    first = (fg.get("FirstName") or "").strip().rstrip("*").strip().lower()
    last = (fg.get("LastName") or "").strip().rstrip("*").strip().lower()
    display = (fg.get("playerName") or "").strip().rstrip("*").strip().lower()
    if not first or not last:
        return None
    fg_birth = _excel_date_to_date(fg.get("BirthDate"))

    keys = []
    if display:
        keys.append(display)
    keys.append(f"{first} {last}")

    seen = set()
    for key in keys:
        if not key or key in seen:
            continue
        seen.add(key)
        candidates = name_lookup.get(key, [])
        if not candidates:
            continue
        if len(candidates) == 1:
            # Don't overwrite an unrelated MLB-ID-pinned player based
            # on a coincidental name match — require birth-date
            # proximity if the candidate has a DOB.
            c = candidates[0]
            if fg_birth and c.birth_date:
                if abs((c.birth_date - fg_birth).days) < 365:
                    return c
                continue
            # Both DOBs unknown: accept the lone-candidate match.
            return c
        # Multiple candidates: birth date is the only disambiguator.
        if fg_birth:
            for c in candidates:
                if c.birth_date and abs((c.birth_date - fg_birth).days) < 365:
                    return c
    return None


def _upsert_player(session, kwargs: dict,
                   existing: Player | None) -> tuple[Player, str]:
    """Create or update a Player row.

    Returns (Player, status) with status one of:
      - "created": fresh row added.
      - "updated": existing row had its bio fields refreshed.
      - "matched": existing real (non-synthetic) row found; we DON'T
        overwrite it but we'll attach scouting grades to it.
    """
    if existing is None:
        p = Player(**kwargs)
        session.add(p)
        session.flush()  # need p.id for the FK
        return p, "created"

    # If the existing row is one of OUR synthetic entries (mlb_id in
    # the synthetic range), refresh bio fields. Otherwise leave the
    # MLB-API-sourced data intact — we'll just attach grades.
    is_synthetic = (existing.mlb_id is not None
                    and existing.mlb_id >= _SYNTHETIC_MLB_ID_OFFSET)
    if is_synthetic:
        # Refresh bio (FG may have updated height/weight, fixed
        # bats/throws, corrected DOB on a re-run mid-cycle).
        for k, v in kwargs.items():
            if k == "mlb_id":
                continue  # never touch the PK-equivalent
            if v is not None:
                setattr(existing, k, v)
        return existing, "updated"
    return existing, "matched"


def _upsert_grades(session, player: Player,
                   grade_kwargs: dict) -> str:
    existing_sg = session.execute(
        select(ScoutingGrades).where(ScoutingGrades.player_id == player.id)
    ).scalar_one_or_none()
    if existing_sg is None:
        sg = ScoutingGrades(player_id=player.id, **grade_kwargs)
        session.add(sg)
        return "created"
    for k, v in grade_kwargs.items():
        if v is not None:
            setattr(existing_sg, k, v)
    return "updated"


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def ingest_amateur_class(
    year: int,
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
) -> AmateurIngestReport:
    """Ingest the FG ``<year>-mlb-draft`` board.

    Idempotent. The synthetic-mlb_id strategy means a re-run picks up
    the same Player rows; bio + grade fields are refreshed but no
    duplicates are inserted. ``draft_round`` / ``draft_pick`` stay
    NULL until the actual draft (a later post-draft ingest will fill
    them in).
    """
    report = AmateurIngestReport(year=year)

    logger.info("Fetching FG draft board: %d-mlb-draft", year)
    html = _fetch_draft_board(year)
    prospects = _extract_prospects(html, year)
    report.fetched_prospects = len(prospects)
    logger.info("  parsed %d prospects from %d-mlb-draft", len(prospects), year)

    # Aggregate distribution stats up-front so we can report them
    # even if the DB write fails part-way.
    report.position_dist = dict(Counter(
        (p.get("Position") or "?") for p in prospects
    ))
    report.school_type_dist = dict(Counter(
        (p.get("School_Type") or "?") for p in prospects
    ))
    report.country_dist = dict(Counter(
        (p.get("Country") or "?") for p in prospects
    ))
    report.no_dob_count = sum(
        1 for p in prospects if not p.get("BirthDate")
    )
    report.no_height_count = sum(
        1 for p in prospects if not p.get("Height")
    )

    # Top 10 by FV (with DraftRank tiebreak).
    sorted_top = sorted(
        prospects,
        key=lambda p: (-(p.get("FV_Current") or 0),
                       p.get("DraftRank") or 999),
    )[:10]
    report.top_by_fv = [
        (
            p.get("DraftRank") or 0,
            p.get("FV_Current") or 0,
            p.get("playerName") or f"{p.get('FirstName')} {p.get('LastName')}",
            p.get("Position") or "?",
        )
        for p in sorted_top
    ]

    session = Session()
    try:
        # Build name lookup for existing-player matching. ~50k players
        # in the DB; one in-memory pass is faster than per-prospect
        # SELECTs.
        all_players = session.execute(select(Player)).scalars().all()
        name_lookup: dict[str, list[Player]] = {}
        for p in all_players:
            full = (p.name_full or "").strip().lower()
            if not full:
                continue
            name_lookup.setdefault(full, []).append(p)

        for fg in prospects:
            player_kwargs = _build_player_kwargs(fg, year)
            if player_kwargs is None:
                if not (fg.get("PlayerId") or fg.get("ID")):
                    report.skipped_no_id += 1
                else:
                    report.skipped_no_name += 1
                continue

            existing = _find_existing_player(
                session, fg, player_kwargs["mlb_id"], name_lookup,
            )
            player, p_status = _upsert_player(session, player_kwargs, existing)
            if p_status == "created":
                report.players_created += 1
            elif p_status == "updated":
                report.players_updated += 1
            else:
                report.players_matched_existing += 1

            grade_kwargs = _build_grade_kwargs(fg)
            g_status = _upsert_grades(session, player, grade_kwargs)
            if g_status == "created":
                report.grades_created += 1
            else:
                report.grades_updated += 1

        session.commit()
        logger.info(
            "Year %d committed: %d created / %d updated / %d matched-existing; "
            "grades: %d created / %d updated",
            year, report.players_created, report.players_updated,
            report.players_matched_existing,
            report.grades_created, report.grades_updated,
        )
    except Exception:
        session.rollback()
        logger.exception("Amateur ingest commit failed; rolled back.")
        raise
    finally:
        session.close()

    # Sleep AFTER the commit; only one fetch happens but keep the
    # rate-limit constant defined for symmetry with multi-fetch
    # backfills (e.g. if we expand to multi-year later).
    time.sleep(rate_limit_s)
    return report
