"""Ingest NPB / KBO / CPBL / LMB stats from Baseball Reference register pages.

Why this exists: ``international_seasons``, ``international_batting_stats``,
``international_pitching_stats``, and ``international_leagues`` are all
empty in the production DB. NPB veterans (Sasaki, Yamamoto, Murakami,
Senga, Darvish, etc.) appear in the model with **only their MLB-affiliate
stints** — none of their pre-MLB foreign-pro career is visible. This
populates the schema so a follow-up PR can wire foreign-pro into
``milbe.py`` (Tier 6D #20 / Tier 8 item 2).

This module is **schema-population only**. It does not change the comp
model, MiLBe, or any feature builder.

Source: Baseball Reference's "register" pages
(``register/player.fcgi?id=<bref_register_id>``) which carry per-season
rows across all leagues including NPB / KBO / CPBL / LMB.

Per-player flow:
  1. Search BR by name → resolve to register ID (or MLB-page URL that
     links to a register ID).
  2. Fetch the register page.
  3. Parse the ``standard_pitching`` and ``standard_batting`` tables.
  4. Filter rows where ``lg_ID`` is one of the target foreign-pro
     league codes.
  5. UPSERT into ``international_seasons`` + the matching stats child
     table.

Constraints:
  - ``Idempotent``: re-running won't duplicate rows. Match key is
    ``(player_id, year, league_code, team)``.
  - ``5s rate limit`` between BR requests (matches ``bonus_backfill``).
  - ``curl`` subprocess for the same Cloudflare-fingerprint reason as
    ``bonus_backfill``.
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Iterable

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session as SessionType

from diamond_projections.db import Session
from diamond_projections.models import (
    InternationalBattingStats,
    InternationalLeague,
    InternationalPitchingStats,
    InternationalSeason,
    Player,
    Season,
)

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_SEARCH_URL = "https://www.baseball-reference.com/search/search.fcgi"
_REGISTER_URL = "https://www.baseball-reference.com/register/player.fcgi"
_DEFAULT_RATE_LIMIT_S = 5.0
_RETRY_ATTEMPTS = 3

# League codes BR uses on register pages.
TARGET_LEAGUES: dict[str, dict[str, str]] = {
    "JPPL": {"name": "Nippon Pro Baseball — Pacific League",
             "country": "Japan", "level_equiv": "AAA"},
    "JPCL": {"name": "Nippon Pro Baseball — Central League",
             "country": "Japan", "level_equiv": "AAA"},
    "KBO":  {"name": "Korea Baseball Organization",
             "country": "South Korea", "level_equiv": "AA-AAA"},
    "CPBL": {"name": "Chinese Professional Baseball League",
             "country": "Taiwan", "level_equiv": "A+/AA"},
    "LMB":  {"name": "Liga Mexicana de Béisbol",
             "country": "Mexico", "level_equiv": "A+/AA"},
}

# BR uses different short codes on register pages than what we want
# stored in ``international_leagues.league_code``. Liga Mexicana de
# Béisbol (the summer LMB) appears as ``MEX``; the Mexican Pacific
# winter league (``MXPW``) and Caribbean Series (``CARS``) are
# different competitions and explicitly excluded. Map BR-side → our
# canonical internal code:
_BR_LEAGUE_CODE_MAP: dict[str, str] = {
    "MEX": "LMB",
    # Identity mappings (BR codes that already match our internal codes):
    "JPPL": "JPPL", "JPCL": "JPCL", "KBO": "KBO", "CPBL": "CPBL",
}


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
class _RateLimited(RuntimeError):
    """Sentinel for 429 responses — handled with longer backoff."""


def _curl(url: str, timeout_s: float = 30.0) -> str:
    """Fetch a URL via subprocess curl (Cloudflare fingerprint + auto
    redirect-following). Retries with exponential backoff on transient
    errors and a longer wait on 429."""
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
            body, code_str = result.stdout[:-3], result.stdout[-3:]
            try:
                code = int(code_str)
            except ValueError:
                raise RuntimeError(f"curl trailer: {code_str!r}")
            if code == 429:
                raise _RateLimited(f"HTTP 429 fetching {url}")
            if code >= 400:
                raise RuntimeError(f"HTTP {code} fetching {url}")
            return body
        except _RateLimited as e:
            last_err = e
            wait = 60 + attempt * 30
            logger.warning(
                "fetch attempt %d rate-limited; sleeping %ds (%s)",
                attempt + 1, wait, url,
            )
            time.sleep(wait)
        except (subprocess.CalledProcessError, RuntimeError) as e:
            last_err = e
            wait = 2 ** (attempt + 1)
            logger.warning(
                "fetch attempt %d failed (%s); retrying in %ds",
                attempt + 1, e, wait,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# Resolving a BR register ID from a name
# ---------------------------------------------------------------------------
_REGISTER_LINK_RE = re.compile(
    r'href="/register/player\.fcgi\?id=([a-z0-9-]+)"', re.IGNORECASE,
)
_PLAYERS_LINK_RE = re.compile(
    r'href="/players/[a-z]/([a-z0-9]+)\.shtml"', re.IGNORECASE,
)


def resolve_register_id(name: str) -> str | None:
    """Search BR by player name; return the BR register ID, or None
    if no result.

    BR's search auto-redirects to the player's MLB page when there's a
    single match. The MLB page itself contains a ``register/player.fcgi
    ?id=...`` link in the headline / nav. We follow whichever path BR
    takes us down and grep for the register link.
    """
    encoded = name.replace(" ", "+")
    html = _curl(f"{_SEARCH_URL}?search={encoded}")
    m = _REGISTER_LINK_RE.search(html)
    if m:
        return m.group(1)
    return None


# ---------------------------------------------------------------------------
# Parsing the register page
# ---------------------------------------------------------------------------
_TABLE_RE_TPL = (
    r'<table[^>]*id="{}"[^>]*>(.*?)</table>'
)
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_NBSP_RE = re.compile(r"&nbsp;|\xa0")


def _strip(s: str | None) -> str:
    if s is None:
        return ""
    s = _TAG_RE.sub("", s)
    s = _NBSP_RE.sub(" ", s)
    return s.strip()


def _cell(row: str, stat: str) -> str | None:
    """Extract the text from a row's `data-stat="STAT"` cell, td or th."""
    pattern = rf'data-stat="{re.escape(stat)}"[^>]*>(.*?)</[a-z]+>'
    m = re.search(pattern, row, re.DOTALL)
    return _strip(m.group(1)) if m else None


def _to_int(s: str | None) -> int | None:
    if not s:
        return None
    try:
        return int(s.replace(",", ""))
    except ValueError:
        return None


def _to_float(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


@dataclass(frozen=True)
class IntlSeasonRow:
    """Foreign-pro season row pulled from a BR register page.

    ``stat_kind`` is "pitching" or "batting" depending on which table
    the row came from. The fields populated depend on ``stat_kind``.
    """
    year: int
    league_code: str
    team: str
    age: int | None
    stat_kind: str  # "pitching" | "batting"

    # season-level (both kinds)
    position: str | None = None  # "P" for pitching rows; POS cell for batting
    games: int | None = None     # G cell from either table

    # batting-only
    pa: int | None = None
    ab: int | None = None
    hits: int | None = None
    doubles: int | None = None
    triples: int | None = None
    home_runs_b: int | None = None
    walks_b: int | None = None
    strikeouts_b: int | None = None
    hbp: int | None = None
    sb: int | None = None
    cs: int | None = None
    avg: float | None = None
    obp: float | None = None
    slg: float | None = None
    ops: float | None = None

    # pitching-only
    ip: float | None = None
    hits_allowed: int | None = None
    runs_allowed: int | None = None
    earned_runs: int | None = None
    walks_p: int | None = None
    strikeouts_p: int | None = None
    home_runs_allowed: int | None = None
    games_pitched: int | None = None
    games_started: int | None = None
    saves: int | None = None
    era: float | None = None
    whip: float | None = None


def _parse_pitching_row(row: str) -> IntlSeasonRow | None:
    """Build an IntlSeasonRow from a `standard_pitching` <tr>."""
    lg_raw = _cell(row, "lg_ID")
    if not lg_raw:
        return None
    lg = _BR_LEAGUE_CODE_MAP.get(lg_raw)
    if lg is None or lg not in TARGET_LEAGUES:
        return None
    year = _to_int(_cell(row, "year_ID"))
    if year is None:
        return None
    games = _to_int(_cell(row, "G"))
    return IntlSeasonRow(
        year=year,
        league_code=lg,
        team=_cell(row, "team_ID") or "",
        age=_to_int(_cell(row, "age")),
        stat_kind="pitching",
        position=(_cell(row, "POS") or "P") or "P",
        games=games,
        ip=_to_float(_cell(row, "IP")),
        hits_allowed=_to_int(_cell(row, "H")),
        runs_allowed=_to_int(_cell(row, "R")),
        earned_runs=_to_int(_cell(row, "ER")),
        walks_p=_to_int(_cell(row, "BB")),
        strikeouts_p=_to_int(_cell(row, "SO")),
        home_runs_allowed=_to_int(_cell(row, "HR")),
        games_pitched=_to_int(_cell(row, "G")),
        games_started=_to_int(_cell(row, "GS")),
        saves=_to_int(_cell(row, "SV")),
        era=_to_float(_cell(row, "earned_run_avg")),
        whip=_to_float(_cell(row, "whip")),
    )


def _parse_batting_row(row: str) -> IntlSeasonRow | None:
    """Build an IntlSeasonRow from a `standard_batting` <tr>."""
    lg_raw = _cell(row, "lg_ID")
    if not lg_raw:
        return None
    lg = _BR_LEAGUE_CODE_MAP.get(lg_raw)
    if lg is None or lg not in TARGET_LEAGUES:
        return None
    year = _to_int(_cell(row, "year_ID"))
    if year is None:
        return None
    return IntlSeasonRow(
        year=year,
        league_code=lg,
        team=_cell(row, "team_ID") or "",
        age=_to_int(_cell(row, "age")),
        stat_kind="batting",
        position=_cell(row, "POS") or None,
        games=_to_int(_cell(row, "G")),
        pa=_to_int(_cell(row, "PA")),
        ab=_to_int(_cell(row, "AB")),
        hits=_to_int(_cell(row, "H")),
        doubles=_to_int(_cell(row, "2B")),
        triples=_to_int(_cell(row, "3B")),
        home_runs_b=_to_int(_cell(row, "HR")),
        walks_b=_to_int(_cell(row, "BB")),
        strikeouts_b=_to_int(_cell(row, "SO")),
        hbp=_to_int(_cell(row, "HBP")),
        sb=_to_int(_cell(row, "SB")),
        cs=_to_int(_cell(row, "CS")),
        avg=_to_float(_cell(row, "batting_avg")),
        obp=_to_float(_cell(row, "onbase_perc")),
        slg=_to_float(_cell(row, "slugging_perc")),
        ops=_to_float(_cell(row, "onbase_plus_slugging")),
    )


def _parse_fielding_positions(
    html: str,
) -> dict[tuple[int, str, str], str]:
    """Build ``(year, league_code, team) -> primary_position`` from the
    ``standard_fielding`` table.

    BR's fielding table has one row per (year, team, position) — a
    player who logged time at 1B, 3B, and OF in the same season has
    three rows. We pick the position with the most ``G`` (games) per
    (year, league, team) cell. Aggregate rows where ``team_ID`` /
    ``lg_ID`` are "2 Teams" / "2 Lgs" are skipped because they don't
    map to a single (year, league, team) seasons-table key.
    """
    out: dict[tuple[int, str, str], tuple[str, int]] = {}
    m = re.search(_TABLE_RE_TPL.format("standard_fielding"), html, re.DOTALL)
    if not m:
        return {}
    for row in _TR_RE.findall(m.group(1)):
        lg_raw = _cell(row, "lg_ID")
        if not lg_raw:
            continue
        lg = _BR_LEAGUE_CODE_MAP.get(lg_raw)
        if lg is None or lg not in TARGET_LEAGUES:
            continue
        year = _to_int(_cell(row, "year_ID"))
        team = _cell(row, "team_ID") or ""
        pos = _cell(row, "POS")
        games = _to_int(_cell(row, "G")) or 0
        if year is None or not pos or not team:
            continue
        # Skip BR aggregate / multi-team summary rows.
        if "Lgs" in team or "Teams" in team or "Lgs" in lg_raw:
            continue
        key = (year, lg, team)
        prev = out.get(key)
        if prev is None or games > prev[1]:
            out[key] = (pos, games)
    return {k: v[0] for k, v in out.items()}


def parse_register_page(html: str) -> list[IntlSeasonRow]:
    """Extract all foreign-pro season rows from a BR register page.

    Returns a list of ``IntlSeasonRow`` covering both batting and
    pitching tables when present. Pitchers who never bat (DH-era NPB)
    will only have pitching rows; hitters who never pitched only
    batting rows.

    Position is sourced from the ``standard_fielding`` table (most-
    games-played wins per season), since BR's batting table doesn't
    carry a POS cell. Pitchers default to "P" when no fielding row
    is present (or fielding shows "P" / a position).
    """
    fielding_pos = _parse_fielding_positions(html)
    out: list[IntlSeasonRow] = []
    for table_id, parse_row in (
        ("standard_pitching", _parse_pitching_row),
        ("standard_batting", _parse_batting_row),
    ):
        m = re.search(_TABLE_RE_TPL.format(table_id), html, re.DOTALL)
        if not m:
            continue
        for row in _TR_RE.findall(m.group(1)):
            parsed = parse_row(row)
            if not parsed:
                continue
            key = (parsed.year, parsed.league_code, parsed.team)
            field_pos = fielding_pos.get(key)
            if field_pos and field_pos != parsed.position:
                # Replace the parser default (P / None) with the actual
                # primary fielding position. Use dataclass.replace via
                # frozen-friendly reconstruction.
                parsed = IntlSeasonRow(
                    **{**parsed.__dict__, "position": field_pos},
                )
            out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# DB upsert
# ---------------------------------------------------------------------------
def _upsert_league(session: SessionType, code: str) -> None:
    """Make sure ``international_leagues`` has a row for this code."""
    existing = session.execute(
        select(InternationalLeague).where(
            InternationalLeague.league_code == code
        )
    ).scalar_one_or_none()
    if existing:
        return
    meta = TARGET_LEAGUES[code]
    session.add(InternationalLeague(
        league_code=code,
        league_name=meta["name"],
        country=meta["country"],
        level_equiv=meta["level_equiv"],
    ))


def _upsert_season(session: SessionType, player_id: int,
                   row: IntlSeasonRow) -> InternationalSeason:
    """Get-or-create the InternationalSeason for (player, year, league,
    team). Returns the season row (existing or new).

    On UPSERT we always refresh ``age``, ``position``, and ``games``
    when the parsed row supplies them. For two-way players the same
    (year, league, team) can have both a pitching and batting row;
    parse order is pitching → batting in ``parse_register_page``, so
    batting POS (e.g. "OF" / "DH") wins over the pitching default
    "P" — matching how BR surfaces the player's primary role for
    that season.
    """
    existing = session.execute(
        select(InternationalSeason).where(
            InternationalSeason.player_id == player_id,
            InternationalSeason.year == row.year,
            InternationalSeason.league_code == row.league_code,
            InternationalSeason.team == row.team,
        )
    ).scalar_one_or_none()
    if existing:
        if row.age is not None:
            existing.age = row.age
        if row.position:
            existing.position = row.position
        if row.games is not None:
            existing.games = row.games
        return existing
    season = InternationalSeason(
        player_id=player_id,
        year=row.year,
        league_code=row.league_code,
        team=row.team,
        age=row.age,
        position=row.position,
        games=row.games,
    )
    session.add(season)
    session.flush()  # get the id
    return season


def _upsert_stats(session: SessionType, season: InternationalSeason,
                  row: IntlSeasonRow) -> None:
    """Attach (or refresh) the matching stats child row."""
    if row.stat_kind == "pitching":
        existing = session.execute(
            select(InternationalPitchingStats).where(
                InternationalPitchingStats.international_season_id == season.id
            )
        ).scalar_one_or_none()
        if existing:
            existing.ip = row.ip
            existing.hits_allowed = row.hits_allowed
            existing.runs = row.runs_allowed
            existing.earned_runs = row.earned_runs
            existing.walks = row.walks_p
            existing.strikeouts = row.strikeouts_p
            existing.home_runs_allowed = row.home_runs_allowed
            existing.games_pitched = row.games_pitched
            existing.games_started = row.games_started
            existing.saves = row.saves
            existing.era = row.era
            existing.whip = row.whip
        else:
            session.add(InternationalPitchingStats(
                international_season_id=season.id,
                ip=row.ip,
                hits_allowed=row.hits_allowed,
                runs=row.runs_allowed,
                earned_runs=row.earned_runs,
                walks=row.walks_p,
                strikeouts=row.strikeouts_p,
                home_runs_allowed=row.home_runs_allowed,
                games_pitched=row.games_pitched,
                games_started=row.games_started,
                saves=row.saves,
                era=row.era,
                whip=row.whip,
            ))
    elif row.stat_kind == "batting":
        existing = session.execute(
            select(InternationalBattingStats).where(
                InternationalBattingStats.international_season_id == season.id
            )
        ).scalar_one_or_none()
        if existing:
            existing.pa = row.pa
            existing.ab = row.ab
            existing.hits = row.hits
            existing.doubles = row.doubles
            existing.triples = row.triples
            existing.home_runs = row.home_runs_b
            existing.walks = row.walks_b
            existing.strikeouts = row.strikeouts_b
            existing.hbp = row.hbp
            existing.sb = row.sb
            existing.cs = row.cs
            existing.avg = row.avg
            existing.obp = row.obp
            existing.slg = row.slg
            existing.ops = row.ops
        else:
            session.add(InternationalBattingStats(
                international_season_id=season.id,
                pa=row.pa,
                ab=row.ab,
                hits=row.hits,
                doubles=row.doubles,
                triples=row.triples,
                home_runs=row.home_runs_b,
                walks=row.walks_b,
                strikeouts=row.strikeouts_b,
                hbp=row.hbp,
                sb=row.sb,
                cs=row.cs,
                avg=row.avg,
                obp=row.obp,
                slg=row.slg,
                ops=row.ops,
            ))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class IngestReport:
    candidates: int = 0
    resolved: int = 0
    fetched_pages: int = 0
    inserted_seasons: int = 0
    inserted_stats: int = 0
    skipped_no_register_id: list[str] = None
    skipped_no_foreign_rows: list[str] = None

    def __post_init__(self):
        if self.skipped_no_register_id is None:
            self.skipped_no_register_id = []
        if self.skipped_no_foreign_rows is None:
            self.skipped_no_foreign_rows = []


def _candidate_players(session: SessionType,
                       leagues: set[str]) -> list[Player]:
    """Players in our DB likely to have foreign-pro stints in the
    target leagues. Filter by country and absence of MLB draft year.

    For LMB specifically: Mexico is a baseball-developing country with
    ~2k players in our DB, most of whom are pre-MLB academy / DSL
    types whose register pages won't carry LMB rows. Restrict to
    Mexican-born players who reached MLB, AAA, or AA at some point
    — that's the cohort with realistic LMB exposure (Soria, Loaiza,
    Yovani Gallardo, Luis Mendoza, etc.). Other-country LMB veterans
    (Romo, etc.) are picked up via ``name_seeds``.
    """
    countries = set()
    if leagues & {"JPPL", "JPCL"}:
        countries.add("Japan")
    if "KBO" in leagues:
        countries |= {"South Korea", "Republic of Korea", "Korea"}
    if "CPBL" in leagues:
        countries.add("Taiwan")

    out: list[Player] = []
    if countries:
        out.extend(session.execute(
            select(Player).where(Player.country.in_(countries))
        ).scalars().all())

    if "LMB" in leagues:
        # Mexican-country players with at least one US-affiliate
        # MLB/AAA/AA/A+ stint. The MLB Stats API surfaces LMB itself
        # as ``level=AAA, league=Mexican League`` (~9k rows); we
        # exclude those because we want players who reached the US
        # affiliate ladder, not LMB-only careers. ~280 players as
        # of 2026-05-05.
        mex_q = (
            select(Player)
            .join(Season, Season.player_id == Player.id)
            .where(Player.country == "Mexico")
            .where(or_(
                Season.level == "MLB",
                and_(
                    Season.level.in_(["AAA", "AA", "A+"]),
                    or_(Season.league != "Mexican League",
                        Season.league.is_(None)),
                ),
            ))
            .distinct()
        )
        mex_players = session.execute(mex_q).scalars().all()
        seen = {p.id for p in out}
        for p in mex_players:
            if p.id not in seen:
                out.append(p)
                seen.add(p.id)

    return out


def ingest(
    leagues: Iterable[str] = ("JPPL", "JPCL", "KBO", "CPBL", "LMB"),
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
    limit: int | None = None,
    name_seeds: Iterable[str] | None = None,
    only_existing: bool = False,
) -> IngestReport:
    """Ingest foreign-pro seasons for every candidate player.

    ``leagues`` filters the league codes considered; pages are
    fetched once per player regardless. ``limit`` caps the candidate
    count for testing / partial runs.

    ``name_seeds`` is an optional list of player names to ingest in
    addition to the country-based candidates — primarily used for
    LMB to capture non-Mexican MLB veterans (Sergio Romo, Bartolo
    Colon late-career, etc.) whose register pages carry MEX-coded
    rows. Each seed name is resolved via ``resolve_register_id``
    and matched to a ``Player`` row by ``name_full`` (case-
    insensitive). Names that don't match any DB player are skipped
    with a warning.

    ``only_existing=True`` restricts the candidate pool to players
    who already have at least one ``international_seasons`` row.
    Used by backfill / refresh runs that just need to re-parse the
    pages already covered (e.g. to populate newly added columns)
    without re-fetching unrelated country-bucket candidates.
    """
    leagues_set = set(leagues)
    report = IngestReport()
    session = Session()
    try:
        # Make sure the league metadata rows exist before any stats land.
        for code in leagues_set:
            if code in TARGET_LEAGUES:
                _upsert_league(session, code)
        session.commit()

        if only_existing:
            existing_ids = session.execute(
                select(InternationalSeason.player_id).distinct()
            ).scalars().all()
            candidates = list(session.execute(
                select(Player).where(Player.id.in_(existing_ids))
            ).scalars().all())
        else:
            candidates = _candidate_players(session, leagues_set)

        if name_seeds:
            seen_ids = {p.id for p in candidates}
            for name in name_seeds:
                player = session.execute(
                    select(Player).where(
                        Player.name_full.ilike(name)
                    )
                ).scalars().first()
                if player is None:
                    logger.warning("seed name not in DB, skipping: %s", name)
                    continue
                if player.id in seen_ids:
                    continue
                candidates.append(player)
                seen_ids.add(player.id)

        if limit is not None:
            candidates = candidates[:limit]
        report.candidates = len(candidates)
        logger.info("ingesting foreign-pro for %d candidate players",
                    report.candidates)

        for i, player in enumerate(candidates, 1):
            logger.info(
                "[%d/%d] resolving %s", i, len(candidates), player.name_full,
            )
            try:
                bref_id = resolve_register_id(player.name_full)
            except Exception as e:  # noqa: BLE001
                logger.warning("resolve failed for %s: %s",
                               player.name_full, e)
                bref_id = None
            time.sleep(rate_limit_s)

            if not bref_id:
                report.skipped_no_register_id.append(player.name_full)
                continue
            report.resolved += 1

            try:
                html = _curl(f"{_REGISTER_URL}?id={bref_id}")
                report.fetched_pages += 1
            except Exception as e:  # noqa: BLE001
                logger.warning("fetch failed for %s (%s): %s",
                               player.name_full, bref_id, e)
                time.sleep(rate_limit_s)
                continue

            rows = [r for r in parse_register_page(html)
                    if r.league_code in leagues_set]
            if not rows:
                report.skipped_no_foreign_rows.append(player.name_full)
                time.sleep(rate_limit_s)
                continue

            for row in rows:
                season = _upsert_season(session, player.id, row)
                if season.id is not None:
                    pre_count = len(session.new) + len(session.dirty)
                    _upsert_stats(session, season, row)
                    if pre_count != len(session.new) + len(session.dirty):
                        report.inserted_stats += 1
                    if season in session.new:
                        report.inserted_seasons += 1

            session.commit()
            time.sleep(rate_limit_s)

    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    return report
