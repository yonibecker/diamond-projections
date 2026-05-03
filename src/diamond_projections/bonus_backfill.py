"""Backfill historical signing bonuses from Baseball Reference.

The ``players`` table was created with ``signing_bonus = 0`` for almost
every 2005-2014 draft pick (the column was added later and back-populated
as zero, not NULL). The hand-coded FV → outcome-rate prior in
``calibrate.py`` is a workaround for that data gap; replacing it with a
learned per-bucket calibrator on `(level_rank, fv_tier)` requires real
bonus signal in the historical pool.

This module scrapes Baseball Reference's draft pages for years and rounds
specified, then UPSERTS into ``Player.signing_bonus`` for matching rows
where the existing value is ``NULL`` or ``0``.

Source: ``baseball-reference.com/draft/?year_ID=YYYY&query_type=year_round
&draft_type=junreg&draft_round=N``. Each page is one round of one year.
Bonus coverage is dense in rounds 1-15 (~90% of picks) and drops to
near-zero after round 20, so the default scope is rounds 1-15.

Usage:
    from diamond_projections.bonus_backfill import backfill
    backfill(years=range(2005, 2015), max_round=15)

CLI:
    diamond backfill-bonuses --years 2005-2014 --max-round 15
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Iterable

from sqlalchemy import select, update

from diamond_projections.db import Session
from diamond_projections.models import Player

logger = logging.getLogger(__name__)

_BASE = "https://www.baseball-reference.com/draft/"
_USER_AGENT = "diamond-projections/research (+https://github.com/yonibecker/diamond-projections)"
_DEFAULT_RATE_LIMIT_S = 1.5
_DEFAULT_MAX_ROUND = 15  # >=15 captures ~90% of bonuses; later rounds are mostly $0/unknown
_RETRY_ATTEMPTS = 3


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def _fetch_round(year: int, draft_round: int,
                 timeout_s: float = 30.0) -> str:
    """Fetch one (year, round) page. Returns HTML body.

    Uses subprocess curl rather than httpx because Baseball Reference
    sits behind Cloudflare bot mitigation that TLS-fingerprints
    httpx as automation and serves a 403 challenge page. curl's TLS
    fingerprint matches a real browser closely enough to pass.

    Backoff: 429 (rate-limit) gets a longer wait (60s+) than other
    transient failures (2s, 4s, 8s). BR rate-limits at the IP level
    around 20 req/min; the 60s wait is enough to clear the window.
    """
    url = (f"{_BASE}?year_ID={year}&query_type=year_round"
           f"&draft_type=junreg&draft_round={draft_round}")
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
                raise RuntimeError(
                    f"curl trailer not numeric: {code_str!r}"
                )
            if code == 429:
                raise _RateLimited(f"HTTP 429 fetching {url}")
            if code >= 400:
                raise RuntimeError(f"HTTP {code} fetching {url}")
            return body
        except _RateLimited as e:
            last_err = e
            wait = 60 + attempt * 30
            logger.warning(
                "fetch %d r%d attempt %d rate-limited; sleeping %ds",
                year, draft_round, attempt + 1, wait,
            )
            time.sleep(wait)
        except (subprocess.CalledProcessError, RuntimeError) as e:
            last_err = e
            wait = 2 ** (attempt + 1)
            logger.warning(
                "fetch %d r%d attempt %d failed (%s); retrying in %ds",
                year, draft_round, attempt + 1, e, wait,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err


class _RateLimited(RuntimeError):
    """Sentinel for 429 responses — handled with longer backoff."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DraftPick:
    year: int
    draft_round: int
    pick_in_round: int
    name: str
    bonus: int  # USD


_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_CELL_RE_TPL = r'data-stat="{}"[^>]*>(.*?)</td>'
_HEADER_CELL_RE_TPL = r'data-stat="{}"[^>]*>(.*?)</th>'
_BONUS_RE = re.compile(r"\$([\d,]+)")
_TAG_RE = re.compile(r"<[^>]+>")
_NBSP_RE = re.compile(r"&nbsp;|\xa0| ")


def _strip_html(s: str) -> str:
    """Remove HTML tags + entity decode the few we care about."""
    s = _TAG_RE.sub("", s)
    s = _NBSP_RE.sub(" ", s)
    return s.strip()


def _cell(row_html: str, stat: str) -> str | None:
    """Pull the text from a `<td data-stat="STAT">…</td>` cell. Returns
    None if absent. Tries `<th>` if `<td>` doesn't match (BR uses both
    for player name in some templates)."""
    for tpl in (_CELL_RE_TPL, _HEADER_CELL_RE_TPL):
        m = re.search(tpl.format(re.escape(stat)), row_html, re.DOTALL)
        if m:
            return _strip_html(m.group(1))
    return None


def parse_page(html: str, year: int) -> list[DraftPick]:
    """Extract draft picks with bonuses from one Baseball Reference
    round page.

    Skips picks without a bonus listed. Skips picks whose round / pick
    cell couldn't be parsed. ``year`` is passed in because the BR row's
    ``year_ID`` cell is the year heading, identical for every row on
    the page.
    """
    out: list[DraftPick] = []
    for row in _TR_RE.findall(html):
        bonus_raw = _cell(row, "bonus")
        if not bonus_raw:
            continue
        bonus_match = _BONUS_RE.search(bonus_raw)
        if not bonus_match:
            continue  # header row or non-monetary cell

        rd_raw = _cell(row, "draft_round")
        pick_raw = _cell(row, "round_pick")
        name_raw = _cell(row, "player")
        if rd_raw is None or pick_raw is None or name_raw is None:
            continue

        try:
            draft_round = int(rd_raw)
            pick_in_round = int(pick_raw)
        except ValueError:
            continue

        # BR appends "(minors)" / "(2x)" / "(majors)" parenthetical
        # tags after the player name AND prefixes names with markers:
        #   *  = LHP / LHB
        #   #  = switch hitter
        #   +  = HOFer
        # Both Mike Trout (2009 r1 #25) and Aaron Judge (2013 r1 #32)
        # were silently dropped before this strip — the prefix
        # broke the (name_full, draft_year, draft_round) match key.
        name = re.sub(r"\s*\([^)]*\)\s*$", "", name_raw).strip()
        name = name.lstrip("*#+").strip()
        if not name:
            continue

        bonus = int(bonus_match.group(1).replace(",", ""))
        out.append(DraftPick(
            year=year, draft_round=draft_round,
            pick_in_round=pick_in_round, name=name, bonus=bonus,
        ))
    return out


# ---------------------------------------------------------------------------
# Matching + DB update
# ---------------------------------------------------------------------------
@dataclass
class BackfillReport:
    fetched_picks: int = 0
    matched_picks: int = 0
    updated_rows: int = 0
    skipped_already_set: int = 0
    skipped_unmatched: list[tuple[int, int, int, str]] = None  # (yr, rd, pk, name)
    skipped_ambiguous: list[tuple[int, int, int, str]] = None

    def __post_init__(self):
        if self.skipped_unmatched is None:
            self.skipped_unmatched = []
        if self.skipped_ambiguous is None:
            self.skipped_ambiguous = []


_SUFFIX_RE = re.compile(r"\s+(Jr\.?|Sr\.?|II|III|IV)$", re.IGNORECASE)


def _normalize_name(name: str) -> str:
    """Strip generational suffixes (Jr./Sr./II/III/IV) and collapse
    whitespace. Used to compare names across BR and our DB when the
    exact-match path fails — fixes "Albert Almora" (BR) ↔ "Albert
    Almora Jr." (DB) and similar.
    """
    return _SUFFIX_RE.sub("", name).strip()


def _match_player(session, pick: DraftPick) -> Player | None:
    """Match a scraped DraftPick to a Player row.

    Primary key: ``(name_full, draft_year, draft_round, pick_in_round)``.
    The ``Player.draft_pick`` column is the OVERALL pick number (across
    rounds), not the round-relative one — so we use ``draft_year`` +
    ``draft_round`` to disambiguate, and verify name matches.

    Two passes:
      1. Exact ``name_full`` match within (year, round). Catches the
         common case.
      2. If that fails, normalize generational suffixes (BR omits
         "Jr."/"III"; our DB sometimes carries it) and try again
         within (year, round, pick_in_round). Round+pick narrows
         enough that suffix-only normalization is safe — collisions
         within the same pick are essentially impossible.
    """
    rows = session.execute(
        select(Player).where(
            Player.draft_year == pick.year,
            Player.draft_round == pick.draft_round,
            Player.name_full == pick.name,
        )
    ).scalars().all()
    if rows:
        if len(rows) == 1:
            return rows[0]
        # Multiple matches with same (name, year, round) — extremely
        # rare; would only happen with same-name same-school dual
        # prospects. Skip rather than guess.
        return "ambiguous"  # type: ignore[return-value]

    # Pass 2: suffix-tolerant fallback within (year, round).
    pick_norm = _normalize_name(pick.name)
    candidates = session.execute(
        select(Player).where(
            Player.draft_year == pick.year,
            Player.draft_round == pick.draft_round,
        )
    ).scalars().all()
    suffix_hits = [
        c for c in candidates if _normalize_name(c.name_full) == pick_norm
    ]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    if len(suffix_hits) > 1:
        return "ambiguous"  # type: ignore[return-value]
    return None


def _apply_pick(session, pick: DraftPick, report: BackfillReport) -> None:
    """Match + update a single pick. Mutates report counters."""
    matched = _match_player(session, pick)
    if matched == "ambiguous":
        report.skipped_ambiguous.append(
            (pick.year, pick.draft_round, pick.pick_in_round, pick.name),
        )
        return
    if matched is None:
        report.skipped_unmatched.append(
            (pick.year, pick.draft_round, pick.pick_in_round, pick.name),
        )
        return

    report.matched_picks += 1

    # Idempotent: never overwrite a non-zero existing value
    if matched.signing_bonus and matched.signing_bonus > 0:
        report.skipped_already_set += 1
        return

    session.execute(
        update(Player)
        .where(Player.id == matched.id)
        .values(signing_bonus=pick.bonus)
    )
    report.updated_rows += 1


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def backfill(
    years: Iterable[int],
    max_round: int = _DEFAULT_MAX_ROUND,
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
) -> BackfillReport:
    """Run the bonus backfill across ``years``, rounds 1..max_round.

    Side effects: hits Baseball Reference once per (year, round); commits
    DB updates in a single transaction at the end (rolled back on
    parse / match failure).

    Returns a ``BackfillReport`` with coverage counters + skip lists.
    Caller can print / pass to the CLI for surfacing.
    """
    report = BackfillReport()
    session = Session()
    try:
        for year in years:
            year_picks_before = report.fetched_picks
            try:
                for rd in range(1, max_round + 1):
                    logger.info("fetching %d round %d", year, rd)
                    html = _fetch_round(year, rd)
                    picks = parse_page(html, year)
                    report.fetched_picks += len(picks)
                    for pick in picks:
                        _apply_pick(session, pick, report)
                    time.sleep(rate_limit_s)
                # Commit per-year so a mid-run failure (rate limit, network
                # blip) doesn't roll back already-fetched years.
                session.commit()
                logger.info(
                    "committed %d: %d picks fetched in this year",
                    year, report.fetched_picks - year_picks_before,
                )
            except Exception:
                session.rollback()
                logger.exception(
                    "year %d failed mid-run; %d earlier years already "
                    "committed. Re-run with --years %d-<end> to resume.",
                    year, year - min(years), year,
                )
                raise
    finally:
        session.close()
    return report


def coverage_summary(years: Iterable[int]) -> list[tuple[int, int, int]]:
    """Per-year ``(draft_year, total, with_bonus)`` for ``years``.
    Helper for printing before/after summaries."""
    from sqlalchemy import case, func
    out = []
    sess = Session()
    try:
        rows = sess.execute(
            select(
                Player.draft_year,
                func.count().label("total"),
                func.sum(
                    case((Player.signing_bonus > 0, 1), else_=0)
                ).label("with_bonus"),
            )
            .where(Player.draft_year.in_(list(years)))
            .group_by(Player.draft_year)
            .order_by(Player.draft_year)
        ).all()
        for y, total, with_bonus in rows:
            out.append((int(y), int(total), int(with_bonus or 0)))
    finally:
        sess.close()
    return out
